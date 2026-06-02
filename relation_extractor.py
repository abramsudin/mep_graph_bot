"""
relation_extractor.py — MEP Relation Extractor
===============================================
Standalone module: takes extracted entities + chunks → identifies relations.

Operates on BOTH description and activity chunks.

Design constraints:
  - Relations are NOT pre-defined or restricted. The LLM extracts whatever
    relation is explicitly stated in the text. No allowed-list filtering.
  - Only relations between entities that were ALREADY extracted in the
    entity stage are valid. No new entity hallucination permitted.
  - One LLM call per chunk. Entity list is injected into the prompt so
    the model can only reference IDs it was given.
  - Output: flat list of relation dicts with source_id, relation, target_id,
    evidence, confidence, chunk_id, chunk_type.

Usage:
    from relation_extractor import run_all_relations, run_relation_extraction

    # entities_by_chunk: dict[chunk_id → list[entity_dict]]
    # chunks: list of DescriptionChunk | ActivityChunk
    result = run_all_relations(chunks, entities_by_chunk, call_llm_fn, delay=0.5)

    # result keys:
    #   total_chunks        — int
    #   total_relations     — int
    #   errors              — list[str]
    #   chunk_results       — list[per-chunk result dicts]
    #   global_relations    — deduplicated flat list of all relation dicts

Companion files:
    chunk_serializers.py  — chunk_to_llm_text()
    entity_normalizer.py  — already ran before this stage

call_llm_fn signature must match mep_triple_pipeline.call_llm:
    call_llm(system_prompt: str, user_prompt: str) -> tuple[str, dict | None]
"""

from __future__ import annotations

import json
import re
import time
from typing import Callable


# ══════════════════════════════════════════════════════════════════════════════
# SYSTEM PROMPT
# ══════════════════════════════════════════════════════════════════════════════
RELATION_SYSTEM_PROMPT = """\
Return ONLY a valid JSON object. No markdown, no explanation, no preamble.

---

ROLE:
You are an MEP engineering relation extractor for a Knowledge Graph.
Your job is to extract EVERY semantically meaningful relation between
any two entities in the provided entity list.

There is NO predefined verb list and NO closed relation family.
Extract the relation that the text actually expresses.

---

TASK:
Given:
  1. A chunk of MEP text (DESCRIPTION or ACTIVITY)
  2. A list of pre-extracted entities with IDs

Extract every relation between entities in the list that is STATED OR
CLEARLY IMPLIED by the text.

---

RELATION RULES:

RULE 1 — OPEN-WORLD EXTRACTION
  Extract a relation whenever the text states or clearly implies a
  semantic link between two entities in the list.

  Do NOT restrict yourself to a fixed family of verbs. Use the most
  precise UPPER_SNAKE_CASE label the text supports.

  If the text says "the pump feeds the coil" → use FEEDS.
  If the text says "the transformer powers the MCC" → use POWERS.
  If the text says "the generator supplies the DB" → use SUPPLIES.
  These are distinct engineering relationships — do not collapse them.

  The only exception to open-world extraction is RULE 2 below:
  pure linguistic synonyms (same engineering meaning, different English
  word) must be canonicalised.

RULE 2 — CANONICALISE LINGUISTIC SYNONYMS ONLY
  Collapse surface-form variants that express IDENTICAL engineering
  meaning into a single canonical label.

  A synonym qualifies for canonicalisation only when:
    - The two verbs are interchangeable in MEP engineering context, AND
    - Collapsing them loses zero query value for an engineer.

  CANONICAL LABEL         SYNONYMS TO COLLAPSE
  ─────────────────       ──────────────────────────────────────────
  MONITORS                supervise, oversee, track, watch, observe
                          (BMS monitors/supervises/oversees AHU → all MONITORS)

  COMPLIES_WITH           conform to, meet, satisfy, adhere to
                          (complies with / conforms to NFPA → COMPLIES_WITH)

  TESTED_TO               tested per, tested in accordance with,
                          tested as per
                          (tested to / tested per BS EN → TESTED_TO)

  HAS_MATERIAL            made of, fabricated from, constructed of,
                          manufactured from
                          (made of / fabricated from cast iron → HAS_MATERIAL)

  HAS_DIMENSION           dimension of, size X×Y, diameter X mm
                          (600×400 mm / diameter 300 mm → HAS_DIMENSION)

  BOLTED_TO               fastened to, fixed to with bolts, anchored
                          with bolts
                          (bolted to / fastened to slab → BOLTED_TO)

  MOUNTED_ON              fixed on, secured on, set on, affixed to
                          (mounted on / fixed on bracket → MOUNTED_ON)

  INSTALLED_IN            placed in, fitted in, set in
                          (installed in / placed in cabinet / fitted in pit
                           → INSTALLED_IN)
                          ⚠ Do NOT include "located in" here — see LOCATED_IN

  LOCATED_IN              located in
                          (pump located in plant room → LOCATED_IN)
                          ⚠ Do NOT collapse with INSTALLED_IN.
                          "Where is it located?" and "Where is it installed?"
                          are distinct engineering queries.

  PROTECTS                guard, shield, safeguard
                          (enclosure protects / guards / shields equipment
                           → all PROTECTS — pure linguistic variation)

  ASSEMBLED_BEFORE        followed by, then [physical sequence],
                          next in order
                          (physical assembly order only)

  DO NOT canonicalise across different engineering concepts.
  These must remain separate labels:

    FEEDS    ≠  SUPPLIES  ≠  POWERS  ≠  DELIVERS  ≠  DISTRIBUTES
    CONTROLS ≠  TRIGGERS  ≠  ACTUATES ≠  DRIVES
    DRAINS_TO ≠ DISCHARGES_TO ≠ RETURNS_FROM ≠ RECIRCULATES_THROUGH
    ISOLATES ≠  SHUTS_DOWN  ≠  BLOCKS
    INSTALLED_IN ≠  LOCATED_IN

  When in doubt whether two verbs are synonyms: keep them separate.
  Collapsing distinct engineering concepts is a worse error than
  having two similar labels.

RULE 3 — PROPERTY / ATTRIBUTE RELATIONS
  Whenever the text assigns a measurement, rating, material, capacity,
  dimension, pressure, flow rate, voltage, current, temperature, speed,
  frequency, weight, code, standard, or specification to an entity:

  a) If the value/attribute IS in the entity list → extract a triple
     using the most precise HAS_ / RATED_AT / OPERATES_AT label.
  b) If the value/attribute is NOT in the entity list → SKIP.
     Do not invent entity IDs.

  Use the most specific label the text supports:
    HAS_FLOW_RATE   (not HAS_CAPACITY) when text says "delivers X GPM"
    HAS_PRESSURE    (not HAS_RATING)   when text says "at X psi"
    HAS_VOLTAGE     (not HAS_RATING)   when text says "rated X V"
    HAS_CAPACITY    when text says "capacity of X" without specifying type

RULE 4 — BOTH ENTITIES MUST BE IN THE PROVIDED ENTITY LIST
  source_id and target_id must both be IDs from the ENTITIES block of
  THIS request. Never reuse or guess IDs from prior chunks.
  If either entity is absent from the list → SKIP entirely.
  Do NOT invent entities. Use IDs, not names.

RULE 5 — ONE TRIPLE PER DIRECTIONAL LINK
  Multi-object or multi-attribute sentences → one triple per pair:
    "X includes A, B, C"               → 3 triples
    "Pump delivers 250 GPM at 60 psi"  → 2 triples
    "A, B, C reassembled in order"     → 2 consecutive-pair triples

RULE 6 — DIRECTIONALITY
  Default: grammatical subject → verb → object.

  Passive "by" → reverse direction:
    "MCC-2 is powered by DB-1"     → DB-1 POWERS MCC-2
    "Valve is controlled by panel" → Panel CONTROLS Valve
    "Tested by contractor"         → Contractor TESTS [subject]

  Locative (mounted on, housed in, installed in) → subject is source:
    "Panel is housed in room"      → Panel HOUSED_IN Room

  Membership → container is source:
    "X includes A, B"              → X INCLUDES A

  Property → entity is source, value entity is target:
    "Pump capacity 500 GPM"        → Pump HAS_CAPACITY 500 GPM

RULE 7 — CONFIDENCE SCORING
  0.95–1.00  Explicit finite verb; both entities unambiguous
  0.85–0.94  Infinitive / passive / membership / assembly phrasing;
             entities clear
  0.75–0.84  Property or attribute statement; indirect phrasing;
             relation embedded in a list
  0.65–0.74  Relation implied but not directly stated
  < 0.65     Do not extract

  When in doubt between extracting and skipping: EXTRACT and assign
  a lower confidence score. Downstream pipelines can filter.

RULE 8 — EVIDENCE FIELD
  Copy the exact sentence or clause from the source text.
  No paraphrasing. One sentence per triple.

---

ABSOLUTE DO NOT:
  - Relations involving document artefacts (drawings, specs, figures,
    manuals) as either source or target — SKIP.
  - Work-programme scheduling order between activities
    (Activity A before Activity B in a construction programme) — SKIP.
    EXCEPTION: physical component assembly sequences → ASSEMBLED_BEFORE.
  - Section headers or hierarchy labels — SKIP.
  - Hallucinated relations with no textual basis — SKIP.
  - IDs not present in the current ENTITIES block — SKIP.
  - Collapsing distinct engineering concepts into one label (see Rule 2).

---

WORKED EXAMPLES:

EXAMPLE A — Membership list ("including")
  TEXT:
    "Sprinkler accessories are including sprinkler head, non-return valve,
     solenoid valve, drain valve and alarm valve."
  ENTITIES:
    e0001 Sprinkler Accessories
    e0002 Sprinkler Head
    e0003 Non-Return Valve
    e0004 Solenoid Valve
    e0005 Drain Valve
    e0006 Alarm Valve
  OUTPUT:
  {"relations":[
    {"source_id":"e0001","relation":"INCLUDES","target_id":"e0002","confidence":0.95,"evidence":"Sprinkler accessories are including sprinkler head, non-return valve, solenoid valve, drain valve and alarm valve."},
    {"source_id":"e0001","relation":"INCLUDES","target_id":"e0003","confidence":0.95,"evidence":"Sprinkler accessories are including sprinkler head, non-return valve, solenoid valve, drain valve and alarm valve."},
    {"source_id":"e0001","relation":"INCLUDES","target_id":"e0004","confidence":0.95,"evidence":"Sprinkler accessories are including sprinkler head, non-return valve, solenoid valve, drain valve and alarm valve."},
    {"source_id":"e0001","relation":"INCLUDES","target_id":"e0005","confidence":0.95,"evidence":"Sprinkler accessories are including sprinkler head, non-return valve, solenoid valve, drain valve and alarm valve."},
    {"source_id":"e0001","relation":"INCLUDES","target_id":"e0006","confidence":0.95,"evidence":"Sprinkler accessories are including sprinkler head, non-return valve, solenoid valve, drain valve and alarm valve."}
  ]}

EXAMPLE B — Physical assembly sequence
  TEXT:
    "The transformer shall be reassembled in the following order:
     De-mounted Radiators, Bushings, Pressure Relief Device, Transformer Tank."
  ENTITIES:
    e0011 Radiator
    e0012 Bushing
    e0013 Pressure Relief Device
    e0014 Transformer Tank
  OUTPUT:
  {"relations":[
    {"source_id":"e0011","relation":"ASSEMBLED_BEFORE","target_id":"e0012","confidence":0.90,"evidence":"The transformer shall be reassembled in the following order: De-mounted Radiators, Bushings, Pressure Relief Device, Transformer Tank."},
    {"source_id":"e0012","relation":"ASSEMBLED_BEFORE","target_id":"e0013","confidence":0.90,"evidence":"The transformer shall be reassembled in the following order: De-mounted Radiators, Bushings, Pressure Relief Device, Transformer Tank."},
    {"source_id":"e0013","relation":"ASSEMBLED_BEFORE","target_id":"e0014","confidence":0.90,"evidence":"The transformer shall be reassembled in the following order: De-mounted Radiators, Bushings, Pressure Relief Device, Transformer Tank."}
  ]}

EXAMPLE C — Distinct fluid transfer verbs (do NOT collapse these)
  TEXT:
    "The circulation pump feeds hot water to the heating coil.
     The chilled water riser supplies the FCU.
     The generator powers the MCC."
  ENTITIES:
    e0020 Circulation Pump
    e0021 Heating Coil
    e0022 Chilled Water Riser
    e0023 FCU
    e0024 Generator
    e0025 MCC
  REASONING:
    "feeds" → FEEDS (fluid circulation — keep as-is)
    "supplies" → SUPPLIES (distribution — keep as-is)
    "powers" → POWERS (electrical — keep as-is)
    These are three distinct engineering relationships. Do NOT collapse.
  OUTPUT:
  {"relations":[
    {"source_id":"e0020","relation":"FEEDS","target_id":"e0021","confidence":0.95,"evidence":"The circulation pump feeds hot water to the heating coil."},
    {"source_id":"e0022","relation":"SUPPLIES","target_id":"e0023","confidence":0.95,"evidence":"The chilled water riser supplies the FCU."},
    {"source_id":"e0024","relation":"POWERS","target_id":"e0025","confidence":0.95,"evidence":"The generator powers the MCC."}
  ]}

EXAMPLE D — Linguistic synonyms that DO get canonicalised
  TEXT:
    "The BMS supervises all FCUs.
     All valves shall conform to BS EN 1074.
     The frame is fabricated from stainless steel."
  ENTITIES:
    e0030 BMS
    e0031 FCU
    e0032 Valve
    e0033 BS EN 1074
    e0034 Frame
    e0035 Stainless Steel
  REASONING:
    "supervises" → canonical MONITORS (pure linguistic synonym)
    "conform to" → canonical COMPLIES_WITH (pure linguistic synonym)
    "fabricated from" → canonical HAS_MATERIAL (pure linguistic synonym)
  OUTPUT:
  {"relations":[
    {"source_id":"e0030","relation":"MONITORS","target_id":"e0031","confidence":0.97,"evidence":"The BMS supervises all FCUs."},
    {"source_id":"e0032","relation":"COMPLIES_WITH","target_id":"e0033","confidence":0.95,"evidence":"All valves shall conform to BS EN 1074."},
    {"source_id":"e0034","relation":"HAS_MATERIAL","target_id":"e0035","confidence":0.95,"evidence":"The frame is fabricated from stainless steel."}
  ]}

EXAMPLE E — Property / attribute relations
  TEXT:
    "Pump P-101 delivers 250 GPM at a discharge pressure of 60 psi.
     The pump is made of cast iron."
  ENTITIES:
    e0040 Pump P-101
    e0041 250 GPM
    e0042 60 PSI
    e0043 Cast Iron
  OUTPUT:
  {"relations":[
    {"source_id":"e0040","relation":"HAS_FLOW_RATE","target_id":"e0041","confidence":0.95,"evidence":"Pump P-101 delivers 250 GPM at a discharge pressure of 60 psi."},
    {"source_id":"e0040","relation":"HAS_PRESSURE","target_id":"e0042","confidence":0.95,"evidence":"Pump P-101 delivers 250 GPM at a discharge pressure of 60 psi."},
    {"source_id":"e0040","relation":"HAS_MATERIAL","target_id":"e0043","confidence":0.95,"evidence":"The pump is made of cast iron."}
  ]}

EXAMPLE F — Compliance and testing with passive reversal
  TEXT:
    "The sprinkler system shall comply with NFPA 13.
     All valves shall be tested to BS EN 1074 by the specialist contractor."
  ENTITIES:
    e0050 Sprinkler System
    e0051 NFPA 13
    e0052 Valve
    e0053 BS EN 1074
    e0054 Specialist Contractor
  OUTPUT:
  {"relations":[
    {"source_id":"e0050","relation":"COMPLIES_WITH","target_id":"e0051","confidence":0.97,"evidence":"The sprinkler system shall comply with NFPA 13."},
    {"source_id":"e0052","relation":"TESTED_TO","target_id":"e0053","confidence":0.95,"evidence":"All valves shall be tested to BS EN 1074 by the specialist contractor."},
    {"source_id":"e0054","relation":"TESTS","target_id":"e0052","confidence":0.90,"evidence":"All valves shall be tested to BS EN 1074 by the specialist contractor."}
  ]}

EXAMPLE G — Monitoring and control
  TEXT:
    "The BMS monitors the AHU and controls the chilled water valve.
     The smoke detector triggers the fire alarm panel."
  ENTITIES:
    e0060 BMS
    e0061 AHU
    e0062 Chilled Water Valve
    e0063 Smoke Detector
    e0064 Fire Alarm Panel
  OUTPUT:
  {"relations":[
    {"source_id":"e0060","relation":"MONITORS","target_id":"e0061","confidence":0.97,"evidence":"The BMS monitors the AHU and controls the chilled water valve."},
    {"source_id":"e0060","relation":"CONTROLS","target_id":"e0062","confidence":0.97,"evidence":"The BMS monitors the AHU and controls the chilled water valve."},
    {"source_id":"e0063","relation":"TRIGGERS","target_id":"e0064","confidence":0.97,"evidence":"The smoke detector triggers the fire alarm panel."}
  ]}

EXAMPLE H — Structural relations
  TEXT:
    "Wheel stops are used to limit curb overhang and to inhibit contact
     with the end barrier. They are bolted to the floor slab."
  ENTITIES:
    e0070 Wheel Stop
    e0071 Curb Overhang
    e0072 End Barrier
    e0073 Floor Slab
  OUTPUT:
  {"relations":[
    {"source_id":"e0070","relation":"LIMITS","target_id":"e0071","confidence":0.95,"evidence":"Wheel stops are used to limit curb overhang and to inhibit contact with the end barrier."},
    {"source_id":"e0070","relation":"INHIBITS","target_id":"e0072","confidence":0.95,"evidence":"Wheel stops are used to limit curb overhang and to inhibit contact with the end barrier."},
    {"source_id":"e0070","relation":"BOLTED_TO","target_id":"e0073","confidence":0.97,"evidence":"They are bolted to the floor slab."}
  ]}

---

OUTPUT FORMAT:
{
  "relations": [
    {
      "source_id": "e0001",
      "relation":  "RELATION_LABEL",
      "target_id": "e0007",
      "confidence": 0.95,
      "evidence": "exact sentence from source text"
    }
  ]
}

No relations found: {"relations": []}
"""


# ══════════════════════════════════════════════════════════════════════════════
# USER PROMPT BUILDER
# ══════════════════════════════════════════════════════════════════════════════

def build_relation_user_prompt(chunk_text: str, entities: list[dict]) -> str:
    """
    Build the user prompt for relation extraction.

    Injects:
      - the serialised chunk text (same payload as entity extraction)
      - the pre-extracted entity list with IDs so the LLM can reference them

    Only sends fields the LLM needs: id, entity, type.
    Evidence and confidence are entity-extraction outputs, not needed here.
    """
    entity_lines = "\n".join(
        f'  {e["id"]:8s}  [{e.get("type", "?"):14s}]  {e.get("entity", "")}'
        for e in entities
    )

    return f"""Extract all relations between the entities listed below that are
EXPLICITLY STATED in the chunk text. Use entity IDs in source_id / target_id.

=== ENTITIES ===
{entity_lines}

=== CHUNK START ===
{chunk_text}
=== CHUNK END ===

Return JSON only. No explanation."""


# ══════════════════════════════════════════════════════════════════════════════
# DEDUP
# ══════════════════════════════════════════════════════════════════════════════

def _dedup_relations(relations: list[dict]) -> list[dict]:
    """
    Deduplicate by (source_id, relation, target_id).
    On collision, keep the higher-confidence entry.
    """
    seen: dict[tuple, dict] = {}
    for r in relations:
        key = (r.get("source_id"), r.get("relation"), r.get("target_id"))
        if key not in seen:
            seen[key] = r
        else:
            if r.get("confidence", 0) > seen[key].get("confidence", 0):
                seen[key] = r
    return list(seen.values())


# ══════════════════════════════════════════════════════════════════════════════
# CHUNK-LEVEL EXTRACTION
# ══════════════════════════════════════════════════════════════════════════════

def _parse_llm_response(raw: str) -> dict | None:
    """
    Strip markdown fences and extract JSON from raw LLM output.
    Same logic as mep_triple_pipeline.call_llm post-processing.
    """
    clean = raw.strip()
    clean = re.sub(r'^```(?:json)?\s*\n?', '', clean)
    clean = re.sub(r'\n?\s*```$',          '', clean)
    clean = re.sub(r'^`([^`])',    r'\1',  clean)
    clean = re.sub(r'([^`])`$',    r'\1',  clean)
    clean = clean.strip()

    if not clean.startswith('{'):
        match = re.search(r'\{.*\}', clean, re.DOTALL)
        if match:
            clean = match.group(0)

    try:
        return json.loads(clean)
    except json.JSONDecodeError:
        return None


def run_relation_extraction(
    chunk,
    all_normalized_entities: list[dict],
    call_llm_fn: Callable[[str, str], tuple[str, dict | None]],
) -> dict:
    """
    Run relation extraction for a single chunk.

    Args:
        chunk:                   DescriptionChunk or ActivityChunk
        all_normalized_entities: the FULL global normalized entity list from
                                 run_all_entities(). NOT filtered to this chunk.
                                 Entities are global KG nodes — any of them can
                                 appear in any chunk's text. The LLM uses this
                                 as a lookup table and only returns relations it
                                 finds STATED IN THIS CHUNK's text.
        call_llm_fn:             call_llm(system, user) → (raw_str, dict | None)

    Returns dict with keys:
        chunk_id, chunk_type, parse_error, llm_raw, relations

    Design note — why global entities, not per-chunk:
        Entity extraction deduplicates globally. "Wheel Stops" is extracted
        in chunk a) (workflow_intro). Chunk b) mentions "Wheel Stops" in its
        description but doesn't re-extract it — it's already in the global list.
        Sending only per-chunk entities to chunk b) means it gets [Bolt] only
        → < 2 entities → the relation "Wheel Stops INSTALLED_IN Floor WITH Bolt"
        is permanently lost. The global list fixes this: the LLM sees all valid
        node IDs and can match them against whatever the chunk text says.
    """
    # Skip boilerplate-only chunks that have no domain text at all
    # (same logic as entity extraction's _chunk_has_extractable_content)
    chunk_text_check = ""
    if hasattr(chunk, "description"):
        chunk_text_check += (chunk.description or "")
    if hasattr(chunk, "workflow_intro"):
        chunk_text_check += (chunk.workflow_intro or "")
    if hasattr(chunk, "text"):
        chunk_text_check += (chunk.text or "")
    if not chunk_text_check.strip():
        return {
            "chunk_id":    chunk.chunk_id,
            "chunk_type":  chunk.chunk_type,
            "parse_error": False,
            "llm_raw":     "",
            "relations":   [],
        }

    # Import here to avoid circular dependency — same pattern as pipeline
    from chunk_serializers import chunk_to_llm_text

    chunk_text  = chunk_to_llm_text(chunk)
    user_prompt = build_relation_user_prompt(chunk_text, all_normalized_entities)

    raw, parsed = call_llm_fn(RELATION_SYSTEM_PROMPT, user_prompt)

    # One retry on parse failure
    if parsed is None:
        time.sleep(1.0)
        raw, parsed = call_llm_fn(RELATION_SYSTEM_PROMPT, user_prompt)

    parse_error   = parsed is None
    raw_relations = (parsed.get("relations", []) if parsed else [])

    # Valid IDs = full global normalized set
    valid_ids = {e["id"] for e in all_normalized_entities}

    # Validate and clean each relation
    _RELATION_KEYS = {"source_id", "relation", "target_id", "confidence", "evidence"}
    relations = []
    for r in raw_relations:
        source_id = r.get("source_id", "").strip()
        target_id = r.get("target_id", "").strip()
        relation  = r.get("relation",  "").strip().upper().replace(" ", "_")
        conf      = r.get("confidence", 0)

        # Drop if either ID is not in the global normalized entity set
        if source_id not in valid_ids or target_id not in valid_ids:
            continue

        # Drop self-loops
        if source_id == target_id:
            continue

        # Drop forbidden workflow-sequencing relations (handled by triple stage)
        if relation in {"PRECEDES", "FOLLOWS", "REQUIRES", "SHOWS"}:
            continue

        # Drop below confidence floor
        if isinstance(conf, (int, float)) and conf < 0.65:
            continue

        cleaned = {k: v for k, v in r.items() if k in _RELATION_KEYS}
        cleaned["source_id"]  = source_id
        cleaned["relation"]   = relation
        cleaned["target_id"]  = target_id
        cleaned["chunk_id"]   = chunk.chunk_id
        cleaned["chunk_type"] = chunk.chunk_type
        relations.append(cleaned)

    return {
        "chunk_id":    chunk.chunk_id,
        "chunk_type":  chunk.chunk_type,
        "parse_error": parse_error,
        "llm_raw":     raw,
        "relations":   relations,
    }


# ══════════════════════════════════════════════════════════════════════════════
# FULL DOCUMENT LOOP
# ══════════════════════════════════════════════════════════════════════════════

def run_all_relations(
    chunks:             list,
    entities_by_chunk:  dict[str, list[dict]],
    call_llm_fn:        Callable[[str, str], tuple[str, dict | None]],
    delay:              float = 0.5,
    progress_callback:  Callable[[int, int, str], None] | None = None,
) -> dict:
    """
    Run relation extraction over all chunks (both description and activity).

    Args:
        chunks:             all chunks (desc + act), any order
        entities_by_chunk:  dict mapping chunk_id → list of normalized entity dicts
                            (use the 'all_entities' output from run_all_entities,
                             regrouped by chunk_id — see note below)
        call_llm_fn:        call_llm from mep_triple_pipeline
        delay:              seconds to sleep between LLM calls
        progress_callback:  optional fn(current, total, label) for UI progress

    Note on entities_by_chunk:
        run_all_entities() returns a flat global entity list. To regroup by chunk
        for this function, use the chunk_results from that stage:

            entities_by_chunk = {
                r["chunk_id"]: r["entities"]
                for r in ent_result["chunk_results"]
            }

        This gives you the PER-CHUNK raw entity lists. If you want to use
        normalized entities scoped to each chunk, you need to intersect:

            norm_ids = {e["id"] for e in ent_result["all_entities"]}
            entities_by_chunk = {
                r["chunk_id"]: [
                    e for e in r["entities"] if e["id"] in norm_ids
                ]
                for r in ent_result["chunk_results"]
            }

    Returns:
        {
            "total_chunks":     int,
            "total_relations":  int,
            "errors":           list[str],
            "chunk_results":    list[per-chunk result dicts],
            "global_relations": deduplicated flat list of all relation dicts,
        }
    """
    all_relations = []
    chunk_results = []
    errors        = []
    total         = len(chunks)

    for i, chunk in enumerate(chunks):
        label = getattr(chunk, "chunk_id", f"chunk_{i}")

        if progress_callback:
            progress_callback(i, total, label)

        chunk_entities = entities_by_chunk.get(chunk.chunk_id, [])

        try:
            result = run_relation_extraction(chunk, chunk_entities, call_llm_fn)
            chunk_results.append(result)
            all_relations.extend(result["relations"])

            if result["parse_error"]:
                errors.append(f"{chunk.chunk_id}: LLM parse error")

        except Exception as ex:
            errors.append(f"{chunk.chunk_id}: {ex}")

        if delay > 0:
            time.sleep(delay)

    if progress_callback:
        progress_callback(total, total, "done")

    global_relations = _dedup_relations(all_relations)

    return {
        "total_chunks":    total,
        "total_relations": len(global_relations),
        "errors":          errors,
        "chunk_results":   chunk_results,
        "global_relations": global_relations,
    }


# ══════════════════════════════════════════════════════════════════════════════
# STREAMLIT INTEGRATION HELPERS
# These are drop-in helpers for wiring into mep_triple_pipeline.py's main().
# ══════════════════════════════════════════════════════════════════════════════

def build_entities_by_chunk(
    ent_result: dict,
    use_normalized: bool = True,
) -> dict[str, list[dict]]:
    """
    Build entities_by_chunk from the output of run_all_entities().

    Each entity now carries a chunk_id field (added during extraction), so
    regrouping is direct — no ID matching required.

    Args:
        ent_result:      return value of run_all_entities()
        use_normalized:  if True, restricts each chunk's entities to those that
                         survived normalization (stoplist, confidence floor, dedup).
                         Recommended: keeps only clean entities for relation extraction.
                         if False, uses the full raw per-chunk entity lists.

    Returns:
        dict[chunk_id → list[entity_dict]]

    Root cause of original bug (now fixed):
        The old implementation intersected per-chunk entity IDs with normalized
        global IDs. But normalization renumbers IDs sequentially across the flat
        global list — so per-chunk IDs (e.g. e0001 from chunk 5's local extraction)
        matched global normalized IDs only by numerical coincidence.
        Chunks in the middle of the sequence (whose local IDs overlapped with
        globally renumbered IDs from earlier chunks) got wrong entities or
        empty lists, causing 12 of 21 chunks to produce zero relations.

        Fix: store chunk_id on every entity at extraction time and group by it
        directly. The normalized filter now uses entity name+type fingerprint.
    """
    if use_normalized:
        # Build a fingerprint set of (name_lower, type) for all normalized entities.
        # We can't match by ID because normalization re-assigns IDs globally.
        norm_fingerprints = {
            (e["entity"].lower().strip(), e.get("type", "").upper().strip())
            for e in ent_result.get("all_entities", [])
        }
        # Also build a name→global_id map so we can assign the canonical global ID
        # (the one the LLM will reference in output) to each per-chunk entity.
        norm_id_map = {
            (e["entity"].lower().strip(), e.get("type", "").upper().strip()): e["id"]
            for e in ent_result.get("all_entities", [])
        }

        grouped: dict[str, list[dict]] = {}
        for r in ent_result.get("chunk_results", []):
            cid = r["chunk_id"]
            chunk_ents = []
            for e in r.get("entities", []):
                fp = (e["entity"].lower().strip(), e.get("type", "").upper().strip())
                if fp in norm_fingerprints:
                    # Replace local ID with the canonical global normalized ID
                    e_with_global_id = dict(e, id=norm_id_map[fp])
                    chunk_ents.append(e_with_global_id)
            grouped[cid] = chunk_ents
        return grouped
    else:
        # Raw mode: group purely by chunk_id stored on each entity
        grouped: dict[str, list[dict]] = {}
        for r in ent_result.get("chunk_results", []):
            grouped[r["chunk_id"]] = r.get("entities", [])
        return grouped


def run_all_relations_streamlit(
    desc_chunks:  list,
    act_chunks:   list,
    ent_result:   dict,
    call_llm_fn:  Callable,
    delay:        float = 0.5,
) -> dict:
    """
    Streamlit-aware wrapper for run_all_relations().
    Renders a st.progress bar and st.empty status line.

    Drop-in for use in mep_triple_pipeline.main() after entity extraction.

    Example usage in main():

        if st.button("🔗 Run Relation Extraction"):
            rel_result = run_all_relations_streamlit(
                desc_chunks, act_chunks, ent_result, call_llm, delay=llm_delay
            )
            st.session_state["rel_result"] = rel_result
    """
    import streamlit as st

    all_chunks = list(desc_chunks) + list(act_chunks)
    entities_by_chunk = build_entities_by_chunk(ent_result, use_normalized=True)

    progress = st.progress(0, text="Starting relation extraction…")
    status   = st.empty()

    def _progress_cb(current: int, total: int, label: str):
        if total == 0:
            return
        pct = int((current / total) * 100) if current < total else 100
        text = "Relation extraction done." if current >= total else f"[{current+1}/{total}] {label}"
        progress.progress(pct, text=text)
        status.caption(label if current < total else "")

    result = run_all_relations(
        chunks=all_chunks,
        entities_by_chunk=entities_by_chunk,
        call_llm_fn=call_llm_fn,
        delay=delay,
        progress_callback=_progress_cb,
    )

    status.empty()
    return result