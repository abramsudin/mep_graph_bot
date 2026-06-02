"""
mep_full_pipeline.py — MEP Full Pipeline (All Chunks, Both Types)
=================================================================
Run: streamlit run mep_full_pipeline.py

What this does:
  1. Upload PDF → chunk_pdf() → description chunks + activity chunks
  2. Every chunk (both types) → LLM entity extraction
     - Description: hierarchy + text
     - Activity:    hierarchy + workflow_intro + description ONLY
                    (predecessors/successors/resources/figures excluded — rule-extracted)
  3. Every activity chunk → deterministic triple extraction
                          + LLM triple extraction (same filtered payload as entity step)
  4. Download entity JSON and/or triple JSON

Companion files required in the same folder:
  chunker.py          — PDF chunker (chunker.py you uploaded)
  chunk_serializers.py — serializers from this deliverable

FIX: UTF-8 encoding for download buttons and _slug() unicode normalization.
"""

from __future__ import annotations

import json
import re
import sys
import importlib.util
import os
import time
import unicodedata
from dataclasses import dataclass, field

import streamlit as st
from entity_normalizer import dedup_and_normalize_entities as _dedup_entities
from relation_chunk_viewer import render_chunk_relation_viewer
from relation_extractor import (
    run_all_relations_streamlit,
    build_entities_by_chunk,
)

st.set_page_config(
    page_title="MEP Full Pipeline",
    page_icon="🏗",
    layout="wide",
    initial_sidebar_state="expanded",
)


# ══════════════════════════════════════════════════════════════════════════════
# LOCAL DATACLASSES
# ══════════════════════════════════════════════════════════════════════════════

@dataclass
class _DescChunk:
    chunk_id:   str
    chunk_type: str = "description"
    chapter:    str = ""
    division:   str = ""
    system:     str = ""
    subsystem:  str = ""
    text:       str = ""
    page:       int = 0

@dataclass
class _ActChunk:
    chunk_id:          str
    chunk_type:        str = "activity"
    chapter:           str = ""
    division:          str = ""
    system:            str = ""
    subsystem:         str = ""
    workflow:          str = ""
    workflow_intro:    str = ""
    activity_letter:   str = ""
    activity_name:     str = ""
    description:       str = ""
    predecessors:      list = field(default_factory=list)
    predecessor_notes: list = field(default_factory=list)
    successors:        list = field(default_factory=list)
    successor_notes:   list = field(default_factory=list)
    resources:         list = field(default_factory=list)
    figures:           list = field(default_factory=list)
    page:              int  = 0


# ══════════════════════════════════════════════════════════════════════════════
# SERIALIZERS
# ══════════════════════════════════════════════════════════════════════════════

def description_chunk_to_llm_text(chunk) -> str:
    lines = [
        f"CHAPTER:   {chunk.chapter}",
        f"DIVISION:  {chunk.division}",
        f"SYSTEM:    {chunk.system}",
        f"SUBSYSTEM: {chunk.subsystem}",
        f"CHUNK_TYPE: DESCRIPTION",
        "",
        f"TEXT:\n{chunk.text.strip()}",
    ]
    return "\n".join(lines)


def activity_chunk_to_llm_text(chunk) -> str:
    # FIX: never send a blank WORKFLOW — fall back to activity name so the
    # LLM has domain context even for orphaned mid-sequence activities
    workflow_display = chunk.workflow
    if not workflow_display:
        workflow_display = re.sub(
            r'^(Installation|Assembly|Wiring|Testing|Commissioning)\s+(of\s+)?',
            '', chunk.activity_name, flags=re.IGNORECASE
        ).strip() or chunk.activity_name

    lines = [
        f"CHAPTER:   {chunk.chapter}",
        f"DIVISION:  {chunk.division}",
        f"SYSTEM:    {chunk.system}",
        f"SUBSYSTEM: {chunk.subsystem}",
        f"CHUNK_TYPE: ACTIVITY",
        f"WORKFLOW:  {workflow_display}",
        f"ACTIVITY:  ({chunk.activity_letter.upper()}) {chunk.activity_name}",
        "",
    ]
    if chunk.workflow_intro and chunk.workflow_intro.strip():
        lines += ["WORKFLOW_INTRO:", chunk.workflow_intro.strip(), ""]
    if chunk.description and chunk.description.strip():
        lines += ["DESCRIPTION:", chunk.description.strip()]
    return "\n".join(lines)


def chunk_to_llm_text(chunk) -> str:
    if chunk.chunk_type == "description":
        return description_chunk_to_llm_text(chunk)
    return activity_chunk_to_llm_text(chunk)


# ══════════════════════════════════════════════════════════════════════════════
# LLM CALLER (OpenRouter)
# ══════════════════════════════════════════════════════════════════════════════

OPENROUTER_MODELS = {
    "Gemini 2.0 Flash (free)": "google/gemini-2.0-flash-exp:free",
    "GPT-4o":                  "openai/gpt-4o",
    "GPT-4o Mini":             "openai/gpt-4o-mini",
    "Llama 3.1 70B (free)":   "meta-llama/llama-3.1-70b-instruct:free",
}


def call_llm(system_prompt: str, user_prompt: str) -> tuple[str, dict | None]:
    import urllib.request

    api_key = st.session_state.get("openrouter_api_key", "").strip()
    model   = st.session_state.get("selected_model", "google/gemini-2.0-flash-exp:free")

    if not api_key:
        raise ValueError("No API key set.")

    payload = json.dumps({
        "model":       model,
        "max_tokens":  2000,
        "temperature": 0,
        "top_p":       1,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user",   "content": user_prompt},
        ],
    }).encode("utf-8")

    req = urllib.request.Request(
        "https://openrouter.ai/api/v1/chat/completions",
        data=payload,
        headers={
            "Authorization": f"Bearer {api_key}",
            "Content-Type":  "application/json",
            "HTTP-Referer":  "https://mep-full-pipeline",
            "X-Title":       "MEP Full Pipeline",
        },
        method="POST",
    )

    try:
        with urllib.request.urlopen(req, timeout=60) as resp:
            data = json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as e:
        body = e.read().decode("utf-8")
        raise RuntimeError(f"OpenRouter HTTP {e.code}: {body}")

    raw   = data["choices"][0]["message"]["content"].strip()

    # Strip all markdown fence variants GPT-4o Mini produces:
    #   ```json ... ```
    #   ``` ... ```
    #   `{ ... }`   (single backtick wrapping)
    clean = raw
    clean = re.sub(r'^```(?:json)?\s*\n?', '', clean)   # opening fence
    clean = re.sub(r'\n?\s*```$', '', clean)              # closing fence
    clean = re.sub(r'^`([^`])', r'\1', clean)             # single opening backtick
    clean = re.sub(r'([^`])`$', r'\1', clean)             # single closing backtick
    clean = clean.strip()

    # If the model returned prose instead of JSON, try to extract the JSON object
    if not clean.startswith('{'):
        json_match = re.search(r'\{.*\}', clean, re.DOTALL)
        if json_match:
            clean = json_match.group(0)

    try:
        return raw, json.loads(clean)
    except json.JSONDecodeError:
        return raw, None
ENTITY_SYSTEM_PROMPT = """
Return ONLY a valid JSON object. No markdown, no explanation, no preamble.
If uncertain between extracting or skipping, EXTRACT IT.

---

ROLE:
You are an MEP engineering entity extractor for a Knowledge Graph.
Your output feeds a relation-extraction pipeline.
Missing entities break the graph. Prefer over-extraction to under-extraction.

---

PRIMARY GOAL:
Extract every named entity that could appear as a subject or object
in an engineering sentence of the form:

  [Entity A] → [verb] → [Entity B]

Examples:
  Drive Unit → produces → Lift Movement
  Over Speed Governor → limits → Speed
  CHW Supply Pipe → connects → Air Handling Unit
  Protection Screen → guards → Travelling Area
  Hoisting Ropes → connect → Counterweight
  Wheel Stops → prevent → Encroachment
  Buffers → protect → Lift

If you can imagine a plausible engineering verb between two entities,
extract both.

This includes entities appearing in installation, support, movement,
control, connection, protection, transport, regulation, measurement,
fastening, and operation contexts.

---

EXTRACTION SOURCES (in priority order):
1. DESCRIPTION
2. WORKFLOW_INTRO
3. ACTIVITY TITLE — only if description has no entity

DO NOT extract from:
- predecessor/successor lists
- resource tables
- figure captions
- hierarchy labels (e.g. "Division 14")

---

HARD REJECT — THESE STRINGS MUST NEVER APPEAR AS ENTITY NAMES:

The following words are forbidden as standalone entity names regardless
of any other rule, including RULE 7:

  "Equipment", "Component", "System", "Unit", "Process",
  "Materials", "Item", "Object", "Parts", "Installation Process"

If the entity name matches any word above exactly → SKIP IT.
RULE 7 does NOT override this list.

Valid only when modified:
  "Equipment" alone → SKIP
  "Turnstile Equipment" → EXTRACT as EQUIPMENT
  "Process" alone → SKIP
  "Commissioning Process" → EXTRACT as PROCESS
  "Materials" alone → SKIP
  "Chemical Blended Epoxy" → EXTRACT as MATERIAL

---

ENTITY TYPES:

Assign the MOST SPECIFIC type that fits.
Always prefer EQUIPMENT, COMPONENT, STRUCTURE, CONTROL, SAFETY, or ACCESSORY
over OBJECT. Use OBJECT only as a genuine last resort when no other type fits.

SYSTEM        — Integrated multi-component system
                Fire Alarm System, HVAC System, BMS System

EQUIPMENT     — Standalone machine or assembly
                Turnstile, Chiller, Lift, Drive Unit, Wheel Stop,
                Weighing System

COMPONENT     — Physical part of a larger assembly
                Guide Rails, Counterweight, Car Body, Rotor, Buffer Plate,
                Bedplate, Sheave, Shaft, Roller, Flange, Silent Block

VALVE         — Any flow-control valve
                OS&Y Valve, Float Valve, Check Valve, Gate Valve

INSTRUMENT    — Sensing or measuring device
                Pressure Gauge, Smoke Detector, Flow Switch, Thermostat

MATERIAL      — Raw material or consumable
                Galvanized Steel, Chemical Blended Epoxy, Concrete

PIPE          — Any pipe, tube, or piping element
                CHW Supply Pipe, Copper Pipe, Drain Line, Flexible Pipes

CABLE         — Any cable, wire, or wiring assembly
                Power Cable, Controller Wires, Earth Cable

FITTING       — Pipe or duct connector
                Elbow, Reducer, Expansion Joint, Coupling

CONNECTION    — Named interface or junction point
                Electrical Connection, Flanged Connection, Terminal Block

FLOW_PATH     — Named route for fluid or energy transport
                CHW Distribution Circuit, Return Main, Supply Loop

FLUID         — Engineering liquid or gas
                Chilled Water, Fuel Oil, FM-200 Gas, Refrigerant

SPACE         — Physical enclosed or bounded area
                Machine Room, Lift Shaft, Pump Room, Electrical Room

LOCATION      — Specific installation position
                Pit Level, Rooftop, Ground Floor, Ceiling Void

STRUCTURE     — Structural or civil element
                Support Frame, Base Frame, Steel Foundation, Slab,
                Metal Frame, Curb

CONTROL       — Control or switching mechanism
                Control Panel, Transfer Switch, MCB, MCCB,
                Over Speed Governor, Isolating Switch

SAFETY        — Safety device or protection mechanism
                Buffer, Protection Screen, Panic Bar, Emergency Stop
                NOTE: Buffers are SAFETY, not EQUIPMENT — they are
                protective devices, not standalone machines.

ACTIVITY      — Discrete engineering task
                Material Storage, Electric Wiring, Placement And Bolting,
                Conduit Installation

PROCESS       — Multi-step engineering sequence
                Testing And Commissioning, Handover Process,
                Inspection And Verification

ACCESSORY     — Auxiliary attachment or fitting
                Handrail, Shock Absorber, Anti-vibration Pad, Nameplate,
                Silent Blocks

MEASUREMENT   — Numeric value WITH an explicit unit
                24 VAC, 100 mm, 450 kW, 6 bar

PERSON        — Human actor, role, or user group
                Pedestrians, Operators, Maintenance Staff, Contractor

HAZARD        — Unsafe condition, risk, or obstruction
                Curb Overhang, Encroachment, Collision Risk, Short Circuit
                NOTE: Curb is a STRUCTURE. Curb Overhang is a HAZARD.
                The physical object and the unsafe condition are different entities.

INFRASTRUCTURE — Built-environment zone or usage area
                Parking Space, Walkway, Driveway, Loading Bay

FUNCTION      — Named engineering purpose or operational intent
                Safety For Pedestrians, Vehicle Separation, Smoke Extraction,
                Access Control, Load Distribution

STATE         — Operating condition, physical behavior, or parameter
                Speed, Tension, Temperature, Vibration, Lift Movement,
                Operating Pressure

OBJECT        — Generic physical object — USE ONLY IF NO OTHER TYPE FITS.
                Before assigning OBJECT, ask: could this be COMPONENT,
                STRUCTURE, ACCESSORY, CONTROL, or SAFETY instead?
                Examples where OBJECT is truly correct: Bolt, Gate, Barrier,
                Bracket (only when no engineering role is described).

---

EXTRACTION RULES:

RULE 1 — EXTRACT COMPOUND PHRASES IN FULL
  Good: "CHW Supply Pipe", "Opposing Parking Space", "Over Speed Governor"
  Bad:  "Pipe", "Space", "Governor"

RULE 2 — GENERIC WORDS ARE VALID WHEN MODIFIED
  "System" alone → skip
  "Fire Alarm System" → extract as SYSTEM
  "Process" alone → skip
  "Commissioning Process" → extract as PROCESS

RULE 3 — EXTRACT STATES AND BEHAVIORS EXPLICITLY NAMED
  "Speed", "Tension", "Temperature", "Lift Movement" → STATE
  Do not skip these — they are common relation objects.

RULE 4 — EXTRACT ALL ENTITIES FROM A SINGLE SENTENCE
  "Hoisting ropes connect the counterweight to the drive unit via the sheave."
  Extract:
    - Hoisting Ropes → COMPONENT
    - Counterweight  → COMPONENT
    - Drive Unit     → EQUIPMENT
    - Sheave         → COMPONENT
  Do not stop after the first entity found.

RULE 5 — EXTRACT EMBEDDED ENTITIES
  Extract entities inside prepositional, support, and installation phrases.
  "Drive unit installed on bedplate insulated by silent blocks."
  Extract: Drive Unit, Bedplate, Silent Blocks.

RULE 6 — LOW-SALIENCE PARTS ARE VALID
  Do not skip small structural or mounting parts.
  Single-word components are extractable — apply the relation test,
  not a length filter.
  Examples: Bedplate, Shaft, Roller, Flange, Terminal Block,
            Silent Block, Coupling, Anchor Bolt.

RULE 7 — WHEN IN DOUBT, EXTRACT
  This pipeline penalizes missing entities more than noise.
  If an entity passes the relationship test, extract it.
  EXCEPTION: RULE 7 never overrides the HARD REJECT list above.

RULE 8 — EXTRACT FUNCTIONS AND HAZARDS WHEN EXPLICITLY STATED
  Named engineering purpose → FUNCTION
  Named unsafe condition    → HAZARD
  Do not infer — extract only when explicitly stated in text.

RULE 9 — EXTRACT HUMAN ACTORS
  Any named role or user group → PERSON
  "Pedestrians", "Operators", "Engineer", "Maintenance Staff"

RULE 10 — CONNECTION AND MOUNTING PHRASES
  Pay close attention to entities in phrases like:
    connected to, mounted on, supported by, fixed to,
    attached to, linked with, supplied by, routed through.
  Extract both sides of the engineering interaction.

RULE 11 — RELATION-ANCHOR EXTRACTION
  When an engineering action or interaction is described, extract ALL
  participating physical, functional, structural, or operational entities
  attached to that interaction — not just the primary subject.

  Engineering interactions include:
    installation, support, fastening, rotation, insulation, suspension,
    vibration isolation, alignment, power transmission, fluid transport,
    protection, sensing, control, regulation, mounting, anchoring.

  Example:
  "Motor mounted on vibration-isolated steel bedplate using anchor bolts."
  Extract:
    - Motor              → EQUIPMENT
    - Steel Bedplate     → STRUCTURE
    - Vibration Isolators → ACCESSORY
    - Anchor Bolts       → COMPONENT

RULE 12 — OVERLAPPING SUB-ENTITIES
  When a compound phrase contains a sub-entity that appears independently
  elsewhere in the chunk with its own described properties or relations,
  extract the sub-entity as a separate node.

  Example: text mentions "Main Drive Unit Assembly" AND separately
  describes what the "Drive Unit" does → extract both.

  Do NOT decompose a compound phrase on first occurrence alone.
  Only extract a sub-entity if it independently participates in
  at least one other relation within the same chunk.

---

TYPE DISAMBIGUATION:

SAFETY vs HAZARD:
  SAFETY  — a protective device or mitigation mechanism
            (Protection Screen, Buffer, Emergency Stop, Panic Bar)
  HAZARD  — an unsafe condition, failure risk, or dangerous state
            (Encroachment, Collision Risk, Overload, Short Circuit)
  Test: does it protect? → SAFETY. Does it threaten? → HAZARD.

  Critical examples:
  - Buffers      → SAFETY (mechanical springs that protect the lift)
  - Curb         → STRUCTURE (the physical object)
  - Curb Overhang → HAZARD (the unsafe condition it creates)

STATE vs FUNCTION:
  STATE    — a measurable physical condition or operating parameter
             (Speed, Pressure, Tension, Temperature, Vibration)
  FUNCTION — an intended engineering purpose or operational goal
             (Access Control, Smoke Extraction, Vehicle Separation)
  Test: can you measure it with an instrument? → STATE.
        Is it a design objective? → FUNCTION.

EQUIPMENT vs COMPONENT:
  EQUIPMENT — operates independently or is the primary assembly
              (Drive Unit, Chiller, Turnstile, Lift, Weighing System)
  COMPONENT — exists as a part of a larger named assembly
              (Bedplate, Sheave, Rotor, Silent Block, Car Body)
  Test: can it function without being part of something else? → EQUIPMENT.
        Is it described as part of another entity? → COMPONENT.

CONTROL vs EQUIPMENT:
  CONTROL  — a device that regulates, limits, switches, or governs
             (Over Speed Governor, Isolating Switch, MCB, Transfer Switch)
  EQUIPMENT — a machine that performs work or transforms energy
             (Motor, Pump, Chiller, Drive Unit)
  Test: does it regulate or limit something? → CONTROL.
        Does it perform mechanical or electrical work? → EQUIPMENT.

OBJECT — last resort only:
  Before assigning OBJECT, cycle through every other type.
  If the entity has a mounting, fastening, insulating, or protective role
  → use COMPONENT, STRUCTURE, ACCESSORY, or SAFETY respectively.
  OBJECT is correct only when the entity is a generic item with no
  described engineering function in the text.

---

ABBREVIATIONS:
- Preserve domain abbreviations exactly as written (AHU, FCU, MCC, UPS, CHW).
- If the expanded form appears nearby, prefer the expanded form as canonical.
- Otherwise retain the abbreviation as the entity name.

---

SURFACE FORM PRESERVATION:
- Preserve qualifying modifiers that carry engineering identity.
  "Main Drive Unit", "Auxiliary Drive Unit", "Emergency Drive Unit"
  may be DIFFERENT graph nodes — do not merge them.
- Only deduplicate when two phrases clearly refer to the same component
  within the same chunk with no functional distinction.
- Use the longest, most complete phrase found in text.

---

ABSOLUTE DO NOT EXTRACT:
- Standalone vague words: "system", "unit", "process", "item", "object"
- Gerunds without engineering meaning: "checking", "handling", "doing"
- Document references: "drawings", "manuals", "specifications"
- Hierarchy labels: "Division 14", "Section 3.2"
- Pure adjectives or adverbs: "important", "properly", "additional"
- Hallucinated or inferred entities not present in the text

NOTE: "Support Frame", "Alignment Bracket", "Clearance Space" are valid
engineering entities — do not suppress them due to the modifier words.

---

CONFIDENCE SCORING:
0.90–1.00  Named entity, unambiguous type, directly stated in text
0.75–0.89  Named entity, minor type ambiguity, clearly present in text
0.65–0.74  Named entity, borderline type — STILL EXTRACT
< 0.65     Do not extract

Type ambiguity automatically caps confidence at 0.80 maximum.
If you assigned 0.95 to an entity with type ambiguity, lower it to 0.80.

---

NORMALIZATION:
- Title Case for all entity names
- Singular canonical form unless plural is the natural engineering term
  ("Power Cable" not "Power Cables" — "Guide Rails" preserved)
- evidence field: copy the exact source sentence verbatim

---

OUTPUT FORMAT:
{
  "entities": [
    {
      "id": "e1",
      "entity": "Entity Name",
      "type": "TYPE",
      "source": "description",
      "confidence": 0.95,
      "evidence": "exact sentence from source text"
    }
  ]
}

source values: "description" | "workflow_intro" | "activity_title"
No entities found: {"entities": []}
"""


def build_entity_user_prompt(chunk_text: str) -> str:
    return f"""Extract all MEP engineering entities from the chunk below.

When uncertain, extract rather than skip — missing entities break the graph.
Extract ALL entities from each sentence, not just the main subject.

=== CHUNK START ===
{chunk_text}
=== CHUNK END ===

Return JSON only. No explanation."""


_global_entity_counter = 0  # globally unique entity ID counter


_FILLER_ONLY_PATTERN = re.compile(
    r'^(it is (very )?important to check and store|'
    r'it is (very )?important to|'
    r'this activity (covers|involves|includes))\b',
    re.IGNORECASE,
)

_MIN_DOMAIN_WORDS = re.compile(
    r'\b(install|equipment|system|pipe|cable|valve|pump|motor|lift|'
    r'hvac|duct|panel|switch|wir|connect|mount|bolt|fit|sensor|'
    r'detector|chiller|buffer|rail|rope|shaft|room|floor|unit)\w*\b',
    re.IGNORECASE,
)


def _chunk_has_extractable_content(chunk) -> bool:
    """
    Return False only when the chunk has zero extractable content:
    - No workflow_intro (or empty), AND
    - Description is pure boilerplate with no domain vocabulary

    If workflow_intro has ANY content, always send to LLM —
    it may contain entities even when description is filler.
    """
    workflow_intro = (getattr(chunk, "workflow_intro", "") or "").strip()
    description    = (getattr(chunk, "description",    "") or "").strip()

    # workflow_intro has content → always extractable
    if workflow_intro:
        return True

    # No workflow_intro — check if description is pure filler
    if not description:
        return False

    if _FILLER_ONLY_PATTERN.match(description):
        if not _MIN_DOMAIN_WORDS.search(description):
            return False

    return True


def run_entity_extraction(chunk) -> dict:
    global _global_entity_counter

    # Skip LLM entirely for boilerplate-only chunks — avoids parse errors
    # on activities whose description is pure filler (e.g. material storage
    # activities with no domain content).
    if not _chunk_has_extractable_content(chunk):
        return {
            "chunk_id":    chunk.chunk_id,
            "chunk_type":  chunk.chunk_type,
            "parse_error": False,
            "raw":         "",
            "entities":    [],
        }

    chunk_text  = chunk_to_llm_text(chunk)
    user_prompt = build_entity_user_prompt(chunk_text)
    raw, parsed = call_llm(ENTITY_SYSTEM_PROMPT, user_prompt)

    # Retry once on parse failure (LLM occasionally returns malformed JSON)
    if parsed is None:
        time.sleep(1.0)
        raw, parsed = call_llm(ENTITY_SYSTEM_PROMPT, user_prompt)

    # DEBUG: log raw LLM response for any chunk that fails to parse
    if parsed is None:
        st.warning(f"❌ Parse failed for: `{chunk.chunk_id}`")
        st.code(raw, language="text")

    # Keep only the core entity fields + chunk provenance for regrouping
    _ENTITY_KEYS = {"entity", "type", "source", "confidence", "evidence"}
    entities = []
    for e in (parsed.get("entities", []) if parsed else []):
        _global_entity_counter += 1
        entity = {k: v for k, v in e.items() if k in _ENTITY_KEYS}
        entity["id"]       = f"e{_global_entity_counter:04d}"         # globally unique ID
        entity["type"]     = str(entity.get("type", "")).upper().strip()
        entity["chunk_id"] = chunk.chunk_id                            # FIX: provenance for relation stage
        entities.append(entity)

    return {
        "chunk_id":    chunk.chunk_id,
        "chunk_type":  chunk.chunk_type,
        "parse_error": parsed is None,
        "raw":         raw,
        "entities":    entities,
    }


# ══════════════════════════════════════════════════════════════════════════════
# TRIPLE EXTRACTION — DETERMINISTIC STAGE
# ══════════════════════════════════════════════════════════════════════════════

def _normalize_unicode(text: str) -> str:
    """
    Normalize unicode to NFC, then replace all unicode space variants
    (narrow no-break space U+202F, no-break space U+00A0, etc.) with
    a regular ASCII space before slugging.
    """
    text = unicodedata.normalize("NFC", text)
    # Replace any unicode whitespace / space separator that isn't plain ASCII space
    text = re.sub(r'[\u00a0\u202f\u2009\u2007\u2008\u200a\u205f\u3000\ufeff]', ' ', text)
    return text


def _slug(text: str) -> str:
    """
    Convert text to a safe ASCII slug.
    FIX: normalise unicode spaces (e.g. U+202F narrow no-break space)
    before encoding so latin-1/ASCII contexts never see them.
    """
    s = _normalize_unicode(str(text).strip().lower())
    # Drop anything that's still non-ASCII
    s = s.encode("ascii", errors="ignore").decode("ascii")
    s = re.sub(r'[^\w\s]', ' ', s)
    s = re.sub(r'\s+', '_', s)
    return re.sub(r'_+', '_', s).strip('_')[:80]


def _workflow_slug(chunk) -> str:
    base = chunk.workflow or chunk.subsystem or chunk.system or "unknown_workflow"
    return _slug(base)

def _scoped(wf: str, name: str) -> str:
    return f"{wf}::{_slug(name)}"

def _activity_node(chunk) -> str:
    wf  = _workflow_slug(chunk)
    act = chunk.activity_name or f"activity_{chunk.activity_letter}"
    return _scoped(wf, act)

def _dedup_triples(triples: list[dict]) -> list[dict]:
    seen, out = set(), []
    for t in triples:
        key = (t["source"], t["relation"], t["target"])
        if key not in seen:
            seen.add(key)
            out.append(t)
    return out


def extract_deterministic_triples(chunk) -> list[dict]:
    """Extract PRECEDES / REQUIRES / SHOWS triples from structured fields."""
    if chunk.chunk_type != "activity":
        return []

    triples = []
    wf  = _workflow_slug(chunk)
    act = _activity_node(chunk)

    for pred_text in chunk.predecessors:
        triples.append({
            "source":     _scoped(wf, pred_text),
            "relation":   "PRECEDES",
            "target":     act,
            "properties": {},
            "stage":      "deterministic",
        })

    for succ_text in chunk.successors:
        triples.append({
            "source":     act,
            "relation":   "PRECEDES",
            "target":     _scoped(wf, succ_text),
            "properties": {},
            "stage":      "deterministic",
        })

    for res in chunk.resources:
        role  = res.get("role", "unknown_role")
        qty   = res.get("qty")
        props = {"man_hours": qty} if qty is not None else {}
        triples.append({
            "source":     act,
            "relation":   "REQUIRES",
            "target":     _scoped(wf, role),
            "properties": props,
            "stage":      "deterministic",
        })

    for fig in chunk.figures:
        fig_id_raw = fig.get("figure_id", "")
        caption    = fig.get("caption", "")
        fig_num    = re.search(r'\d+', fig_id_raw)
        fig_node   = f"{wf}::figure_{fig_num.group() if fig_num else _slug(fig_id_raw)}"
        triples.append({
            "source":     act,
            "relation":   "SHOWS",
            "target":     fig_node,
            "properties": {"caption": caption} if caption else {},
            "stage":      "deterministic",
        })

    return triples


# ══════════════════════════════════════════════════════════════════════════════
# TRIPLE EXTRACTION — LLM STAGE
# ══════════════════════════════════════════════════════════════════════════════

TRIPLE_SYSTEM_PROMPT = """\
You are a deterministic knowledge graph extraction engine for MEP/construction documents.

TASK: Extract ONLY explicit triples from the provided text.

ALLOWED RELATIONS:
  PRECEDES  — activity A must happen before activity B
  REQUIRES  — activity A needs resource/condition B
  SHOWS     — activity A is illustrated by figure B

STRICT RULES:
1. Do NOT infer missing relations.
2. Do NOT hallucinate entities not present in the text.
3. Extract ONLY explicitly stated information.
4. Normalize all entity names to lowercase_snake_case.
5. Scope all entity names: workflow_id::entity_name
6. Normalize figures as: workflow_id::figure_<number>
7. Resources, figures, predecessors, successors are handled elsewhere.
   Focus ONLY on semantic relations in WORKFLOW_INTRO and DESCRIPTION text.

OUTPUT — valid JSON only, no markdown, no preamble:
{"triples": [{"source": "","relation": "","target": "","properties": {}}]}
If none found: {"triples": []}
"""


def build_triple_user_prompt(chunk_text: str) -> str:
    return f"""Extract knowledge graph triples from this MEP activity.
Only use WORKFLOW_INTRO and DESCRIPTION as sources.

=== CHUNK START ===
{chunk_text}
=== CHUNK END ===

Return JSON only."""


def run_triple_extraction(chunk, call_llm_flag: bool = True) -> dict:
    """Run both deterministic and (optionally) LLM triple extraction."""
    det_triples     = extract_deterministic_triples(chunk)
    llm_triples     = []
    llm_raw         = None
    llm_parse_error = False

    if call_llm_flag and chunk.chunk_type == "activity":
        chunk_text = activity_chunk_to_llm_text(chunk)
        try:
            llm_raw, llm_json = call_llm(TRIPLE_SYSTEM_PROMPT, build_triple_user_prompt(chunk_text))
            if llm_json:
                for t in llm_json.get("triples", []):
                    t["stage"] = "llm"
                llm_triples = llm_json.get("triples", [])
            else:
                llm_parse_error = True
        except Exception as ex:
            llm_raw         = str(ex)
            llm_parse_error = True

    all_triples   = det_triples + llm_triples
    merged        = _dedup_triples(all_triples)
    final_triples = [{k: v for k, v in t.items() if k != "stage"} for t in merged]

    return {
        "chunk_id":        chunk.chunk_id,
        "chunk_type":      chunk.chunk_type,
        "llm_parse_error": llm_parse_error,
        "llm_raw":         llm_raw,
        "det_triples":     det_triples,
        "llm_triples":     llm_triples,
        "final_triples":   final_triples,
    }


# ══════════════════════════════════════════════════════════════════════════════
# FULL DOCUMENT LOOPS
# ══════════════════════════════════════════════════════════════════════════════




def run_all_entities(
    desc_chunks: list,
    act_chunks:  list,
    delay: float = 0.5,
) -> dict:
    global _global_entity_counter
    _global_entity_counter = 0   # reset so every run starts from e0001

    all_chunks    = list(desc_chunks) + list(act_chunks)
    all_entities  = []
    chunk_results = []
    errors        = []

    progress = st.progress(0, text="Starting entity extraction…")
    status   = st.empty()

    for i, chunk in enumerate(all_chunks):
        pct   = int((i / len(all_chunks)) * 100)
        label = (
            f"[{i+1}/{len(all_chunks)}] [{chunk.chunk_type.upper()}] "
            f"{getattr(chunk, 'workflow', '') or chunk.system}"
        )
        progress.progress(pct, text=label)
        status.caption(label)

        try:
            result = run_entity_extraction(chunk)
            chunk_results.append(result)
            all_entities.extend(result["entities"])
            if result["parse_error"]:
                errors.append(f"{chunk.chunk_id}: LLM parse error")
        except Exception as e:
            errors.append(f"{chunk.chunk_id}: {e}")

        if delay > 0:
            time.sleep(delay)

    progress.progress(100, text="Entity extraction done.")
    status.empty()

    raw_entities  = list(all_entities)           # snapshot before normalization
    all_entities  = _dedup_entities(all_entities) # normalize + dedup

    return {
        "total_chunks":   len(all_chunks),
        "desc_chunks":    len(desc_chunks),
        "act_chunks":     len(act_chunks),
        "total_entities": len(all_entities),
        "errors":         errors,
        "chunk_results":  chunk_results,
        "raw_entities":   raw_entities,
        "all_entities":   all_entities,
    }


def run_all_triples(
    act_chunks:    list,
    call_llm_flag: bool = True,
    delay:         float = 0.5,
) -> dict:
    all_triples   = []
    chunk_results = []
    errors        = []

    progress = st.progress(0, text="Starting triple extraction…")
    status   = st.empty()

    for i, chunk in enumerate(act_chunks):
        pct   = int((i / len(act_chunks)) * 100)
        label = f"[{i+1}/{len(act_chunks)}] {chunk.workflow} · {chunk.activity_name}"
        progress.progress(pct, text=label)
        status.caption(label)

        try:
            result = run_triple_extraction(chunk, call_llm_flag=call_llm_flag)
            chunk_results.append(result)
            all_triples.extend(result["final_triples"])
            if result["llm_parse_error"]:
                errors.append(f"{chunk.chunk_id}: LLM parse error")
        except Exception as e:
            errors.append(f"{chunk.chunk_id}: {e}")

        if call_llm_flag and delay > 0:
            time.sleep(delay)

    progress.progress(100, text="Triple extraction done.")
    status.empty()

    global_triples = _dedup_triples(all_triples)
    global_triples = [{k: v for k, v in t.items() if k != "stage"} for t in global_triples]

    return {
        "total_chunks":   len(act_chunks),
        "total_triples":  len(global_triples),
        "errors":         errors,
        "chunk_results":  chunk_results,
        "global_triples": global_triples,
    }


# ══════════════════════════════════════════════════════════════════════════════
# CHUNKER IMPORT
# ══════════════════════════════════════════════════════════════════════════════

def load_chunker_module(chunker_path: str):
    import types
    unique_name = "_mep_chunker_full_pipeline"
    if unique_name in sys.modules:
        del sys.modules[unique_name]
    spec = importlib.util.spec_from_file_location(unique_name, chunker_path)
    mod  = types.ModuleType(unique_name)
    mod.__spec__    = spec
    mod.__loader__  = spec.loader
    mod.__file__    = chunker_path
    mod.__package__ = ""
    sys.modules[unique_name] = mod
    with open(chunker_path, "r", encoding="utf-8") as fh:
        source = fh.read()
    exec(compile(source, chunker_path, "exec"), mod.__dict__)
    return mod


# ══════════════════════════════════════════════════════════════════════════════
# CSS
# ══════════════════════════════════════════════════════════════════════════════

CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=IBM+Plex+Mono:wght@400;600&family=Syne:wght@400;600;700&display=swap');
*, *::before, *::after { box-sizing: border-box; }
body, .stApp { background: #080b0f !important; color: #d4dae4; font-family: 'Syne', sans-serif; }
section[data-testid="stSidebar"] { background: #0c1017 !important; border-right: 1px solid #1a2030; }

.title    { font-family:'IBM Plex Mono',monospace; font-size:1.05rem; font-weight:600; color:#5eead4; letter-spacing:.12em; text-transform:uppercase; margin-bottom:2px; }
.subtitle { font-size:.78rem; color:#4a5568; margin-bottom:24px; font-family:'IBM Plex Mono',monospace; }

.sec-hdr   { font-family:'IBM Plex Mono',monospace; font-size:.68rem; font-weight:600; letter-spacing:.12em; text-transform:uppercase; padding:5px 0 5px 10px; border-left:3px solid; margin:20px 0 10px; }
.sec-teal  { color:#5eead4; border-color:#14b8a6; }
.sec-blue  { color:#60a5fa; border-color:#3b82f6; }
.sec-green { color:#4ade80; border-color:#16a34a; }
.sec-purple{ color:#a78bfa; border-color:#7c3aed; }
.sec-orange{ color:#f97316; border-color:#ea580c; }

.code-block { background:#060a0e; border:1px solid #1a2535; border-radius:8px; padding:16px; font-family:'IBM Plex Mono',monospace; font-size:.73rem; color:#94a3b8; white-space:pre-wrap; word-break:break-word; line-height:1.7; max-height:400px; overflow-y:auto; }

.callout      { border-radius:6px; padding:10px 16px; margin:10px 0; font-size:.79rem; line-height:1.6; }
.callout-info { background:#0c1627; border:1px solid #1e3a5f55; border-left:3px solid #3b82f6; color:#93c5fd; }
.callout-warn { background:#1c130a; border:1px solid #92400e55; border-left:3px solid #d97706; color:#fbbf24; }
.callout-ok   { background:#0a1f0f; border:1px solid #16a34a55; border-left:3px solid #4ade80; color:#86efac; }

.stat-row { display:flex; gap:8px; flex-wrap:wrap; margin:14px 0; }
.stat-pill { font-family:'IBM Plex Mono',monospace; font-size:.68rem; padding:4px 14px; border-radius:20px; border:1px solid; }

.entity-grid { display:grid; grid-template-columns:repeat(auto-fill,minmax(260px,1fr)); gap:10px; margin-bottom:16px; }
.entity-card { background:#0c1017; border:1px solid #1a2535; border-radius:8px; padding:12px 15px; }
.entity-type-dot   { width:8px; height:8px; border-radius:50%; display:inline-block; margin-right:7px; }
.entity-type-label { font-family:'IBM Plex Mono',monospace; font-size:.60rem; letter-spacing:.08em; text-transform:uppercase; font-weight:600; }
.entity-name  { font-size:.84rem; font-weight:600; color:#e2e8f0; margin:6px 0 4px; line-height:1.35; }
.entity-meta  { font-family:'IBM Plex Mono',monospace; font-size:.60rem; color:#475569; }
.entity-evidence { font-size:.68rem; color:#374151; font-style:italic; margin-top:3px; line-height:1.4; }
.conf-bar { height:3px; border-radius:2px; margin-top:8px; }

.triple-card      { background:#0c1017; border:1px solid #1a2535; border-radius:8px; padding:12px 16px; margin-bottom:8px; }
.triple-stage-det { border-left:3px solid #14b8a6; }
.triple-stage-llm { border-left:3px solid #7c3aed; }
.triple-source { font-family:'IBM Plex Mono',monospace; font-size:.72rem; color:#60a5fa; }
.triple-rel    { font-family:'IBM Plex Mono',monospace; font-size:.68rem; color:#f97316; font-weight:600; margin:4px 0; }
.triple-target { font-family:'IBM Plex Mono',monospace; font-size:.72rem; color:#4ade80; }
.triple-props  { font-family:'IBM Plex Mono',monospace; font-size:.63rem; color:#64748b; margin-top:4px; }
.stage-badge   { display:inline-block; font-size:.58rem; padding:1px 7px; border-radius:3px; font-family:'IBM Plex Mono',monospace; font-weight:600; letter-spacing:.06em; float:right; }
.badge-det     { background:#0d2d2a; color:#5eead4; border:1px solid #14b8a644; }
.badge-llm     { background:#1e1535; color:#a78bfa; border:1px solid #7c3aed44; }

.chunk-row { background:#0c1017; border:1px solid #1a2535; border-radius:6px; padding:8px 14px; margin-bottom:4px; font-family:'IBM Plex Mono',monospace; font-size:.68rem; display:flex; justify-content:space-between; align-items:center; }
.chunk-ok  { border-left:3px solid #4ade80; }
.chunk-err { border-left:3px solid #ef4444; }
.chunk-desc { border-left:3px solid #5eead4; }
.chunk-act  { border-left:3px solid #a78bfa; }

.payload-box { background:#060a0e; border:1px solid #1a2535; border-top:2px solid #14b8a6; border-radius:8px; padding:14px; font-family:'IBM Plex Mono',monospace; font-size:.72rem; color:#94a3b8; white-space:pre-wrap; word-break:break-word; line-height:1.7; }
</style>
"""

ETYPE_COLORS = {
    "DEVICE":"#60a5fa","SYSTEM":"#5eead4","COMPONENT":"#4ade80",
    "ACTIVITY":"#a78bfa","STANDARD":"#fbbf24","TEST":"#fb7185",
    "MEASUREMENT":"#f97316","MATERIAL":"#86efac","ACTOR":"#67e8f9",
    "PIPE":"#06b6d4","EQUIPMENT":"#818cf8","PROCESS":"#34d399",
    "SPECIFICATION":"#fcd34d","RISK":"#ef4444","LOCATION":"#e879f9",
    "PARAMETER":"#fb923c","CONTROL":"#38bdf8",
}

def _e(t): return str(t).replace('&','&amp;').replace('<','&lt;').replace('>','&gt;')


# ══════════════════════════════════════════════════════════════════════════════
# JSON BYTES HELPER
# ══════════════════════════════════════════════════════════════════════════════

def _to_json_bytes(obj: dict) -> bytes:
    """
    Serialize obj to JSON and return UTF-8 encoded bytes.
    Passing bytes (not str) to st.download_button bypasses Streamlit's
    internal string encoding which defaults to the system locale (latin-1
    on some servers) and crashes on U+202F and similar unicode characters.
    """
    return json.dumps(obj, indent=2, ensure_ascii=False).encode("utf-8")


# ══════════════════════════════════════════════════════════════════════════════
# RENDER HELPERS
# ══════════════════════════════════════════════════════════════════════════════

def render_entity_grid(entities: list[dict], cap: int = 300):
    if not entities:
        st.markdown('<div class="callout callout-warn">⚠ No entities extracted.</div>', unsafe_allow_html=True)
        return
    cards = ""
    for e in entities[:cap]:
        etype  = e.get("type", "?")
        color  = ETYPE_COLORS.get(etype, "#94a3b8")
        conf   = e.get("confidence", 0)
        conf_w = f"{conf:.0%}" if isinstance(conf, float) else str(conf)
        conf_c = "#4ade80" if isinstance(conf, float) and conf >= 0.75 else "#fbbf24"
        name   = e.get("entity") or e.get("name") or "?"
        evid   = str(e.get("evidence", ""))[:120]
        cards += f"""
        <div class="entity-card">
          <div style="display:flex;align-items:center;justify-content:space-between;">
            <div style="display:flex;align-items:center;">
              <span class="entity-type-dot" style="background:{color}"></span>
              <span class="entity-type-label" style="color:{color}">{_e(etype)}</span>
            </div>
            <span style="font-family:monospace;font-size:.58rem;color:{conf_c};">{conf_w}</span>
          </div>
          <div class="entity-name">{_e(name)}</div>
          <div class="entity-meta">source: {_e(e.get('source','?'))}</div>
          {'<div class="entity-evidence">' + _e(evid) + '</div>' if evid else ''}
          <div class="conf-bar" style="background:linear-gradient(90deg,{color} {int(conf*100) if isinstance(conf,float) else 80}%,#1a2535 0%)"></div>
        </div>"""
    st.markdown(f'<div class="entity-grid">{cards}</div>', unsafe_allow_html=True)
    if len(entities) > cap:
        st.markdown(
            f'<div class="callout callout-warn">Showing first {cap}. Download JSON for full list.</div>',
            unsafe_allow_html=True,
        )


def render_triple_card(t: dict, stage: str = "deterministic"):
    badge_cls = "badge-det" if stage == "deterministic" else "badge-llm"
    card_cls  = "triple-stage-det" if stage == "deterministic" else "triple-stage-llm"
    badge_lbl = "DET" if stage == "deterministic" else "LLM"
    props_str = f'<div class="triple-props">props: {_e(json.dumps(t["properties"]))}</div>' if t.get("properties") else ""
    return f"""
    <div class="triple-card {card_cls}">
      <span class="stage-badge {badge_cls}">{badge_lbl}</span>
      <div class="triple-source">⬤  {_e(t.get('source','?'))}</div>
      <div class="triple-rel">  ──[ {_e(t.get('relation','?'))} ]──▶</div>
      <div class="triple-target">⬤  {_e(t.get('target','?'))}</div>
      {props_str}
    </div>"""


def render_entity_stats(result: dict):
    by_type: dict = {}
    for e in result["all_entities"]:
        t = e.get("type", "?")
        by_type[t] = by_type.get(t, 0) + 1

    pills = (
        f'<span class="stat-pill" style="background:#1e3a5f;color:#5eead4;border-color:#14b8a644">'
        f'{result["desc_chunks"]} desc chunks</span>'
        f'<span class="stat-pill" style="background:#1e1535;color:#a78bfa;border-color:#7c3aed44">'
        f'{result["act_chunks"]} act chunks</span>'
        f'<span class="stat-pill" style="background:#1a2535;color:#e2e8f0;border-color:#334155">'
        f'{result["total_entities"]} entities</span>'
    )
    if result["errors"]:
        pills += (
            f'<span class="stat-pill" style="background:#2d1515;color:#ef4444;border-color:#dc262644">'
            f'{len(result["errors"])} errors</span>'
        )
    for t, n in sorted(by_type.items(), key=lambda x: -x[1])[:8]:
        color = ETYPE_COLORS.get(t, "#94a3b8")
        pills += f'<span class="stat-pill" style="background:{color}18;color:{color};border-color:{color}44">{n} {t}</span>'
    st.markdown(f'<div class="stat-row">{pills}</div>', unsafe_allow_html=True)


def render_triple_stats(result: dict):
    rel_counts: dict = {}
    for t in result["global_triples"]:
        r = t.get("relation", "?")
        rel_counts[r] = rel_counts.get(r, 0) + 1
    pills = (
        f'<span class="stat-pill" style="background:#1e3a5f;color:#60a5fa;border-color:#2563eb44">'
        f'{result["total_chunks"]} activity chunks</span>'
        f'<span class="stat-pill" style="background:#1a2535;color:#e2e8f0;border-color:#334155">'
        f'{result["total_triples"]} triples</span>'
    )
    if result["errors"]:
        pills += (
            f'<span class="stat-pill" style="background:#2d1515;color:#ef4444;border-color:#dc262644">'
            f'{len(result["errors"])} errors</span>'
        )
    for rel, n in sorted(rel_counts.items()):
        color = {"PRECEDES": "#60a5fa", "REQUIRES": "#f97316", "SHOWS": "#a78bfa"}.get(rel, "#94a3b8")
        pills += f'<span class="stat-pill" style="background:{color}18;color:{color};border-color:{color}44">{n} {rel}</span>'
    st.markdown(f'<div class="stat-row">{pills}</div>', unsafe_allow_html=True)


def render_relation_stats(result: dict):
    """Stat pills for the relation extraction result."""
    rel_counts: dict = {}
    for r in result["global_relations"]:
        rel = r.get("relation", "?")
        rel_counts[rel] = rel_counts.get(rel, 0) + 1

    desc_chunks_n = sum(
        1 for r in result["chunk_results"] if r.get("chunk_type") == "description"
    )
    act_chunks_n = sum(
        1 for r in result["chunk_results"] if r.get("chunk_type") == "activity"
    )

    pills = (
        f'<span class="stat-pill" style="background:#1e3a5f;color:#5eead4;border-color:#14b8a644">'
        f'{desc_chunks_n} desc chunks</span>'
        f'<span class="stat-pill" style="background:#1e1535;color:#a78bfa;border-color:#7c3aed44">'
        f'{act_chunks_n} act chunks</span>'
        f'<span class="stat-pill" style="background:#1a2535;color:#e2e8f0;border-color:#334155">'
        f'{result["total_relations"]} relations</span>'
    )
    if result["errors"]:
        pills += (
            f'<span class="stat-pill" style="background:#2d1515;color:#ef4444;border-color:#dc262644">'
            f'{len(result["errors"])} errors</span>'
        )
    # One pill per unique relation type, sorted by frequency descending
    for rel, n in sorted(rel_counts.items(), key=lambda x: -x[1])[:12]:
        pills += (
            f'<span class="stat-pill" style="background:#0d2d2a;color:#5eead4;border-color:#14b8a644">'
            f'{n} {rel}</span>'
        )
    st.markdown(f'<div class="stat-row">{pills}</div>', unsafe_allow_html=True)


def render_relation_card(r: dict, entity_map: dict[str, str]) -> str:
    """
    Render a single relation as an HTML card matching the triple-card style.
    entity_map: id → entity name, for display.
    """
    src_name  = entity_map.get(r.get("source_id", ""), r.get("source_id", "?"))
    tgt_name  = entity_map.get(r.get("target_id", ""), r.get("target_id", "?"))
    rel       = r.get("relation", "?")
    conf      = r.get("confidence", 0)
    evidence  = str(r.get("evidence", ""))[:160]
    ctype     = r.get("chunk_type", "")
    chunk_id  = r.get("chunk_id", "")

    conf_str  = f"{conf:.0%}" if isinstance(conf, float) else str(conf)
    conf_col  = "#4ade80" if isinstance(conf, float) and conf >= 0.85 else (
                "#fbbf24" if isinstance(conf, float) and conf >= 0.75 else "#f87171")

    badge_col   = "#14b8a6" if ctype == "description" else "#a78bfa"
    badge_label = "DESC" if ctype == "description" else "ACT"

    evid_html = (
        f'<div style="font-size:.67rem;color:#374151;font-style:italic;margin-top:5px;line-height:1.4;">'
        f'{_e(evidence)}</div>'
    ) if evidence else ""

    return f"""
    <div class="triple-card triple-stage-det" style="border-left-color:{badge_col}">
      <span class="stage-badge badge-det" style="background:{badge_col}18;color:{badge_col};border-color:{badge_col}44">{badge_label}</span>
      <span style="font-family:'IBM Plex Mono',monospace;font-size:.58rem;color:{conf_col};float:right;margin-right:52px;">{conf_str}</span>
      <div class="triple-source">⬤  {_e(src_name)}</div>
      <div class="triple-rel">  ──[ {_e(rel)} ]──▶</div>
      <div class="triple-target">⬤  {_e(tgt_name)}</div>
      {evid_html}
      <div style="font-family:'IBM Plex Mono',monospace;font-size:.58rem;color:#334155;margin-top:4px;">{_e(chunk_id[:60])}</div>
    </div>"""


# ══════════════════════════════════════════════════════════════════════════════
# PAYLOAD PREVIEW HELPER
# ══════════════════════════════════════════════════════════════════════════════

def render_payload_preview(desc_chunks: list, act_chunks: list):
    st.markdown(
        '<div class="callout callout-info">'
        'Previewing what the LLM receives. '
        '<strong>Description:</strong> hierarchy + text. '
        '<strong>Activity:</strong> hierarchy + workflow_intro + description. '
        'Predecessors / successors / resources / figures are EXCLUDED from LLM — extracted by rules.'
        '</div>',
        unsafe_allow_html=True,
    )
    col1, col2 = st.columns(2)
    with col1:
        st.markdown('<div class="sec-hdr sec-teal">SAMPLE DESCRIPTION CHUNK → LLM</div>', unsafe_allow_html=True)
        if desc_chunks:
            sample = desc_chunks[0]
            st.markdown(
                f'<div class="payload-box">{_e(description_chunk_to_llm_text(sample))}</div>',
                unsafe_allow_html=True,
            )
        else:
            st.caption("No description chunks.")
    with col2:
        st.markdown('<div class="sec-hdr sec-purple">SAMPLE ACTIVITY CHUNK → LLM</div>', unsafe_allow_html=True)
        if act_chunks:
            sample = act_chunks[0]
            st.markdown(
                f'<div class="payload-box">{_e(activity_chunk_to_llm_text(sample))}</div>',
                unsafe_allow_html=True,
            )
        else:
            st.caption("No activity chunks.")


# ══════════════════════════════════════════════════════════════════════════════
# MAIN
# ══════════════════════════════════════════════════════════════════════════════

def main():
    st.markdown(CSS, unsafe_allow_html=True)
    st.markdown(
        '<div class="title">🏗 MEP Full Pipeline</div>'
        '<div class="subtitle">'
        'pdf → chunk → entity extraction (all chunks) + triple extraction (activity chunks only)'
        '</div>',
        unsafe_allow_html=True,
    )

    # ── Sidebar ──────────────────────────────────────────────────────────
    with st.sidebar:
        st.markdown("### 🔑 OpenRouter API")
        api_key_input = st.text_input(
            "API Key", type="password", placeholder="sk-or-v1-...",
            value=st.session_state.get("openrouter_api_key", ""),
        )
        if api_key_input:
            st.session_state["openrouter_api_key"] = api_key_input
        if not st.session_state.get("openrouter_api_key"):
            st.warning("⚠ Enter API key before running.")
        else:
            st.success("✓ API key set")

        model_label = st.selectbox("Model", list(OPENROUTER_MODELS.keys()), index=0)
        st.session_state["selected_model"] = OPENROUTER_MODELS[model_label]

        st.markdown("---")
        st.markdown("### ⚙ Pipeline Settings")
        run_entity_llm = st.checkbox("Run entity extraction", value=True)
        run_triple_llm = st.checkbox("Run triple extraction (LLM stage)", value=True,
                                     help="Deterministic stage always runs; this enables the LLM stage on top")
        run_relation_extraction = st.checkbox("Run relation extraction", value=True,
                                     help="Requires entity extraction to run first. Operates on all chunks.")
        llm_delay = st.slider("Delay between LLM calls (s)", 0.0, 3.0, 0.5, 0.1)

        st.markdown("---")
        st.markdown("### 🔍 Entity Filters")
        type_filter = st.multiselect(
            "Entity types", list(ETYPE_COLORS.keys()), default=list(ETYPE_COLORS.keys())
        )
        min_conf = st.slider("Min confidence", 0.0, 1.0, 0.60, 0.05)

        st.markdown("---")
        show_payload_preview = st.checkbox("Show LLM payload preview", value=True)
        show_raw             = st.checkbox("Show raw LLM responses", value=False)
        show_json            = st.checkbox("Show JSON previews", value=True)

    # ── PDF Upload + Chunking ─────────────────────────────────────────────
    st.markdown('<div class="sec-hdr sec-blue">1. UPLOAD & CHUNK PDF</div>', unsafe_allow_html=True)
    uploaded    = st.file_uploader("Upload MEP PDF", type=["pdf"])
    page_cutoff = st.number_input("Skip first N pages", 0, 20, 5)

    chunker_candidates = [
        os.path.join(os.path.dirname(os.path.abspath(__file__)), "chunker.py"),
        "/mnt/user-data/uploads/chunker.py",
    ]
    chunker_src = next((p for p in chunker_candidates if os.path.exists(p)), None)

    if uploaded:
        if st.button("📄 Parse PDF", type="primary"):
            if not chunker_src:
                st.error("chunker.py not found. Place it in the same folder as this script.")
                return
            with st.spinner("Chunking PDF…"):
                try:
                    mod = load_chunker_module(chunker_src)
                    pdf_bytes = uploaded.read()
                    desc, acts = mod.chunk_pdf(pdf_bytes, page_cutoff=int(page_cutoff))
                    st.session_state["fp_desc_chunks"] = desc
                    st.session_state["fp_act_chunks"]  = acts
                    st.success(
                        f"✓ {len(desc)} description chunks · {len(acts)} activity chunks"
                    )
                except Exception as ex:
                    st.error(f"Chunker error: {ex}")
                    st.exception(ex)
                    return

    desc_chunks: list = st.session_state.get("fp_desc_chunks", [])
    act_chunks:  list = st.session_state.get("fp_act_chunks",  [])

    if not desc_chunks and not act_chunks:
        st.markdown(
            '<div class="callout callout-info">Upload and parse a PDF to begin.</div>',
            unsafe_allow_html=True,
        )
        return

    pills = (
        f'<span class="stat-pill" style="background:#1e3a5f;color:#5eead4;border-color:#14b8a644">'
        f'{len(desc_chunks)} description chunks</span>'
        f'<span class="stat-pill" style="background:#1e1535;color:#a78bfa;border-color:#7c3aed44">'
        f'{len(act_chunks)} activity chunks</span>'
    )
    st.markdown(f'<div class="stat-row">{pills}</div>', unsafe_allow_html=True)

    # ── Payload preview ───────────────────────────────────────────────────
    if show_payload_preview:
        st.markdown('<div class="sec-hdr sec-teal">LLM PAYLOAD PREVIEW</div>', unsafe_allow_html=True)
        render_payload_preview(desc_chunks, act_chunks)

    # ── Entity Extraction ─────────────────────────────────────────────────
    st.markdown('<div class="sec-hdr sec-green">2. ENTITY EXTRACTION (ALL CHUNKS)</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="callout callout-info">'
        'Runs on <strong>all</strong> chunks. '
        'Description sends hierarchy + text. '
        'Activity sends hierarchy + workflow_intro + description '
        '(predecessors / successors / resources / figures excluded).'
        '</div>',
        unsafe_allow_html=True,
    )

    if st.button("🔬 Run Entity Extraction", type="primary", disabled=not run_entity_llm):
        if not st.session_state.get("openrouter_api_key", "").strip():
            st.error("Enter your OpenRouter API key first.")
        else:
            ent_result = run_all_entities(desc_chunks, act_chunks, delay=llm_delay)
            st.session_state["fp_ent_result"] = ent_result
            st.success(
                f"✅ {ent_result['total_chunks']} chunks · {ent_result['total_entities']} entities extracted."
            )

    ent_result = st.session_state.get("fp_ent_result")
    if ent_result:
        render_entity_stats(ent_result)

        if ent_result["errors"]:
            with st.expander(f"⚠ {len(ent_result['errors'])} entity errors", expanded=False):
                for err in ent_result["errors"]:
                    st.markdown(f'<div class="callout callout-warn">{_e(err)}</div>', unsafe_allow_html=True)

        with st.expander(f"📋 Per-chunk entity results ({len(ent_result['chunk_results'])})", expanded=False):
            for r in ent_result["chunk_results"]:
                cls  = "chunk-err" if r["parse_error"] else ("chunk-desc" if r["chunk_type"] == "description" else "chunk-act")
                icon = "✗" if r["parse_error"] else "✓"
                badge = "📝" if r["chunk_type"] == "description" else "⚙"
                st.markdown(
                    f'<div class="chunk-row {cls}">'
                    f'<span>{icon} {badge} {_e(r["chunk_id"][:70])}</span>'
                    f'<span style="color:#64748b">{len(r["entities"])} entities</span>'
                    f'</div>',
                    unsafe_allow_html=True,
                )
                if show_raw and r.get("raw"):
                    with st.expander(f"Raw: {r['chunk_id'][:50]}", expanded=False):
                        st.markdown(f'<div class="code-block">{_e(r["raw"])}</div>', unsafe_allow_html=True)

        raw_entities  = ent_result.get("raw_entities", [])
        all_entities  = ent_result["all_entities"]

        # ── Normalization summary banner ──────────────────────────────────
        dropped   = len(raw_entities) - len(all_entities)
        pct_kept  = int(len(all_entities) / max(len(raw_entities), 1) * 100)
        norm_pills = (
            f'<span class="stat-pill" style="background:#1a2535;color:#e2e8f0;border-color:#334155">'
            f'{len(raw_entities)} raw</span>'
            f'<span class="stat-pill" style="background:#0a1f0f;color:#4ade80;border-color:#16a34a44">'
            f'{len(all_entities)} normalized ({pct_kept}% kept)</span>'
            f'<span class="stat-pill" style="background:#2d1515;color:#ef4444;border-color:#dc262644">'
            f'{dropped} dropped / merged</span>'
        )
        st.markdown(f'<div class="stat-row">{norm_pills}</div>', unsafe_allow_html=True)

        # ── Raw vs Normalized tabs ────────────────────────────────────────
        tab_raw, tab_norm, tab_diff = st.tabs([
            f"🔴 Raw ({len(raw_entities)})",
            f"✅ Normalized ({len(all_entities)})",
            f"🔍 Diff / Dropped ({dropped})",
        ])

        def _apply_filters(ents):
            return [
                e for e in ents
                if e.get("type") in type_filter
                and (isinstance(e.get("confidence"), float) and e["confidence"] >= min_conf
                     or not isinstance(e.get("confidence"), float))
            ]

        with tab_raw:
            st.markdown(
                '<div class="callout callout-warn">⚠ These are raw LLM outputs — duplicates, '
                'stoplist entries, low-confidence, and tautological entities are still present.</div>',
                unsafe_allow_html=True,
            )
            filtered_raw = _apply_filters(raw_entities)
            st.caption(f"Showing {len(filtered_raw)} of {len(raw_entities)} (after sidebar filters)")
            render_entity_grid(filtered_raw)

        with tab_norm:
            st.markdown(
                '<div class="callout callout-ok">✓ Normalized: confidence floor ≥ 0.85 · stoplist removed · '
                'tautologies removed · plurals singularized · duplicates merged (highest confidence wins).</div>',
                unsafe_allow_html=True,
            )
            filtered_norm = _apply_filters(all_entities)
            st.caption(f"Showing {len(filtered_norm)} of {len(all_entities)} (after sidebar filters)")
            render_entity_grid(filtered_norm)

        with tab_diff:
            st.markdown(
                '<div class="callout callout-info">Entities present in raw but absent from normalized output '
                '— removed by stoplist, tautology check, confidence floor, or merged into a higher-confidence duplicate.</div>',
                unsafe_allow_html=True,
            )
            norm_names = {e.get("entity", "").lower().strip() for e in all_entities}
            dropped_ents = [e for e in raw_entities if e.get("entity", "").lower().strip() not in norm_names]
            if dropped_ents:
                st.caption(f"{len(dropped_ents)} entities dropped or merged during normalization")
                render_entity_grid(dropped_ents, cap=300)
            else:
                st.markdown('<div class="callout callout-ok">No entities were dropped.</div>', unsafe_allow_html=True)

        # ── Downloads ────────────────────────────────────────────────────
        st.markdown('<div class="sec-hdr sec-blue">DOWNLOAD ENTITIES</div>', unsafe_allow_html=True)
        dl_col1, dl_col2 = st.columns(2)
        with dl_col1:
            st.download_button(
                label="⬇ Download RAW entities JSON",
                data=_to_json_bytes({
                    "meta": {
                        "total_chunks":   ent_result["total_chunks"],
                        "desc_chunks":    ent_result["desc_chunks"],
                        "act_chunks":     ent_result["act_chunks"],
                        "total_entities": len(raw_entities),
                        "stage":          "raw",
                        "errors":         ent_result["errors"],
                    },
                    "entities": raw_entities,
                }),
                file_name="mep_entities_raw.json",
                mime="application/json",
                use_container_width=True,
            )
        with dl_col2:
            st.download_button(
                label="⬇ Download NORMALIZED entities JSON",
                data=_to_json_bytes({
                    "meta": {
                        "total_chunks":   ent_result["total_chunks"],
                        "desc_chunks":    ent_result["desc_chunks"],
                        "act_chunks":     ent_result["act_chunks"],
                        "total_entities": len(all_entities),
                        "stage":          "normalized",
                        "dropped":        dropped,
                        "errors":         ent_result["errors"],
                    },
                    "entities": all_entities,
                }),
                file_name="mep_entities_normalized.json",
                mime="application/json",
                use_container_width=True,
            )

        if show_json:
            with st.expander("Raw JSON preview (first 30)", expanded=False):
                st.json({"entities": raw_entities[:30]})
            with st.expander("Normalized JSON preview (first 30)", expanded=False):
                st.json({"entities": all_entities[:30]})

    # ── Triple Extraction ─────────────────────────────────────────────────
    st.markdown('<div class="sec-hdr sec-orange">3. TRIPLE EXTRACTION (ACTIVITY CHUNKS ONLY)</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="callout callout-info">'
        'Stage 1 (deterministic) reads predecessors / successors / resources / figures. '
        'Stage 2 (LLM) reads hierarchy + workflow_intro + description — same filtered payload as entity step.'
        '</div>',
        unsafe_allow_html=True,
    )

    if st.button("🔗 Run Triple Extraction", type="primary"):
        if run_triple_llm and not st.session_state.get("openrouter_api_key", "").strip():
            st.error("Enter your OpenRouter API key or disable LLM stage.")
        else:
            trp_result = run_all_triples(act_chunks, call_llm_flag=run_triple_llm, delay=llm_delay)
            st.session_state["fp_trp_result"] = trp_result
            st.success(
                f"✅ {trp_result['total_chunks']} activity chunks · {trp_result['total_triples']} triples."
            )

    trp_result = st.session_state.get("fp_trp_result")
    if trp_result:
        render_triple_stats(trp_result)

        if trp_result["errors"]:
            with st.expander(f"⚠ {len(trp_result['errors'])} triple errors", expanded=False):
                for err in trp_result["errors"]:
                    st.markdown(f'<div class="callout callout-warn">{_e(err)}</div>', unsafe_allow_html=True)

        with st.expander(f"📋 Per-chunk triple results ({len(trp_result['chunk_results'])})", expanded=False):
            for r in trp_result["chunk_results"]:
                cls  = "chunk-err" if r["llm_parse_error"] else "chunk-ok"
                icon = "✗" if r["llm_parse_error"] else "✓"
                st.markdown(
                    f'<div class="chunk-row {cls}">'
                    f'<span>{icon} {_e(r["chunk_id"][:70])}</span>'
                    f'<span style="color:#64748b">'
                    f'{len(r["det_triples"])} det · {len(r["llm_triples"])} llm → {len(r["final_triples"])} final'
                    f'</span></div>',
                    unsafe_allow_html=True,
                )

        global_triples = trp_result["global_triples"]
        relations = sorted({t.get("relation", "?") for t in global_triples})
        selected_rels = st.multiselect("Filter by relation", relations, default=relations)
        filtered_triples = [t for t in global_triples if t.get("relation") in selected_rels]

        st.markdown(
            f'<div class="sec-hdr sec-green">GLOBAL TRIPLES — {len(filtered_triples)} of {len(global_triples)}</div>',
            unsafe_allow_html=True,
        )
        for t in filtered_triples[:200]:
            st.markdown(render_triple_card(t, "deterministic"), unsafe_allow_html=True)
        if len(filtered_triples) > 200:
            st.markdown(
                '<div class="callout callout-warn">Showing first 200. Download JSON for full list.</div>',
                unsafe_allow_html=True,
            )

        st.markdown('<div class="sec-hdr sec-blue">DOWNLOAD TRIPLES</div>', unsafe_allow_html=True)
        # FIX: encode to UTF-8 bytes so Streamlit never re-encodes with system locale (latin-1)
        st.download_button(
            label="⬇ Download triple JSON",
            data=_to_json_bytes({
                "meta": {
                    "total_chunks":  trp_result["total_chunks"],
                    "total_triples": trp_result["total_triples"],
                    "llm_enabled":   run_triple_llm,
                    "errors":        trp_result["errors"],
                },
                "triples": global_triples,
            }),
            file_name="mep_triples.json",
            mime="application/json",
        )

        if show_json:
            with st.expander("Triple JSON preview (first 50)", expanded=False):
                st.json({"triples": global_triples[:50]})

    # ── Relation Extraction ───────────────────────────────────────────────
    st.markdown(
        '<div class="sec-hdr sec-teal">4. RELATION EXTRACTION (ALL CHUNKS)</div>',
        unsafe_allow_html=True,
    )
    st.markdown(
        '<div class="callout callout-info">'
        'Extracts explicit semantic relations between already-identified entities. '
        'Operates on <strong>both</strong> description and activity chunks. '
        'Relation types are <strong>not restricted</strong> — whatever verb is stated in the '
        'text becomes the relation. Requires entity extraction to run first.'
        '</div>',
        unsafe_allow_html=True,
    )

    ent_result_for_rel = st.session_state.get("fp_ent_result")

    if not ent_result_for_rel:
        st.markdown(
            '<div class="callout callout-warn">⚠ Run entity extraction first (step 2).</div>',
            unsafe_allow_html=True,
        )
    elif st.button("🔍 Run Relation Extraction", type="primary", disabled=not run_relation_extraction):
        if not st.session_state.get("openrouter_api_key", "").strip():
            st.error("Enter your OpenRouter API key first.")
        else:
            rel_result = run_all_relations_streamlit(
                desc_chunks, act_chunks, ent_result_for_rel, call_llm, delay=llm_delay
            )
            st.session_state["fp_rel_result"] = rel_result
            st.success(
                f"✅ {rel_result['total_chunks']} chunks · "
                f"{rel_result['total_relations']} relations extracted."
            )

    rel_result = st.session_state.get("fp_rel_result")
    if rel_result:
        render_relation_stats(rel_result)

        if rel_result["errors"]:
            with st.expander(f"⚠ {len(rel_result['errors'])} relation errors", expanded=False):
                for err in rel_result["errors"]:
                    st.markdown(
                        f'<div class="callout callout-warn">{_e(err)}</div>',
                        unsafe_allow_html=True,
                    )

        # Per-chunk breakdown
        with st.expander(
            f"📋 Per-chunk relation results ({len(rel_result['chunk_results'])})",
            expanded=False,
        ):
            for r in rel_result["chunk_results"]:
                parse_err = r.get("parse_error", False)
                cls   = "chunk-err" if parse_err else (
                    "chunk-desc" if r.get("chunk_type") == "description" else "chunk-act"
                )
                icon  = "✗" if parse_err else "✓"
                badge = "📝" if r.get("chunk_type") == "description" else "⚙"
                n_rel = len(r.get("relations", []))
                st.markdown(
                    f'<div class="chunk-row {cls}">'
                    f'<span>{icon} {badge} {_e(r["chunk_id"][:70])}</span>'
                    f'<span style="color:#64748b">{n_rel} relations</span>'
                    f'</div>',
                    unsafe_allow_html=True,
                )
                if show_raw and r.get("llm_raw"):
                    with st.expander(f"Raw: {r['chunk_id'][:50]}", expanded=False):
                        st.markdown(
                            f'<div class="code-block">{_e(r["llm_raw"])}</div>',
                            unsafe_allow_html=True,
                        )

        global_relations = rel_result["global_relations"]

        # Build entity_map for name resolution in cards
        # Use the normalized entity list from the entity stage
        _ent_map: dict[str, str] = {}
        if ent_result_for_rel:
            for e in ent_result_for_rel.get("all_entities", []):
                _ent_map[e["id"]] = e.get("entity", e["id"])

        # Filter controls
        all_rel_types = sorted({r.get("relation", "?") for r in global_relations})
        all_chunk_types = sorted({r.get("chunk_type", "?") for r in global_relations})

        fcol1, fcol2 = st.columns([3, 1])
        with fcol1:
            selected_rel_types = st.multiselect(
                "Filter by relation type",
                all_rel_types,
                default=all_rel_types,
                key="rel_type_filter",
            )
        with fcol2:
            selected_chunk_types = st.multiselect(
                "Chunk type",
                all_chunk_types,
                default=all_chunk_types,
                key="rel_chunk_type_filter",
            )

        filtered_relations = [
            r for r in global_relations
            if r.get("relation") in selected_rel_types
            and r.get("chunk_type") in selected_chunk_types
        ]

        st.markdown(
            f'<div class="sec-hdr sec-green">'
            f'GLOBAL RELATIONS — {len(filtered_relations)} of {len(global_relations)}'
            f'</div>',
            unsafe_allow_html=True,
        )

        for r in filtered_relations[:300]:
            st.markdown(render_relation_card(r, _ent_map), unsafe_allow_html=True)

        if len(filtered_relations) > 300:
            st.markdown(
                '<div class="callout callout-warn">Showing first 300. Download JSON for full list.</div>',
                unsafe_allow_html=True,
            )

        # Download
        st.markdown(
            '<div class="sec-hdr sec-blue">DOWNLOAD RELATIONS</div>',
            unsafe_allow_html=True,
        )
        st.download_button(
            label="⬇ Download relation JSON",
            data=_to_json_bytes({
                "meta": {
                    "total_chunks":    rel_result["total_chunks"],
                    "total_relations": rel_result["total_relations"],
                    "errors":          rel_result["errors"],
                },
                "relations": global_relations,
            }),
            file_name="mep_relations.json",
            mime="application/json",
        )

        if show_json:
            with st.expander("Relation JSON preview (first 50)", expanded=False):
                st.json({"relations": global_relations[:50]})
    
    # Per-chunk relation viewer
    if rel_result and ent_result_for_rel:
        entities_by_chunk = build_entities_by_chunk(ent_result_for_rel, use_normalized=True)
        render_chunk_relation_viewer(rel_result, ent_result_for_rel, entities_by_chunk)
if __name__ == "__main__":
    main()