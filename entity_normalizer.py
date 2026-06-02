"""
entity_normalizer.py — MEP Entity Normalization Utilities
==========================================================
Drop-in replacement for _dedup_entities() in mep_triple_pipeline.py.

Handles:
1. Punctuation/spacing normalization   (Shut-off Valve == Shut Off Valve)
2. Singular/plural canonicalization    (Valves → Valve)
3. Generic/tautological entity removal (entity name ≈ type name, or stoplist)
4. Confidence floor filtering          (drop < 0.75)
5. Highest-confidence wins on merge

Usage — replace _dedup_entities() in mep_triple_pipeline.py with this import:

    from entity_normalizer import dedup_and_normalize_entities as _dedup_entities

Changelog vs original:
  - CONFIDENCE_FLOOR lowered: 0.85 → 0.75
    Rationale: the LLM assigns 0.75–0.84 to real MEP entities when it has
    minor type-ambiguity. That ambiguity is a type-labelling issue, not a
    signal that the entity is spurious. Dropping them at 0.85 was deleting
    Flanges, Solvent Weld Sockets, Steel Frame, Fire Stopping, First Alignment,
    Electrical Equipment, Drainage Fittings, Ductwork, Plenums, etc.

  - STOPLIST tightened to pure category/placeholder nouns only.
    Removed: pipe/pipes, valve/valves, cable/cables, wire/wires, duct/ducts,
             fitting/fittings, tool/tools, material/structure/structures,
             space/location, instrument, accessories/accessory, door/doors,
             motor/motors, step/steps, water.
    These are valid MEP domain entities that appear as legitimate relation
    subjects/objects (e.g. "Motor → drives → Pump", "Cable → connects →
    Panel"). Treating them as stoplist was collapsing entire relation chains.

  - OBJECT_SECONDARY_STOPLIST added:
    Entities typed OBJECT that are clearly document/admin noise are still
    dropped, but only when their type is OBJECT. This avoids nuking the same
    word when extracted as EQUIPMENT or COMPONENT.

  - PER-TYPE confidence floors added:
    OBJECT entities need a higher bar (0.82) because the LLM uses OBJECT as
    a fallback — low-confidence OBJECTs are almost always noise.
    All other types use the standard floor (0.75).
"""

from __future__ import annotations
import re


# ── 1. STOPLIST ───────────────────────────────────────────────────────────────
# Only pure placeholder/category nouns that can NEVER be a meaningful KG node.
# Do NOT add domain terms here even if they seem generic — they are legitimate
# relation anchors in an MEP graph (e.g. Motor, Valve, Cable, Duct).

_STOPLIST: set[str] = {
    # Pure category nouns — these name a class, not an entity
    "equipment",
    "component",
    "system",
    "unit",
    "process",
    "materials",          # bare plural — "Chemical Blended Epoxy" is fine
    "item",
    "object",
    "parts",
    "installation process",
    # Lifecycle/generic verbs-as-nouns that slip through extraction
    "activity",
    "works",
    "work",
    "operation",
    "operations",
}

# ── 2. OBJECT-TYPE SECONDARY STOPLIST ────────────────────────────────────────
# Applied ONLY when the entity type is OBJECT.
# These are admin/document terms that are noise when untyped, but may be
# valid when the LLM assigns a more specific type (e.g. INSTRUMENT, CONTROL).

_OBJECT_SECONDARY_STOPLIST: set[str] = {
    "supply",
    "network",
    "devices",
    "hardware",
    "joint",
    "bolting",
    "holes",
    "finishes",
    "waste",
    "configurations",
    "door",           # bare "Door" as OBJECT is noise; as COMPONENT it's valid
    "cabling",        # redundant with CABLE entities
    "conduit works",  # redundant with PIPE/conduit entities
    "installed system",
    "ftr",            # too abbreviated without context
    "video calls",
    "voice calls",
    "plants",
    "oversized plants",
    "waterways",
}

# ── 3. SINGULAR FORM LOOKUP ───────────────────────────────────────────────────
# Conservative: only strip suffix when the result is a known singular.

_KNOWN_SINGULARS: set[str] = {
    "valve", "pipe", "pump", "cable", "duct", "damper", "fan",
    "generator", "luminaire", "bushing", "wire", "door", "motor",
    "terminal unit", "electrical cable", "sprinkler", "sensor",
    "switch", "panel", "structure", "detector", "controller",
    "fitting", "bracket", "anchor bolt", "heater", "tank",
    "filter", "coil", "compressor", "drive", "chiller", "boiler",
    "actuator", "relay", "breaker", "transformer", "inverter",
    "step", "flange", "bolt", "sleeve", "conduit", "nozzle",
    "isolator", "connector", "coupling", "rod", "rail", "rope",
    "hose", "elbow", "reducer", "accessory", "fitting",
}


def _to_singular(name: str) -> str:
    """
    Return singular canonical form if the plural is obvious and safe.
    Only strips -s / -es when the resulting stem is a known singular.
    """
    lower = name.lower()
    if lower.endswith("es") and lower[:-2] in _KNOWN_SINGULARS:
        return name[:-2]
    if lower.endswith("s") and lower[:-1] in _KNOWN_SINGULARS:
        return name[:-1]
    return name


# ── 4. NORMALIZATION KEY ──────────────────────────────────────────────────────

def _norm_key(name: str) -> str:
    """
    Canonical comparison key:
      - lowercase
      - strip hyphens, slashes, extra spaces
      - collapse to singular if known plural
    Used ONLY for dedup comparison — the original name is preserved.
    """
    s = name.lower().strip()
    s = re.sub(r"[-/\s]+", " ", s)
    s = _to_singular(s)
    return s.strip()


# ── 5. TAUTOLOGY CHECK ───────────────────────────────────────────────────────

def _is_tautological(name: str, entity_type: str) -> bool:
    """
    Return True if the entity name is essentially the same as its type label.
    e.g. entity="Valve", type="VALVE" → tautology → drop.
    """
    norm_name = re.sub(r"[-/\s_]+", "", name.lower())
    norm_type = re.sub(r"[-/\s_]+", "", entity_type.lower())
    return norm_name == norm_type


# ── 6. PER-TYPE CONFIDENCE FLOORS ────────────────────────────────────────────

# OBJECT is the LLM's fallback type — its confidence is less reliable.
# All other specific types are trusted at 0.75.
_TYPE_CONFIDENCE_FLOOR: dict[str, float] = {
    "OBJECT": 0.82,
}
_DEFAULT_CONFIDENCE_FLOOR: float = 0.75

# Top-level floor — anything below this is dropped regardless of type.
CONFIDENCE_FLOOR: float = 0.75


def _effective_floor(entity_type: str) -> float:
    return _TYPE_CONFIDENCE_FLOOR.get(entity_type.upper(), _DEFAULT_CONFIDENCE_FLOOR)


# ── 7. MAIN DEDUP + NORMALIZE ─────────────────────────────────────────────────

def dedup_and_normalize_entities(
    entities: list[dict],
    confidence_floor: float = CONFIDENCE_FLOOR,
) -> list[dict]:
    """
    Normalizes and deduplicates entities. Drop-in for _dedup_entities().

    Steps (in order):
      1. Drop entities below per-type confidence floor
      2. Drop stoplist entities
      3. Drop OBJECT-type secondary stoplist entities
      4. Drop tautological entities (name ≈ type)
      5. Normalize name to singular canonical form
      6. Merge by normalized key — highest confidence wins
      7. Re-number IDs sequentially

    Args:
        entities:         flat list of entity dicts from the pipeline
        confidence_floor: global minimum floor (default 0.75); per-type
                          floors in _TYPE_CONFIDENCE_FLOOR may be higher

    Returns:
        Deduplicated, normalized list with sequential IDs.
    """
    seen: dict[str, dict] = {}

    for e in entities:
        name = (e.get("entity") or "").strip()
        if not name:
            continue

        etype = str(e.get("type", "")).upper().strip()
        conf  = e.get("confidence", 0)

        # 1. Per-type confidence floor (OBJECT floor is higher than default)
        effective_conf_floor = max(confidence_floor, _effective_floor(etype))
        if isinstance(conf, (int, float)) and conf < effective_conf_floor:
            continue

        # 2. Primary stoplist
        if name.lower() in _STOPLIST:
            continue

        # 3. OBJECT-type secondary stoplist
        if etype == "OBJECT" and name.lower() in _OBJECT_SECONDARY_STOPLIST:
            continue

        # 4. Tautology
        if _is_tautological(name, etype):
            continue

        # 5. Singular canonical form
        canonical_name = _to_singular(name)

        # 6. Dedup by normalized key
        key = _norm_key(name)
        if key not in seen:
            seen[key] = dict(e, entity=canonical_name)
        else:
            existing_conf = seen[key].get("confidence", 0)
            if conf > existing_conf or (
                conf == existing_conf
                and len(canonical_name) > len(seen[key].get("entity", ""))
            ):
                seen[key] = dict(e, entity=canonical_name)

    # 7. Re-number IDs sequentially with no gaps
    return [
        dict(e, id=f"e{i+1:04d}")
        for i, e in enumerate(seen.values())
    ]