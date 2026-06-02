"""
chunk_serializers.py — MEP Chunk Text Serializers
==================================================
Two serializers, one per chunk type.

Description chunks  → hierarchy + text  (no change needed, that's all they have)
Activity chunks     → hierarchy + workflow_intro + description ONLY
                      (predecessors / successors / resources / figures are
                       rule-extracted — never sent to the LLM)
"""

from __future__ import annotations
import re


# ══════════════════════════════════════════════════════════════════════════════
# DESCRIPTION CHUNK SERIALIZER
# What gets sent: hierarchy (chapter/division/system/subsystem) + text
# ══════════════════════════════════════════════════════════════════════════════

def description_chunk_to_llm_text(chunk) -> str:
    """
    Serialise a DescriptionChunk for LLM input.

    Sent fields:
        CHAPTER / DIVISION / SYSTEM / SUBSYSTEM  — full hierarchy context
        TEXT                                      — the prose description

    NOT sent:
        page  — not useful for semantic extraction
    """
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


# ══════════════════════════════════════════════════════════════════════════════
# ACTIVITY CHUNK SERIALIZER
# What gets sent: hierarchy + workflow_intro + description
# What is EXCLUDED (rule-extracted, never needs LLM):
#   predecessors / predecessor_notes
#   successors   / successor_notes
#   resources    (man-hours per role)
#   figures      (figure IDs + captions)
# ══════════════════════════════════════════════════════════════════════════════

def activity_chunk_to_llm_text(chunk) -> str:
    # Build a workflow display value — never send a blank
    workflow_display = chunk.workflow
    if not workflow_display:
        # Fall back to the activity name, stripped of its verb prefix,
        # so "Installation of Car and load weighing System" gives
        # enough domain context for the LLM to disambiguate "car body"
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
        lines += [
            "WORKFLOW_INTRO:",
            chunk.workflow_intro.strip(),
            "",
        ]

    if chunk.description and chunk.description.strip():
        lines += [
            "DESCRIPTION:",
            chunk.description.strip(),
        ]

    return "\n".join(lines)

# ══════════════════════════════════════════════════════════════════════════════
# UNIFIED DISPATCHER
# ══════════════════════════════════════════════════════════════════════════════

def chunk_to_llm_text(chunk) -> str:
    """
    Route to the correct serializer based on chunk_type.
    Raises ValueError for unknown chunk types.
    """
    if chunk.chunk_type == "description":
        return description_chunk_to_llm_text(chunk)
    elif chunk.chunk_type == "activity":
        return activity_chunk_to_llm_text(chunk)
    else:
        raise ValueError(f"Unknown chunk_type: {chunk.chunk_type!r}")