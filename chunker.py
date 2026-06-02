"""
mep_chunker.py — MEP PDF Chunker (Fixed v4)
=============================================
Run: streamlit run mep_chunker_v4.py

Changes in v4 (on top of v3):
  FIX-11  _ACT_HDR_RE name-field character limit raised from 80 → 120.
           Root cause: activity "c) Set drive unit, switching gear unit,
           fuel oil transfer pump and tank, control panel in base frame:"
           has a 97-char name — exceeds the old 80-char cap, so the regex
           never matched and the entire activity was silently dropped into
           pending_lines, which then got flushed as a description block.
           Verified: with the 120-char limit exactly 1 new activity is
           caught (the generator activity c) and zero false positives are
           introduced across the full 136-page PDF.
"""

from __future__ import annotations

import re
import io
from dataclasses import dataclass, field
from collections import defaultdict
from typing import Optional

import streamlit as st

st.set_page_config(page_title="MEP Chunker", page_icon="📄", layout="wide")

# ══════════════════════════════════════════════════════════════════════════════
# DATA MODELS
# ══════════════════════════════════════════════════════════════════════════════

@dataclass
class DescriptionChunk:
    chunk_id:    str
    chunk_type:  str = "description"
    chapter:     str = ""
    division:    str = ""
    system:      str = ""
    subsystem:   str = ""
    text:        str = ""
    page:        int = 0

    def display_label(self):
        return self.subsystem or self.system or self.division or self.chapter

    def metadata_summary(self):
        parts = []
        if self.chapter:   parts.append(self.chapter)
        if self.division:  parts.append(self.division)
        if self.system:    parts.append(re.sub(r'^\d[\d.]*\s*', '', self.system).strip())
        if self.subsystem: parts.append(re.sub(r'^\d[\d.]*\s*', '', self.subsystem).strip())
        return " > ".join(parts)


@dataclass
class ActivityChunk:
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

    def display_label(self):
        letter = f"[{self.activity_letter.upper()}] " if self.activity_letter else ""
        return f"{letter}{self.activity_name or self.workflow}"

    def metadata_summary(self):
        parts = []
        if self.chapter:   parts.append(self.chapter)
        if self.division:  parts.append(self.division)
        if self.system:    parts.append(re.sub(r'^\d[\d.]*\s*', '', self.system).strip())
        if self.subsystem: parts.append(re.sub(r'^\d[\d.]*\s*', '', self.subsystem).strip())
        if self.workflow:  parts.append(self.workflow)
        return " > ".join(parts)


# ══════════════════════════════════════════════════════════════════════════════
# REGEX PATTERNS
# ══════════════════════════════════════════════════════════════════════════════

_CHAPTER_RE = re.compile(
    r'^Chapter\s+(\d+)\s*[:\-–]\s*Division\s+(\d+)\s*[:\-–]?\s*(.*)',
    re.IGNORECASE
)
_DIVISION_RE = re.compile(r'^Division\s+(\d+)\s*[-–]\s*(.+)', re.IGNORECASE)
_SECTION_RE = re.compile(r'^(\d{1,2}\.\d{1,2})\s+(\S.*)')
_SUBSECTION_RE = re.compile(r'^(\d{1,2}\.\d{1,2}\.\d{1,2})\s+(\S.*)')
_SECTION_COLON_RE = re.compile(r'^(\d{1,2}\.\d{1,2})\.?\s+(\S[^:]{2,60}):?\s*$')

# FIX-11: raised name-field cap from {2,80} → {2,120}
# Reason: "Set drive unit, switching gear unit, fuel oil transfer pump and tank,
#          control panel in base frame" is 97 chars — was silently dropped.
# Verified safe: exactly 1 new match across the full 136-page PDF, no false positives.
_ACT_HDR_RE = re.compile(r'^\s*([a-zA-Z])\s*\)\s+([A-Z][^:]{2,120})(?::\s*(.*))?$')

_NAMED_ITEM_RE = re.compile(r'^([A-Z][A-Za-z\s\-/()]{2,60}):\s*(.*)')
_PLAIN_TITLE_RE = re.compile(r'^([A-Z][A-Za-z\s\-/()\d]{2,70})$')
_PRED_RE = re.compile(r'^[\u2022\uf0b7•▪\-]?\s*Predecessor\s+activit(?:y|ies)\s*:?\s*$', re.IGNORECASE)
_SUCC_RE = re.compile(r'^[\u2022\uf0b7•▪\-]?\s*Successor\s+activit(?:y|ies)\s*:?\s*$', re.IGNORECASE)
_MHR_RE = re.compile(r'^MHr/(?:Item|meter|square|10meter|5\s*meters?)', re.IGNORECASE)

_ROLE_PAT = (
    r'pipe\s*fitter|plumber|fitter|welder|electrician|mechanical\s+engineer'
    r'|civil\s+engineer|supervisor|foreman|inspector|technician|assistant|helper'
    r'|labourer|laborer|mason|carpenter|rigger|engineer|manager|coordinator'
    r'|draughtsman|operator|painter|scaffolder|estimator'
)
_RESOURCE_RE = re.compile(
    r'^(' + _ROLE_PAT + r')\s*([\d.]+|-|)\s*$',
    re.IGNORECASE
)
_FIG_RE = re.compile(r'^Figure\s+\d+', re.IGNORECASE)
_FIG_CAPTION_RE = re.compile(r'^Figure\s+(\d+)\s*[:\-–]?\s*(.*)', re.IGNORECASE)
_NOISE_RE = re.compile(
    r'planningengineer\.net|privileged\s+document|^page\s+\d+\s+of\s+\d+',
    re.IGNORECASE
)
_BULLET_RE = re.compile(r'^[\u2022\uf0b7•▪\-]\s*')
_PURE_NUM_RE = re.compile(r'^\d[\d\s.\-/]*$')
_EST_HOURS_RE = re.compile(r'^Estimated\s+Hours?', re.IGNORECASE)

_SENTENCE_ENDING_WORDS = {
    'abnormalities', 'drawings', 'usage', 'specifications', 'requirements',
    'approval', 'commissioning', 'testing', 'installation', 'completion',
    'standards', 'guidelines', 'procedures', 'applicable', 'necessary',
}


def _strip_bullet(s: str) -> str:
    return _BULLET_RE.sub('', s).strip()


def _is_noise(s: str) -> bool:
    if not s or len(s) < 2:
        return True
    if _NOISE_RE.search(s):
        return True
    if _PURE_NUM_RE.match(s):
        return True
    return False


def _slug(t: str) -> str:
    return re.sub(r'\W+', '_', t.strip().lower())[:60]


_seen_ids: set = set()

def _make_id(prefix: str) -> str:
    base = _slug(prefix)
    if base not in _seen_ids:
        _seen_ids.add(base)
        return base
    i = 2
    while f"{base}_{i}" in _seen_ids:
        i += 1
    nid = f"{base}_{i}"
    _seen_ids.add(nid)
    return nid


# ══════════════════════════════════════════════════════════════════════════════
# PDF LINE EXTRACTION
# ══════════════════════════════════════════════════════════════════════════════

def extract_lines(pdf_bytes: bytes, page_cutoff: int = 5) -> list[tuple[int, str]]:
    result = []
    try:
        import pdfplumber
        with pdfplumber.open(io.BytesIO(pdf_bytes)) as pdf:
            for pn, page in enumerate(pdf.pages, 1):
                if pn <= page_cutoff:
                    continue
                text = page.extract_text() or ""
                for line in text.split("\n"):
                    result.append((pn, line))
        if result:
            return result
    except Exception:
        pass
    try:
        import fitz
        doc = fitz.open(stream=pdf_bytes, filetype="pdf")
        for pn, page in enumerate(doc, 1):
            if pn <= page_cutoff:
                continue
            text = page.get_text("text") or ""
            for line in text.split("\n"):
                result.append((pn, line))
        doc.close()
    except Exception as e:
        st.error(f"PDF extraction failed: {e}")
    return result


# ══════════════════════════════════════════════════════════════════════════════
# FIX-10: REWRITTEN extract_all_figures
# ══════════════════════════════════════════════════════════════════════════════

_FIG_NUM_RE = re.compile(r'Figure\s*(\d+)\s*:?\s*', re.IGNORECASE)

_FIG_ROLE_RE = re.compile(
    r'\b(Plumber|Electrician|Assistant|Helper|Labou?rer|Foreman|Supervisor'
    r'|Pipefitter|Welder|Technician|Inspector)\b',
    re.IGNORECASE
)

_FIG_HARD_STOP_RE = re.compile(
    r'\b(MHr|Estimated\s+Hours?'
    r'|Predecessor\s+activit|Successor\s+activit'
    r'|Planningengineer|Privileged\s+Document'
    r'|Chapter\s+\d|Division\s+\d'
    r')\b',
    re.IGNORECASE
)
_FIG_SECTION_HDR_RE = re.compile(r'^\d{1,2}\.\d{1,2}[\. ]')
_FIG_ACT_HDR_RE = re.compile(r'^[a-z]\)\s+[A-Z]')


def _fig_clean_fragment(raw: str) -> str:
    s = raw.strip().lstrip(":").strip()
    s = re.sub(
        r'^(?:' + _FIG_ROLE_RE.pattern + r')\s*[\d.]*\s*',
        '', s, flags=re.IGNORECASE
    ).strip()
    m = _FIG_HARD_STOP_RE.search(s)
    if m:
        s = s[:m.start()].strip()
    return s.rstrip(".,;:")


def _fig_is_prose_continuation(line: str) -> bool:
    s = line.strip()
    if not s:
        return False
    if _FIG_HARD_STOP_RE.search(s):
        return False
    if _FIG_ACT_HDR_RE.match(s):
        return False
    if _FIG_SECTION_HDR_RE.match(s):
        return False
    if re.match(r'^(Division|Chapter)', s, re.IGNORECASE):
        return False
    if re.match(
        r'^(?:' + _FIG_ROLE_RE.pattern + r')\s*[\d.]*\s*$',
        s, re.IGNORECASE
    ):
        return False
    m_colon = re.search(r':\s+', s)
    if m_colon:
        after_colon = s[m_colon.end():].strip()
        if len(after_colon.split()) > 4:
            return False
    return True


def extract_all_figures(pdf_bytes: bytes, page_cutoff: int = 5) -> dict:
    page_figs_raw: dict[int, dict[str, str]] = defaultdict(dict)

    try:
        import pdfplumber
        with pdfplumber.open(io.BytesIO(pdf_bytes)) as pdf:
            for pn, page in enumerate(pdf.pages, 1):
                if pn <= page_cutoff:
                    continue

                raw_lines = (page.extract_text() or "").split("\n")
                line_has_fig = [bool(_FIG_NUM_RE.search(l)) for l in raw_lines]

                anchors: list[tuple[int, str, str]] = []
                for li, raw in enumerate(raw_lines):
                    all_m = list(_FIG_NUM_RE.finditer(raw))
                    for mi, m in enumerate(all_m):
                        fig_num = m.group(1)
                        cap_end = all_m[mi+1].start() if mi+1 < len(all_m) else len(raw)
                        frag = _fig_clean_fragment(raw[m.end():cap_end])
                        anchors.append((li, fig_num, frag))

                for ai, (li, fig_num, frag) in enumerate(anchors):
                    parts = [frag] if frag else []

                    next_anchor_line = next(
                        (a[0] for a in anchors[ai+1:] if a[0] != li),
                        len(raw_lines)
                    )

                    cont_li = li + 1
                    if (cont_li < next_anchor_line
                            and cont_li < len(raw_lines)
                            and not line_has_fig[cont_li]):
                        cont = raw_lines[cont_li].strip()
                        if _fig_is_prose_continuation(cont):
                            cont_clean = _fig_clean_fragment(cont)
                            if cont_clean:
                                parts.append(cont_clean)

                    caption = " ".join(p for p in parts if p).strip()
                    fig_id = f"Figure {fig_num}"

                    existing = page_figs_raw[pn].get(fig_id, "")
                    if len(caption) > len(existing):
                        page_figs_raw[pn][fig_id] = caption

    except Exception as e:
        st.error(f"Figure extraction failed: {e}")

    result: dict[int, list] = {}
    for pn in sorted(page_figs_raw):
        result[pn] = [
            {"figure_id": fid, "caption": cap}
            for fid, cap in sorted(
                page_figs_raw[pn].items(),
                key=lambda x: int(re.search(r'\d+', x[0]).group())
            )
        ]
    return result


# ══════════════════════════════════════════════════════════════════════════════
# ACTIVITY BLOCK PARSER
# ══════════════════════════════════════════════════════════════════════════════

def _parse_activity_block(
    letter, act_name, desc_inline, block_lines,
    chapter, division, system, subsystem, workflow, workflow_intro, page,
):
    chunk = ActivityChunk(
        chunk_id=_make_id(f"act_{workflow}_{act_name}"),
        chapter=chapter, division=division, system=system, subsystem=subsystem,
        workflow=workflow, workflow_intro=workflow_intro,
        activity_letter=letter, activity_name=act_name,
        description=desc_inline.strip(), page=page,
    )

    mode = "desc"
    pred_lines, succ_lines, res_lines, desc_extra = [], [], [], []

    def _join_wrapped(raw_lines):
        joined = []
        i = 0
        while i < len(raw_lines):
            line = raw_lines[i].rstrip()
            while i + 1 < len(raw_lines):
                next_s = _strip_bullet(raw_lines[i+1].strip())
                if (line and not line[-1] in '.!?:'
                        and next_s and next_s[0].islower()):
                    i += 1
                    line = line.rstrip() + ' ' + raw_lines[i].strip()
                else:
                    break
            joined.append(line)
            i += 1
        return joined

    block_lines = _join_wrapped(block_lines)

    for raw in block_lines:
        s = _strip_bullet(raw.strip())
        if not s or _is_noise(s):
            continue
        if _PRED_RE.match(s):
            mode = "pred"; continue
        if _SUCC_RE.match(s):
            mode = "succ"; continue
        if _MHR_RE.match(s):
            mode = "resource"; continue
        if _EST_HOURS_RE.match(s):
            continue
        if _FIG_NUM_RE.search(s):
            continue
        if _RESOURCE_RE.match(s):
            mode = "resource"
            res_lines.append(s)
            continue
        if mode == "pred":
            pred_lines.append(s)
        elif mode == "succ":
            succ_lines.append(s)
        elif mode == "resource":
            res_lines.append(s)
        else:
            desc_extra.append(s)

    if desc_extra:
        extra = " ".join(desc_extra)
        chunk.description = (chunk.description + " " + extra).strip() if chunk.description else extra

    for line in pred_lines:
        t = line.strip().rstrip(".,;:")
        if t:
            if len(t.split()) > 12 or t.endswith("."):
                chunk.predecessor_notes.append(t)
            else:
                chunk.predecessors.append(t)

    for line in succ_lines:
        t = line.strip().rstrip(".,;:")
        if t:
            if len(t.split()) > 12 or t.endswith("."):
                chunk.successor_notes.append(t)
            else:
                chunk.successors.append(t)

    for s in res_lines:
        m = _RESOURCE_RE.match(s)
        if not m:
            continue
        role = m.group(1).strip().title()
        qs = (m.group(2) or "").strip()
        qty = None
        if qs and qs != "-":
            try:
                qty = float(qs)
            except ValueError:
                pass
        chunk.resources.append({"role": role, "qty": qty})

    return chunk


# ══════════════════════════════════════════════════════════════════════════════
# NAMED EQUIPMENT ITEM PARSER
# ══════════════════════════════════════════════════════════════════════════════

def _parse_named_item_block(
    item_name, desc_inline, block_lines,
    chapter, division, system, subsystem, workflow, page,
):
    return _parse_activity_block(
        letter="", act_name=item_name, desc_inline=desc_inline,
        block_lines=block_lines, chapter=chapter, division=division,
        system=system, subsystem=subsystem, workflow=workflow,
        workflow_intro="", page=page,
    )


# ══════════════════════════════════════════════════════════════════════════════
# WORKFLOW INTRO DECISION
# ══════════════════════════════════════════════════════════════════════════════

def _is_short_intro(lines):
    clean = [
        l.strip() for l in lines
        if l.strip() and not _is_noise(l.strip()) and not _FIG_RE.match(l.strip())
    ]
    if len(clean) > 4:
        return False
    combined = " ".join(clean).lower()
    return not re.search(r'predecessor|successor|mhr|estimated\s+hours', combined, re.IGNORECASE)


def _extract_workflow_title(lines):
    for i, line in enumerate(lines):
        s = line.strip()
        if not s or _is_noise(s) or _FIG_RE.match(s):
            continue
        s_clean = s.rstrip(":").strip()
        if (re.match(r'^[A-Z][A-Za-z\s\-/()+]{3,70}$', s_clean)
                and not _SECTION_RE.match(s_clean)
                and not _SUBSECTION_RE.match(s_clean)
                and not _CHAPTER_RE.match(s_clean)
                and not _DIVISION_RE.match(s_clean)
                and len(s_clean.split()) <= 10):
            return s_clean, lines[:i] + lines[i+1:]
    return "", lines


# ══════════════════════════════════════════════════════════════════════════════
# DESCRIPTION CHUNK BUILDER
# ══════════════════════════════════════════════════════════════════════════════

def _build_description_chunk(lines, chapter, division, system, subsystem, page):
    text_lines = [
        l.strip() for l in lines
        if l.strip() and not _is_noise(l.strip()) and not _FIG_RE.match(l.strip())
    ]
    text = " ".join(text_lines).strip()
    if not text or len(text.split()) < 3:
        return None
    label = subsystem or system or division or chapter
    return DescriptionChunk(
        chunk_id=_make_id(f"desc_{label}"),
        chapter=chapter, division=division, system=system, subsystem=subsystem,
        text=text, page=page,
    )


# ══════════════════════════════════════════════════════════════════════════════
# PENDING BLOCK CLASSIFIERS
# ══════════════════════════════════════════════════════════════════════════════

def _has_mhr_table(lines):
    return any(_MHR_RE.match(l.strip()) for l in lines)

def _has_pred_succ(lines):
    return any(_PRED_RE.match(_strip_bullet(l.strip())) or _SUCC_RE.match(_strip_bullet(l.strip())) for l in lines)

def _has_activity_header(lines):
    return any(_ACT_HDR_RE.match(l.strip()) for l in lines)


# ══════════════════════════════════════════════════════════════════════════════
# NAMED ITEM GUARDS
# ══════════════════════════════════════════════════════════════════════════════

_NOT_EQUIPMENT_FIRST = {
    'figure', 'note', 'table', 'see', 'refer', 'including',
    'description', 'general', 'introduction', 'overview', 'summary',
    'and', 'or', 'the', 'a', 'an', 'supply', 'received', 'main',
    'bespoke', 'all',
}

def _looks_like_equipment_name(name):
    words = name.lower().split()
    if not words:
        return False
    if words[0] in _NOT_EQUIPMENT_FIRST:
        return False
    if words[-1] in _SENTENCE_ENDING_WORDS:
        return False
    if len(words) > 6:
        return False
    if not name[0].isupper():
        return False
    return True


def _block_has_named_item_boundaries(lines):
    def _next_n_have_workflow(idx, n=12):
        window = lines[idx+1:idx+1+n]
        return _has_mhr_table(window) or _has_pred_succ(window)

    for i, raw in enumerate(lines):
        s = raw.strip()
        if not s or _is_noise(s) or _FIG_RE.match(s):
            continue
        m_colon = _NAMED_ITEM_RE.match(s)
        if m_colon and _looks_like_equipment_name(m_colon.group(1)):
            return True
        m_plain = _PLAIN_TITLE_RE.match(s)
        if (m_plain and _looks_like_equipment_name(s)
                and not _MHR_RE.match(s) and not _RESOURCE_RE.match(s)
                and not _EST_HOURS_RE.match(s) and not _SECTION_RE.match(s)
                and not _SUBSECTION_RE.match(s) and not _ACT_HDR_RE.match(s)
                and _next_n_have_workflow(i)):
            return True
    return False


def _split_pending_into_named_items(
    lines, chapter, division, system, subsystem, workflow, page
):
    chunks = []
    current_name, current_desc, current_block = "", "", []

    def _flush_item():
        if not current_name:
            return
        c = _parse_named_item_block(
            item_name=current_name, desc_inline=current_desc,
            block_lines=current_block, chapter=chapter, division=division,
            system=system, subsystem=subsystem, workflow=workflow, page=page,
        )
        chunks.append(c)

    def _next_n_lines_have_workflow(idx, n=12):
        window = lines[idx+1:idx+1+n]
        return _has_mhr_table(window) or _has_pred_succ(window)

    for i, raw in enumerate(lines):
        s = raw.strip()
        if not s or _is_noise(s) or _FIG_RE.match(s):
            continue
        m_colon = _NAMED_ITEM_RE.match(s)
        if m_colon and _looks_like_equipment_name(m_colon.group(1)):
            _flush_item()
            current_name  = m_colon.group(1).strip()
            current_desc  = (m_colon.group(2) or "").strip()
            current_block = []
            continue
        m_plain = _PLAIN_TITLE_RE.match(s)
        if (m_plain and _looks_like_equipment_name(s)
                and not _MHR_RE.match(s) and not _RESOURCE_RE.match(s)
                and not _EST_HOURS_RE.match(s) and not _SECTION_RE.match(s)
                and not _SUBSECTION_RE.match(s) and not _CHAPTER_RE.match(s)
                and not _DIVISION_RE.match(s) and not _ACT_HDR_RE.match(s)
                and _next_n_lines_have_workflow(i)):
            _flush_item()
            current_name  = s.rstrip(":").strip()
            current_desc  = ""
            current_block = []
            continue
        if current_name:
            current_block.append(raw)

    _flush_item()
    return chunks


# ══════════════════════════════════════════════════════════════════════════════
# DIRECT ACTIVITY EMITTER
# ══════════════════════════════════════════════════════════════════════════════

def _flush_pending_as_direct_activity(
    pending_lines, chapter, division, system, subsystem, workflow, page, act_chunks
):
    if _block_has_named_item_boundaries(pending_lines):
        items = _split_pending_into_named_items(
            pending_lines, chapter, division, system, subsystem,
            workflow or re.sub(r'^\d[\d.]*\s*', '', system).strip(), page,
        )
        if items:
            act_chunks.extend(items)
            return

    act_name = (
        re.sub(r'^\d[\d.]*\s*', '', subsystem).strip()
        or re.sub(r'^\d[\d.]*\s*', '', system).strip()
        or workflow or "Unknown Activity"
    )
    desc_lines, meta_lines = [], []
    in_meta = False
    for raw in pending_lines:
        s = _strip_bullet(raw.strip())
        if not s or _is_noise(s) or _FIG_RE.match(s):
            continue
        if _PRED_RE.match(s) or _SUCC_RE.match(s) or _MHR_RE.match(s) or _EST_HOURS_RE.match(s):
            in_meta = True
        if in_meta:
            meta_lines.append(raw)
        else:
            desc_lines.append(raw)

    desc_text = " ".join(
        l.strip() for l in desc_lines
        if l.strip() and not _is_noise(l.strip()) and not _FIG_RE.match(l.strip())
    ).strip()

    chunk = _parse_activity_block(
        letter="", act_name=act_name, desc_inline=desc_text,
        block_lines=meta_lines, chapter=chapter, division=division,
        system=system, subsystem=subsystem,
        workflow=workflow or act_name, workflow_intro="", page=page,
    )
    act_chunks.append(chunk)


# ══════════════════════════════════════════════════════════════════════════════
# MAIN CHUNKER
# ══════════════════════════════════════════════════════════════════════════════

def chunk_pdf(pdf_bytes: bytes, page_cutoff: int = 5) -> tuple[list, list]:
    global _seen_ids
    _seen_ids = set()

    flat_lines = extract_lines(pdf_bytes, page_cutoff)
    desc_chunks: list[DescriptionChunk] = []
    act_chunks:  list[ActivityChunk]    = []

    cur_chapter = cur_division = cur_system = cur_subsystem = ""
    cur_page = 0
    pending_lines: list[str] = []
    pending_page: int = 0
    cur_act_letter: Optional[str] = None
    cur_act_name = cur_act_inline = ""
    cur_act_block: list[str] = []
    cur_act_page = 0
    cur_workflow = cur_workflow_intro = ""
    is_first_activity = True

    def _flush_pending_as_description():
        if not pending_lines:
            return
        chunk = _build_description_chunk(
            pending_lines, cur_chapter, cur_division,
            cur_system, cur_subsystem, pending_page or cur_page
        )
        if chunk:
            desc_chunks.append(chunk)

    def _flush_current_activity():
        nonlocal cur_act_letter, cur_act_name, cur_act_inline
        nonlocal cur_act_block, cur_act_page, is_first_activity
        if cur_act_letter is None:
            return
        wf_intro = cur_workflow_intro if is_first_activity else ""
        chunk = _parse_activity_block(
            letter=cur_act_letter, act_name=cur_act_name,
            desc_inline=cur_act_inline, block_lines=cur_act_block,
            chapter=cur_chapter, division=cur_division,
            system=cur_system, subsystem=cur_subsystem,
            workflow=cur_workflow, workflow_intro=wf_intro, page=cur_act_page,
        )
        act_chunks.append(chunk)
        cur_act_letter = None
        cur_act_name = cur_act_inline = ""
        cur_act_block = []
        is_first_activity = False

    def _flush_pending_as_workflow_context():
        nonlocal cur_workflow, cur_workflow_intro, is_first_activity
        title, remaining = _extract_workflow_title(pending_lines)
        intro_parts = [
            l.strip() for l in remaining
            if l.strip() and not _is_noise(l.strip()) and not _FIG_RE.match(l.strip())
        ]
        intro = " ".join(intro_parts).strip()
        cur_workflow = (
            title
            or re.sub(r'^\d[\d.]*\s*', '', cur_subsystem).strip()
            or re.sub(r'^\d[\d.]*\s*', '', cur_system).strip()
        )
        cur_workflow_intro = intro if _is_short_intro(remaining) else ""
        is_first_activity = True

    def _flush_pending_smart():
        if not pending_lines:
            return
        has_act = _has_activity_header(pending_lines)
        has_meta = _has_pred_succ(pending_lines) or _has_mhr_table(pending_lines)
        if has_act:
            _flush_pending_as_workflow_context()
        elif has_meta:
            _flush_pending_as_direct_activity(
                pending_lines, cur_chapter, cur_division, cur_system, cur_subsystem,
                cur_workflow, pending_page or cur_page, act_chunks,
            )
        else:
            _flush_pending_as_description()

    # AFTER
    def _start_new_section(new_system, new_subsystem, page):
        nonlocal cur_system, cur_subsystem, cur_workflow
        nonlocal cur_workflow_intro, is_first_activity, pending_lines, pending_page
        _flush_current_activity()
        if pending_lines:
            _flush_pending_smart()
            pending_lines = []
        if new_system and new_system != cur_system:
            # New top-level system — reset workflow fully
            cur_system = new_system
            cur_workflow = cur_workflow_intro = ""
            is_first_activity = True
        elif new_system:
            # Same system re-stated — keep workflow
            cur_system = new_system
        if new_subsystem is not None:
            cur_subsystem = new_subsystem
            # Do NOT reset cur_workflow here — subsection is still within
            # the same workflow sequence (e.g. activities c/d/e of a turnstile
            # workflow crossing a subsection boundary should keep their workflow name)
            cur_workflow_intro = ""
            is_first_activity = True
        pending_page = page

    for idx, (pn, raw) in enumerate(flat_lines):
        s = raw.strip()
        if not s or _is_noise(s):
            continue
        cur_page = pn

        m = _CHAPTER_RE.match(s)
        if m:
            _flush_current_activity()
            if pending_lines:
                _flush_pending_smart()
                pending_lines = []
            cur_chapter = s
            cur_division = f"Division {m.group(2)} – {m.group(3).strip()}"
            cur_system = cur_subsystem = cur_workflow = cur_workflow_intro = ""
            is_first_activity = True
            pending_page = pn
            continue

        # AFTER
        m = _DIVISION_RE.match(s)
        if m and not _SECTION_RE.match(s):
            _flush_current_activity()
            if pending_lines:
                _flush_pending_smart()
                pending_lines = []
            new_division = s
            if new_division != cur_division:
                # Genuinely new division — full reset
                cur_division = new_division
                cur_system = cur_subsystem = cur_workflow = cur_workflow_intro = ""
                is_first_activity = True
            else:
                # Repeated division header (page-top repeat) — keep workflow context
                cur_division = new_division
            pending_page = pn
            continue


        m = _SUBSECTION_RE.match(s)
        if m:
            _start_new_section(new_system="", new_subsystem=s, page=pn)
            pending_page = pn
            continue

        m = _SECTION_RE.match(s) or _SECTION_COLON_RE.match(s)
        if m and not _SUBSECTION_RE.match(s):
            _start_new_section(new_system=s.rstrip(':'), new_subsystem="", page=pn)
            pending_page = pn
            continue

        m = _ACT_HDR_RE.match(s)
        if m:
            _flush_current_activity()
            if is_first_activity and pending_lines:
                _flush_pending_as_workflow_context()
                pending_lines = []
            elif pending_lines:
                _flush_pending_smart()
                pending_lines = []
            cur_act_letter = m.group(1).lower()
            cur_act_name = (m.group(2) or "").strip().rstrip(":")
            cur_act_inline = (m.group(3) or "").strip()
            cur_act_page = pn
            cur_act_block = []
            continue

        if cur_act_letter is not None:
            cur_act_block.append(raw)
            continue

        pending_lines.append(raw)
        if not pending_page:
            pending_page = pn

    _flush_current_activity()
    if pending_lines:
        _flush_pending_smart()

    # ── Post-pass: assign all PDF figures to nearest activity ──────────────
    all_figs = extract_all_figures(pdf_bytes, page_cutoff)

    for a in act_chunks:
        a.figures = []

    act_by_page = sorted(((a.page, a) for a in act_chunks), key=lambda x: x[0])
    already: set[tuple] = set()

    for fig_page in sorted(all_figs):
        figs = all_figs[fig_page]
        target = None
        for page, chunk in act_by_page:
            if page <= fig_page:
                target = chunk
            else:
                break
        if target is None and act_by_page:
            target = act_by_page[0][1]
        if target is not None:
            for fig in figs:
                key = (fig["figure_id"], id(target))
                if key not in already:
                    target.figures.append(fig)
                    already.add(key)

    return desc_chunks, act_chunks


# ══════════════════════════════════════════════════════════════════════════════
# UI HELPERS
# ══════════════════════════════════════════════════════════════════════════════

CSS = """
<style>
body, .stApp { background: #0d1117 !important; color: #e6edf3; }
section[data-testid="stSidebar"] { background: #161b22 !important; border-right:1px solid #21262d; }
.title { font-size:1.4rem; font-weight:700; color:#58a6ff;
         border-bottom:1px solid #21262d; padding-bottom:12px; margin-bottom:4px;
         font-family: monospace; }
.subtitle { font-size:.80rem; color:#8b949e; margin-bottom:20px; }
.stat-row { display:flex; gap:8px; flex-wrap:wrap; margin-bottom:20px; }
.stat-card { background:#161b22; border:1px solid #21262d; border-radius:8px;
             padding:10px 18px; text-align:center; min-width:80px; }
.stat-num  { font-size:1.4rem; font-weight:700; font-family:monospace; line-height:1; }
.stat-lbl  { font-size:.60rem; color:#6e7681; text-transform:uppercase;
             letter-spacing:.06em; margin-top:3px; }
.dc { background:#161b22; border:1px solid #3fb95044;
      border-left:4px solid #3fb950; border-radius:10px;
      overflow:hidden; margin-bottom:12px; }
.dc-hdr { background:#0f1e12; padding:9px 14px; display:flex; align-items:center; gap:10px; }
.dc-badge { font-size:.68rem; font-weight:700; background:#3fb95022; color:#3fb950;
            border:1px solid #3fb95055; border-radius:4px; padding:2px 8px;
            font-family:monospace; white-space:nowrap; }
.dc-title { font-size:.92rem; font-weight:600; color:#e6edf3; flex:1; }
.dc-meta  { font-size:.62rem; color:#6e7681; font-family:monospace; }
.dc-body  { font-size:.84rem; color:#c9d1d9; line-height:1.65;
            padding:12px 16px; white-space:pre-wrap; word-break:break-word; }
.dc-id    { font-size:.58rem; color:#30363d; padding:2px 14px 6px;
            font-family:monospace; }
.ac { background:#161b22; border:1px solid #388bfd44;
      border-left:4px solid #388bfd; border-radius:10px;
      overflow:hidden; margin-bottom:12px; }
.ac-hdr  { background:#1c2128; padding:9px 14px; display:flex; align-items:center; gap:10px; }
.ac-badge { font-size:.68rem; font-weight:700; background:#388bfd22; color:#58a6ff;
            border:1px solid #388bfd55; border-radius:4px; padding:2px 8px;
            font-family:monospace; white-space:nowrap; }
.ac-title { font-size:.92rem; font-weight:600; color:#e6edf3; flex:1; }
.ac-wf   { font-size:.62rem; color:#6e7681; font-family:monospace; }
.ac-id   { font-size:.58rem; color:#30363d; padding:2px 14px 6px; font-family:monospace; }
.ac-sec  { border-top:1px solid #21262d; padding:8px 14px; }
.ac-sec-lbl { font-size:.60rem; font-weight:700; letter-spacing:.07em;
              text-transform:uppercase; margin-bottom:5px; font-family:monospace; }
.ac-body { font-size:.83rem; color:#c9d1d9; line-height:1.6;
           white-space:pre-wrap; word-break:break-word; }
.intro-banner { background:#1c2128; border-left:3px solid #79c0ff;
                border-radius:6px; padding:8px 14px; margin-bottom:10px;
                font-size:.81rem; color:#8b949e; line-height:1.55; }
.intro-lbl { font-size:.60rem; font-weight:700; color:#79c0ff;
             text-transform:uppercase; letter-spacing:.07em; }
.tag { display:inline-block; border-radius:4px; padding:2px 8px;
       font-size:.67rem; font-family:monospace; margin:2px; }
.tag-pred { background:#3d1a1a; border:1px solid #f8514933; color:#f85149; }
.tag-succ { background:#1a3d1e; border:1px solid #3fb95033; color:#3fb950; }
.tag-res  { background:#3d2d1a; border:1px solid #e3b34133; color:#e3b341; }
.tag-note { background:#2d2d1a; border:1px solid #d2992244; color:#d29922; }
.tag-fig  { background:#2d1a3d; border:1px solid #a371f744; color:#a371f7; }
</style>
"""

def _e(t): return str(t).replace('&', '&amp;').replace('<', '&lt;').replace('>', '&gt;')

def _render_desc(dc: DescriptionChunk) -> str:
    label = re.sub(r'^\d[\d.]*\s*', '', dc.display_label()).strip()
    meta  = dc.metadata_summary()
    return (
        f'<div class="dc"><div class="dc-hdr">'
        f'<span class="dc-badge">📝 DESCRIPTION</span>'
        f'<span class="dc-title">{_e(label or dc.chunk_id)}</span>'
        f'<span class="dc-meta">p.{dc.page}</span>'
        f'</div><div class="dc-id">{_e(dc.chunk_id)} · {_e(meta)}</div>'
        f'<div class="dc-body">{_e(dc.text[:1200])}'
        f'{"…" if len(dc.text) > 1200 else ""}</div></div>'
    )

def _render_act(ac: ActivityChunk) -> str:
    label  = ac.display_label()
    meta   = ac.metadata_summary()
    letter = f"[{ac.activity_letter.upper()}]" if ac.activity_letter else "[ITEM]"
    html = (
        f'<div class="ac"><div class="ac-hdr">'
        f'<span class="ac-badge">⚙ ACTIVITY {_e(letter)}</span>'
        f'<span class="ac-title">{_e(ac.activity_name or ac.workflow or "—")}</span>'
        f'<span class="ac-wf">{_e(ac.workflow or "")} · p.{ac.page}</span>'
        f'</div><div class="ac-id">{_e(ac.chunk_id)} · {_e(meta)}</div>'
    )
    if ac.workflow_intro:
        html += (
            f'<div class="ac-sec"><div class="intro-banner">'
            f'<div class="intro-lbl">📖 Workflow Intro (merged)</div>'
            f'{_e(ac.workflow_intro[:400])}</div></div>'
        )
    if ac.description:
        html += (
            f'<div class="ac-sec">'
            f'<div class="ac-sec-lbl" style="color:#8b949e">📝 Description</div>'
            f'<div class="ac-body">{_e(ac.description[:800])}</div></div>'
        )
    if ac.predecessors:
        tags = "".join(f'<span class="tag tag-pred">⬅ {_e(p)}</span>' for p in ac.predecessors)
        html += (
            f'<div class="ac-sec">'
            f'<div class="ac-sec-lbl" style="color:#f85149">⬅ Predecessors</div>'
            f'<div>{tags}</div></div>'
        )
    if ac.predecessor_notes:
        tags = "".join(f'<span class="tag tag-note">📋 {_e(n[:120])}</span>' for n in ac.predecessor_notes)
        html += (
            f'<div class="ac-sec">'
            f'<div class="ac-sec-lbl" style="color:#d29922">📋 Predecessor Notes</div>'
            f'<div>{tags}</div></div>'
        )
    if ac.successors:
        tags = "".join(f'<span class="tag tag-succ">➡ {_e(s)}</span>' for s in ac.successors)
        html += (
            f'<div class="ac-sec">'
            f'<div class="ac-sec-lbl" style="color:#3fb950">➡ Successors</div>'
            f'<div>{tags}</div></div>'
        )
    if ac.successor_notes:
        tags = "".join(f'<span class="tag tag-note">📋 {_e(n[:120])}</span>' for n in ac.successor_notes)
        html += (
            f'<div class="ac-sec">'
            f'<div class="ac-sec-lbl" style="color:#d29922">📋 Successor Notes</div>'
            f'<div>{tags}</div></div>'
        )
    if ac.resources:
        tags = "".join(
            f'<span class="tag tag-res">⚙ {_e(r["role"])}'
            f'{": " + str(r["qty"]) + " MHr" if r["qty"] is not None else ""}</span>'
            for r in ac.resources
        )
        html += (
            f'<div class="ac-sec">'
            f'<div class="ac-sec-lbl" style="color:#e3b341">⚙ Resources</div>'
            f'<div>{tags}</div></div>'
        )
    if ac.figures:
        tags = "".join(
            f'<span class="tag tag-fig">🖼 {_e(f["figure_id"])}'
            f'{": " + _e(f["caption"]) if f["caption"] else ""}</span>'
            for f in ac.figures
        )
        html += (
            f'<div class="ac-sec">'
            f'<div class="ac-sec-lbl" style="color:#a371f7">🖼 Figures</div>'
            f'<div>{tags}</div></div>'
        )
    html += "</div>"
    return html


# ══════════════════════════════════════════════════════════════════════════════
# STREAMLIT APP
# ══════════════════════════════════════════════════════════════════════════════

def main():
    st.markdown(CSS, unsafe_allow_html=True)
    st.markdown(
        '<div class="title">📄 MEP PDF Chunker</div>'
        '<div class="subtitle">'
        'Two chunk types only: '
        '<span style="color:#3fb950">DESCRIPTION</span> (prose sections, no workflow metadata) · '
        '<span style="color:#58a6ff">ACTIVITY</span> (a/b/c activities with predecessor/successor/resources)'
        '</div>',
        unsafe_allow_html=True
    )

    with st.sidebar:
        st.markdown("### ⚙️ Settings")
        page_cutoff = st.slider("Skip first N pages", 0, 20, 5)
        st.markdown("---")
        st.markdown("### 🔍 Filter")
        show_desc = st.checkbox("Show Description chunks", True)
        show_act  = st.checkbox("Show Activity chunks", True)
        filter_text = st.text_input("Search text", placeholder="pump, valve, fire alarm…")
        st.markdown("---")
        st.markdown("### 📊 Group By")
        group_by = st.selectbox("Group by", ["None", "Division", "System", "Chunk Type"])

    uploaded = st.file_uploader("Upload MEP PDF", type=["pdf"])
    if not uploaded:
        st.info("⬆️ Upload a PDF to begin chunking.")
        return

    if st.button("🔍 Parse PDF", type="primary", use_container_width=False):
        with st.spinner("Extracting and chunking PDF…"):
            pdf_bytes = uploaded.read()
            desc_chunks, act_chunks = chunk_pdf(pdf_bytes, page_cutoff=page_cutoff)
        st.session_state["desc_chunks"] = desc_chunks
        st.session_state["act_chunks"]  = act_chunks
        st.success(f"✅ {len(desc_chunks)} description chunks · {len(act_chunks)} activity chunks")

    desc_chunks: list[DescriptionChunk] = st.session_state.get("desc_chunks", [])
    act_chunks:  list[ActivityChunk]    = st.session_state.get("act_chunks", [])
    if not desc_chunks and not act_chunks:
        return

    total          = len(desc_chunks) + len(act_chunks)
    acts_with_pred = sum(1 for a in act_chunks if a.predecessors)
    acts_with_succ = sum(1 for a in act_chunks if a.successors)
    acts_with_res  = sum(1 for a in act_chunks if a.resources)
    acts_with_intro= sum(1 for a in act_chunks if a.workflow_intro)

    stat_html = '<div class="stat-row">' + "".join(
        f'<div class="stat-card">'
        f'<div class="stat-num" style="color:{c}">{n}</div>'
        f'<div class="stat-lbl">{l}</div>'
        f'</div>'
        for n, l, c in [
            (len(desc_chunks),   "Description",      "#3fb950"),
            (len(act_chunks),    "Activity",         "#58a6ff"),
            (total,              "Total Chunks",     "#e6edf3"),
            (acts_with_pred,     "With Predecessor", "#f85149"),
            (acts_with_succ,     "With Successor",   "#3fb950"),
            (acts_with_res,      "With Resources",   "#e3b341"),
            (acts_with_intro,    "Merged Intros",    "#79c0ff"),
        ]
    ) + "</div>"
    st.markdown(stat_html, unsafe_allow_html=True)

    filtered_desc = desc_chunks if show_desc else []
    filtered_act  = act_chunks  if show_act  else []

    if filter_text:
        q = filter_text.lower()
        filtered_desc = [
            d for d in filtered_desc
            if q in d.text.lower() or q in d.display_label().lower()
        ]
        filtered_act = [
            a for a in filtered_act
            if (q in a.description.lower() or q in a.activity_name.lower()
                or q in a.workflow.lower() or q in a.workflow_intro.lower()
                or any(q in p.lower() for p in a.predecessors + a.successors))
        ]

    st.caption(
        f"Showing {len(filtered_desc)} description · {len(filtered_act)} activity"
        + (f' (filtered by "{filter_text}")' if filter_text else "")
    )

    tab_all, tab_desc, tab_act = st.tabs([
        f"🗂 All ({len(filtered_desc) + len(filtered_act)})",
        f"📝 Description ({len(filtered_desc)})",
        f"⚙ Activity ({len(filtered_act)})",
    ])

    def _render_all(desc_list, act_list):
        combined = (
            [(d.page, "desc", d) for d in desc_list] +
            [(a.page, "act",  a) for a in act_list]
        )
        combined.sort(key=lambda x: (x[0], x[1]))
        if group_by == "None":
            for _, ctype, chunk in combined:
                if ctype == "desc":
                    st.markdown(_render_desc(chunk), unsafe_allow_html=True)
                else:
                    st.markdown(_render_act(chunk), unsafe_allow_html=True)
        else:
            def _group_key(item):
                _, ctype, chunk = item
                if group_by == "Division":
                    return chunk.division or "Unknown Division"
                elif group_by == "System":
                    s = chunk.system or ""
                    return re.sub(r'^\d[\d.]*\s*', '', s).strip() or "Unknown System"
                elif group_by == "Chunk Type":
                    return "📝 Description" if ctype == "desc" else "⚙ Activity"
                return "All"
            groups: dict = defaultdict(list)
            for item in combined:
                groups[_group_key(item)].append(item)
            for group_name, items in sorted(groups.items()):
                with st.expander(f"📁 {group_name}  ({len(items)} chunks)", expanded=False):
                    for _, ctype, chunk in items:
                        if ctype == "desc":
                            st.markdown(_render_desc(chunk), unsafe_allow_html=True)
                        else:
                            st.markdown(_render_act(chunk), unsafe_allow_html=True)

    with tab_all:
        _render_all(filtered_desc, filtered_act)
    with tab_desc:
        if not filtered_desc:
            st.info("No description chunks to show.")
        else:
            for dc in filtered_desc:
                st.markdown(_render_desc(dc), unsafe_allow_html=True)
    with tab_act:
        if not filtered_act:
            st.info("No activity chunks to show.")
        else:
            by_wf: dict = defaultdict(list)
            for ac in filtered_act:
                key = f"{ac.division} :: {ac.system} :: {ac.workflow}"
                by_wf[key].append(ac)
            for wf_key, acts in sorted(by_wf.items()):
                first = acts[0]
                sys_d = re.sub(r'^\d[\d.]*\s*', '', first.system).strip()
                wf    = first.workflow or sys_d or "Unknown Workflow"
                crumbs = [p for p in [
                    re.sub(r'^Chapter\s+\d+:\s*', '', first.chapter).strip(),
                    re.sub(r'^Division\s+\d+\s*[-–]\s*', '', first.division).strip(),
                    sys_d, wf
                ] if p]
                label = " → ".join(dict.fromkeys(crumbs))
                with st.expander(f"📁 {label}  ({len(acts)} activities)", expanded=False):
                    for ac in acts:
                        st.markdown(_render_act(ac), unsafe_allow_html=True)


if __name__ == "__main__":
    main()