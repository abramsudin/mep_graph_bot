
from __future__ import annotations
import io, re, json, math, base64, os, time
from dataclasses import dataclass, field
from collections import defaultdict
from typing import Optional
from pathlib import Path

import streamlit as st
import numpy as np
from PIL import Image, ImageEnhance, ImageFilter

st.set_page_config(page_title="MEP Intelligence Pipeline", page_icon="⚙", layout="wide")
 
try:
    import fitz
    FITZ_OK = True
except ImportError:
    FITZ_OK = False

try:
    import pdfplumber
    PLUMBER_OK = True
except ImportError:
    PLUMBER_OK = False

try:
    import docx as _docx
    DOCX_OK = True
except ImportError:
    DOCX_OK = False

try:
    import ezdxf
    DXF_OK = True
except ImportError:
    DXF_OK = False

try:
    import pytesseract
    TESS_OK = True
except ImportError:
    TESS_OK = False

try:
    import cv2
    CV2_OK = True
except ImportError:
    CV2_OK = False


LLM_MODELS = {
    "Gemini 2.0 Flash (fast)":     "google/gemini-2.0-flash-001",
    "GPT-4o Mini (cheap)":         "openai/gpt-4o-mini",
    "Llama 3.1 70B (free)":        "meta-llama/llama-3.1-70b-instruct:free",
    "Gemini 1.5 Flash":            "google/gemini-flash-1.5",
}

VLM_MODELS = {
    "Gemini 2.0 Flash Vision":     "google/gemini-2.0-flash-001",
    "GPT-4o (vision)":             "openai/gpt-4o",
    "Gemini 1.5 Flash Vision":     "google/gemini-flash-1.5",
    "Llama 3.2 11B Vision (free)": "meta-llama/llama-3.2-11b-vision-instruct:free",
}


def _openrouter_call(system_prompt: str, user_content, model: str) -> tuple[str, dict | None]:
    import urllib.request, urllib.error

    api_key = st.session_state.get("or_api_key", "").strip()
    if not api_key:
        raise ValueError("No OpenRouter API key set.")

    messages = [{"role": "system", "content": system_prompt}]
    messages.append({"role": "user", "content": user_content})

    payload = json.dumps({
        "model": model,
        "max_tokens": 2500,
        "messages": messages,
    }).encode("utf-8")

    req = urllib.request.Request(
        "https://openrouter.ai/api/v1/chat/completions",
        data=payload,
        headers={
            "Authorization": f"Bearer {api_key}",
            "Content-Type":  "application/json",
            "HTTP-Referer":  "https://mep-pipeline",
            "X-Title":       "MEP Intelligence Pipeline",
        },
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=90) as resp:
            data = json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as e:
        body = e.read().decode("utf-8")
        raise RuntimeError(f"OpenRouter HTTP {e.code}: {body}")

    raw = data["choices"][0]["message"]["content"].strip()
    clean = re.sub(r'^```(?:json)?\s*', '', raw)
    clean = re.sub(r'\s*```$', '', clean)
    try:
        return raw, json.loads(clean)
    except json.JSONDecodeError:
        return raw, None


def _pil_to_base64(img: Image.Image, fmt="JPEG") -> str:
    buf = io.BytesIO()
    img.save(buf, format=fmt)
    return base64.b64encode(buf.getvalue()).decode("utf-8")


# ══════════════════════════════════════════════════════════════════════════════
# SECTION 1 — DOCUMENT INGESTION & EXTRACTION
# ══════════════════════════════════════════════════════════════════════════════

@dataclass
class ExtractedPage:
    page_num:   int
    text:       str = ""
    is_scanned: bool = False
    ocr_text:   str = ""
    tables:     list = field(default_factory=list)

@dataclass
class ExtractedFigure:
    fig_id:    str
    caption:   str
    page_num:  int
    bbox:      tuple = ()
    image:     Optional[Image.Image] = None
    img_type:  str = ""
    context:   str = ""
    image_count: int = 1


# ══════════════════════════════════════════════════════════════════════════════
# IMAGE STITCHING HELPER
# ══════════════════════════════════════════════════════════════════════════════

def _stitch_images_horizontal(images: list[Image.Image], gap: int = 12) -> Image.Image:
    if not images:
        raise ValueError("No images to stitch")
    if len(images) == 1:
        return images[0].copy()

    max_h = max(img.height for img in images)
    resized = []
    for img in images:
        if img.height != max_h:
            scale = max_h / img.height
            new_w = max(1, int(img.width * scale))
            resample = Image.LANCZOS if hasattr(Image, "LANCZOS") else Image.ANTIALIAS
            img = img.resize((new_w, max_h), resample)
        resized.append(img.convert("RGB"))

    total_w = sum(img.width for img in resized) + gap * (len(resized) - 1)
    canvas = Image.new("RGB", (total_w, max_h), (255, 255, 255))
    x = 0
    for img in resized:
        canvas.paste(img, (x, 0))
        x += img.width + gap
    return canvas


# ══════════════════════════════════════════════════════════════════════════════
# PAGE NUMBER MAPPING
# ══════════════════════════════════════════════════════════════════════════════

def _build_pdf_page_map(pdf_bytes: bytes) -> dict[int, int]:
    mapping: dict[int, int] = {}
    if not PLUMBER_OK:
        return mapping

    _PAGE_FOOTER_PAT = re.compile(r'Page\s+(\d+)\s+of\s+\d+', re.IGNORECASE)

    try:
        with pdfplumber.open(io.BytesIO(pdf_bytes)) as pdf:
            total = len(pdf.pages)
            for pn in range(total):
                pdf_page_1based = pn + 1
                pg = pdf.pages[pn]
                h = float(pg.height)
                words = pg.extract_words()
                bottom_words = [w for w in words if float(w["top"]) > h * 0.88]
                bottom_text  = " ".join(w["text"] for w in bottom_words)
                m = _PAGE_FOOTER_PAT.search(bottom_text)
                if m:
                    mapping[pdf_page_1based] = int(m.group(1))
                else:
                    mapping[pdf_page_1based] = pdf_page_1based
    except Exception:
        pass

    return mapping


# ══════════════════════════════════════════════════════════════════════════════
# P2 ONLY — Colour normalisation + contrast enhancement
# ══════════════════════════════════════════════════════════════════════════════

@dataclass
class ColourBundle:
    """Minimal preprocessing: colour image for VLM + enhanced grayscale for OCR."""
    colour_image:  Image.Image
    gray_image:    Image.Image
    original_size: tuple
    method:        str = ""


def preprocess_colour_and_contrast(img: Image.Image) -> ColourBundle:
    original_size = img.size
    colour = img.convert("RGB")
    gray_pil = colour.convert("L")

    if CV2_OK:
        arr = np.array(gray_pil)
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        arr_eq = clahe.apply(arr)
        gray_enhanced = Image.fromarray(arr_eq)
        method = "CLAHE (cv2)"
    else:
        from PIL import ImageOps
        gray_enhanced = ImageOps.autocontrast(gray_pil, cutoff=1)
        method = "AutoContrast (PIL fallback)"

    gray_enhanced = ImageEnhance.Contrast(gray_enhanced).enhance(1.5)
    gray_enhanced = gray_enhanced.filter(ImageFilter.SHARPEN)

    return ColourBundle(
        colour_image=colour,
        gray_image=gray_enhanced,
        original_size=original_size,
        method=method,
    )


def detect_if_scanned(text: str) -> bool:
    if not text or len(text.strip()) < 30:
        return True
    words = text.split()
    return len(words) < 10


def run_ocr(img: Image.Image) -> str:
    if not TESS_OK:
        return ""
    try:
        return pytesseract.image_to_string(img)
    except Exception:
        return ""


_FIG_CAPTION_PAT = re.compile(
    r'(?:Figure|Fig\.?|FIG\.?)\s*[\d]+[\d.\-]*[:\s]*(.*)',
    re.IGNORECASE
)


def build_figure_context_window(fig: ExtractedFigure, all_pages: list[ExtractedPage], window: int = 1) -> str:
    texts = []
    for pg in all_pages:
        if abs(pg.page_num - fig.page_num) <= window:
            t = (pg.ocr_text or pg.text or "").strip()
            if t:
                texts.append(t[:800])
    return " ".join(texts)[:2000]


def _clean_fig_caption(raw: str) -> str:
    raw = raw.strip().rstrip(".,;:")
    m2 = re.search(r'(?:Figure|Fig\.?)\s*\d+', raw, re.IGNORECASE)
    if m2 and m2.start() > 0:
        raw = raw[:m2.start()].strip().rstrip(".,;:")
    return raw


_GLOBAL_FIG_PAT = re.compile(
    r'Figure\s*(\d+[\d.\-]*)\s*[:\-–]?\s*([^\n\r]{0,200})',
    re.IGNORECASE,
)


def _build_global_fig_refs(
    pdf_bytes: bytes,
    page_cutoff: int,
    doc_page_map: dict[int, int],
) -> list[tuple[int, str, str, int]]:
    refs: list[tuple[int, str, str, int]] = []
    seen: set[int] = set()

    if not PLUMBER_OK:
        return refs

    try:
        with pdfplumber.open(io.BytesIO(pdf_bytes)) as pdf:
            for pn, pg in enumerate(pdf.pages, 1):
                doc_page = doc_page_map.get(pn, pn)
                text = pg.extract_text() or ""
                for m in _GLOBAL_FIG_PAT.finditer(text):
                    raw_num = re.split(r'[.\-]', m.group(1))[0]
                    try:
                        fig_int = int(raw_num)
                    except ValueError:
                        continue
                    if fig_int in seen:
                        continue
                    seen.add(fig_int)
                    if doc_page <= page_cutoff:
                        continue
                    caption = _clean_fig_caption(m.group(2))
                    refs.append((fig_int, f"Figure {fig_int}", caption, doc_page))
    except Exception as exc:
        st.warning(f"Figure ref scan: {exc}")

    refs.sort(key=lambda r: (r[3], r[0]))
    return refs


def _get_page_images_sorted_by_position(
    doc: "fitz.Document",
    page_obj: "fitz.Page",
    page_num_1based: int,
) -> list[dict]:
    xref_to_bbox: dict[int, fitz.Rect] = {}
    try:
        for info in page_obj.get_image_info(xrefs=True):
            xref = info.get("xref", 0)
            if xref and "bbox" in info:
                xref_to_bbox[xref] = fitz.Rect(info["bbox"])
    except Exception:
        pass

    results = []
    seen_xrefs: set[int] = set()

    for img_info in page_obj.get_images(full=True):
        xref = img_info[0]
        if xref in seen_xrefs:
            continue
        seen_xrefs.add(xref)

        try:
            raw_img = doc.extract_image(xref)
            pil_img = Image.open(io.BytesIO(raw_img["image"])).convert("RGB")
            if pil_img.width < 60 or pil_img.height < 60:
                continue
        except Exception:
            continue

        bbox = xref_to_bbox.get(xref)

        if bbox and not bbox.is_empty:
            y0 = bbox.y0
            x0 = bbox.x0
        else:
            y0 = float("inf")
            x0 = float(xref)

        results.append({
            "xref": xref,
            "pil":  pil_img,
            "bbox": bbox,
            "y0":   y0,
            "x0":   x0,
        })

    results.sort(key=lambda r: (r["y0"], r["x0"]))
    return results


def _group_images_by_figure(
    sorted_imgs: list[dict],
    page_refs: list[tuple],
    page_height: float,
    gap_threshold_ratio: float = 0.18,
) -> list[list[dict]]:
    if not sorted_imgs:
        return []

    n_imgs = len(sorted_imgs)
    n_refs = len(page_refs)

    if n_refs <= 1:
        return [sorted_imgs]

    if n_refs >= n_imgs:
        return [[img] for img in sorted_imgs]

    gaps = []
    for i in range(n_imgs - 1):
        y_curr = sorted_imgs[i]["y0"]
        y_next = sorted_imgs[i + 1]["y0"]
        gap = y_next - y_curr
        gaps.append((gap, i))

    gaps.sort(key=lambda g: g[0], reverse=True)
    split_after = sorted(g[1] for g in gaps[:n_refs - 1])

    groups = []
    start = 0
    for split_idx in split_after:
        groups.append(sorted_imgs[start:split_idx + 1])
        start = split_idx + 1
    groups.append(sorted_imgs[start:])

    return groups


def extract_from_pdf(file_bytes: bytes, page_cutoff: int = 5) -> dict:
    pages: list[ExtractedPage] = []
    figures: list[ExtractedFigure] = []
    all_tables: list[dict] = []
    raw_text_all = ""

    doc_page_map: dict[int, int] = _build_pdf_page_map(file_bytes)

    if PLUMBER_OK:
        try:
            with pdfplumber.open(io.BytesIO(file_bytes)) as pdf:
                for pn, pg in enumerate(pdf.pages, 1):
                    doc_page = doc_page_map.get(pn, pn)
                    text = pg.extract_text() or ""
                    if doc_page <= page_cutoff:
                        continue
                    ep = ExtractedPage(
                        page_num=doc_page,
                        text=text,
                        is_scanned=detect_if_scanned(text),
                    )
                    try:
                        for tbl in (pg.extract_tables() or []):
                            if tbl:
                                all_tables.append({"page": doc_page, "rows": tbl})
                                ep.tables.append(tbl)
                    except Exception:
                        pass
                    pages.append(ep)
                    raw_text_all += text + "\n"
        except Exception as e:
            st.warning(f"pdfplumber: {e}")

    global_fig_refs = _build_global_fig_refs(file_bytes, page_cutoff, doc_page_map)

    if FITZ_OK:
        try:
            doc = fitz.open(stream=file_bytes, filetype="pdf")

            for ep in pages:
                if ep.is_scanned:
                    pdf_idx = None
                    for pdf_pn, dp in doc_page_map.items():
                        if dp == ep.page_num:
                            pdf_idx = pdf_pn - 1
                            break
                    if pdf_idx is None:
                        pdf_idx = ep.page_num - 1
                    page_obj = doc[pdf_idx]
                    pix = page_obj.get_pixmap(dpi=150)
                    pil_img = Image.frombytes("RGB", [pix.width, pix.height], pix.samples)
                    ep.ocr_text = run_ocr(pil_img)

            page_heights: dict[int, float] = {}
            page_images: dict[int, list[dict]] = {}
            for pn_0, page_obj in enumerate(doc):
                pn = pn_0 + 1
                doc_page = doc_page_map.get(pn, pn)
                if doc_page <= page_cutoff:
                    continue
                page_heights[doc_page] = float(page_obj.rect.height)
                sorted_imgs = _get_page_images_sorted_by_position(doc, page_obj, pn)
                if sorted_imgs:
                    page_images[doc_page] = sorted_imgs

            doc.close()

            from collections import deque

            refs_by_page: dict[int, deque] = defaultdict(deque)
            for fig_int, fig_id, caption, ref_doc_page in global_fig_refs:
                refs_by_page[ref_doc_page].append((fig_int, fig_id, caption))

            all_known_fig_ints: set[int] = {r[0] for r in global_fig_refs}
            used_fallback_ints: set[int] = set()

            def _next_fallback_int() -> int:
                cand = max(all_known_fig_ints | used_fallback_ints, default=0) + 1
                while cand in all_known_fig_ints or cand in used_fallback_ints:
                    cand += 1
                used_fallback_ints.add(cand)
                return cand

            for doc_pg in sorted(page_images.keys()):
                imgs = page_images[doc_pg]
                page_h = page_heights.get(doc_pg, 792.0)
                page_refs_deque = refs_by_page.get(doc_pg, deque())
                page_refs_list = list(page_refs_deque)

                adjacent_refs: deque = deque()
                for adj_pn in (doc_pg - 1, doc_pg + 1):
                    for ref in list(refs_by_page.get(adj_pn, [])):
                        adjacent_refs.append(ref)

                if page_refs_list:
                    groups = _group_images_by_figure(imgs, page_refs_list, page_h)
                else:
                    groups = [imgs]

                for group in groups:
                    if page_refs_deque:
                        fig_int, fig_id, caption = page_refs_deque.popleft()
                        adjacent_refs = deque(r for r in adjacent_refs if r[0] != fig_int)
                    elif adjacent_refs:
                        fig_int, fig_id, caption = adjacent_refs.popleft()
                        for adj_pn in (doc_pg - 1, doc_pg + 1):
                            refs_by_page[adj_pn] = deque(
                                r for r in refs_by_page.get(adj_pn, deque())
                                if r[0] != fig_int
                            )
                    else:
                        fig_int = _next_fallback_int()
                        fig_id  = f"Figure {fig_int}"
                        caption = ""

                    group_pils = [entry["pil"] for entry in group]
                    if len(group_pils) == 1:
                        composite = group_pils[0]
                    else:
                        try:
                            composite = _stitch_images_horizontal(group_pils)
                        except Exception:
                            composite = group_pils[0]

                    fig = ExtractedFigure(
                        fig_id=fig_id,
                        caption=caption,
                        page_num=doc_pg,
                        image=composite,
                        img_type="",
                        image_count=len(group_pils),
                    )
                    figures.append(fig)

            def _fig_sort_key(f: ExtractedFigure) -> int:
                m = re.search(r'\d+', f.fig_id)
                return int(m.group()) if m else 0

            figures.sort(key=_fig_sort_key)

            for fig in figures:
                fig.context = build_figure_context_window(fig, pages)

        except Exception as e:
            st.warning(f"PyMuPDF: {e}")

    return {"file_type": "pdf", "pages": pages, "figures": figures,
            "tables": all_tables, "raw_text": raw_text_all}


def extract_from_docx(file_bytes: bytes) -> dict:
    if not DOCX_OK:
        return {"file_type": "docx", "pages": [], "figures": [], "tables": [],
                "raw_text": "python-docx not installed"}
    try:
        doc = _docx.Document(io.BytesIO(file_bytes))
        full_text = "\n".join(p.text for p in doc.paragraphs if p.text.strip())
        tables = []
        for tbl in doc.tables:
            rows = [[cell.text for cell in row.cells] for row in tbl.rows]
            tables.append({"page": 1, "rows": rows})
        ep = ExtractedPage(page_num=1, text=full_text)
        return {"file_type": "docx", "pages": [ep], "figures": [],
                "tables": tables, "raw_text": full_text}
    except Exception as e:
        return {"file_type": "docx", "pages": [], "figures": [], "tables": [],
                "raw_text": f"Error: {e}"}


def extract_from_dxf(file_bytes: bytes) -> dict:
    if not DXF_OK:
        return {"file_type": "dxf", "pages": [], "figures": [], "tables": [],
                "raw_text": "ezdxf not installed"}
    try:
        doc = ezdxf.read(io.StringIO(file_bytes.decode("utf-8", errors="ignore")))
        msp = doc.modelspace()
        texts = []
        for e in msp:
            if e.dxftype() in ("TEXT", "MTEXT"):
                try:
                    texts.append(getattr(e.dxf, "text", "") or "")
                except Exception:
                    pass
        raw = "\n".join(texts)
        ep = ExtractedPage(page_num=1, text=raw)
        return {"file_type": "dxf", "pages": [ep], "figures": [], "tables": [],
                "raw_text": raw}
    except Exception as e:
        return {"file_type": "dxf", "pages": [], "figures": [], "tables": [],
                "raw_text": f"Error: {e}"}


def extract_from_image(file_bytes: bytes) -> dict:
    try:
        img = Image.open(io.BytesIO(file_bytes)).convert("RGB")
        ocr_text = run_ocr(img)
        fig = ExtractedFigure(
            fig_id="Figure 1", caption="", page_num=1,
            image=img, img_type="", context=ocr_text
        )
        ep = ExtractedPage(page_num=1, text="", is_scanned=True, ocr_text=ocr_text)
        return {"file_type": "image", "pages": [ep], "figures": [fig],
                "tables": [], "raw_text": ocr_text}
    except Exception as e:
        return {"file_type": "image", "pages": [], "figures": [], "tables": [],
                "raw_text": f"Error: {e}"}


def load_document(file_bytes: bytes, filename: str, page_cutoff: int = 5) -> dict:
    ext = Path(filename).suffix.lower()
    if ext == ".pdf":
        return extract_from_pdf(file_bytes, page_cutoff)
    elif ext in (".docx", ".doc"):
        return extract_from_docx(file_bytes)
    elif ext in (".dxf", ".dwg"):
        return extract_from_dxf(file_bytes)
    elif ext in (".png", ".jpg", ".jpeg", ".bmp", ".tiff", ".webp"):
        return extract_from_image(file_bytes)
    else:
        return {"file_type": "unknown", "pages": [], "figures": [], "tables": [], "raw_text": ""}


# ══════════════════════════════════════════════════════════════════════════════
# SECTION 2 — MEP CHUNKER
# ══════════════════════════════════════════════════════════════════════════════

@dataclass
class DescriptionChunk:
    chunk_id:   str
    chunk_type: str = "description"
    chapter:    str = ""
    division:   str = ""
    system:     str = ""
    subsystem:  str = ""
    text:       str = ""
    page:       int = 0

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


_CHAPTER_RE     = re.compile(r'^Chapter\s+(\d+)\s*[:\-–]\s*Division\s+(\d+)\s*[:\-–]?\s*(.*)', re.IGNORECASE)
_DIVISION_RE    = re.compile(r'^Division\s+(\d+)\s*[-–]\s*(.+)', re.IGNORECASE)
_SECTION_RE     = re.compile(r'^(\d{1,2}\.\d{1,2})\s+(\S.*)')
_SUBSECTION_RE  = re.compile(r'^(\d{1,2}\.\d{1,2}\.\d{1,2})\s+(\S.*)')
_SECTION_COLON_RE = re.compile(r'^(\d{1,2}\.\d{1,2})\.?\s+(\S[^:]{2,60}):?\s*$')
_ACT_HDR_RE     = re.compile(r'^\s*([a-zA-Z])\s*\)\s+([A-Z][^:]{2,80})(?::\s*(.*))?$')
_NAMED_ITEM_RE  = re.compile(r'^([A-Z][A-Za-z\s\-/()]{2,60}):\s*(.*)')
_PLAIN_TITLE_RE = re.compile(r'^([A-Z][A-Za-z\s\-/()\d]{2,70})$')
_PRED_RE        = re.compile(r'^[\u2022\uf0b7•▪\-]?\s*Predecessor\s+activit(?:y|ies)\s*:?\s*$', re.IGNORECASE)
_SUCC_RE        = re.compile(r'^[\u2022\uf0b7•▪\-]?\s*Successor\s+activit(?:y|ies)\s*:?\s*$', re.IGNORECASE)
_MHR_RE         = re.compile(r'^MHr/(?:Item|meter|square|10meter|5\s*meters?)', re.IGNORECASE)
_ROLE_PAT = (r'pipe\s*fitter|plumber|fitter|welder|electrician|mechanical\s+engineer'
             r'|civil\s+engineer|supervisor|foreman|inspector|technician|assistant|helper'
             r'|labourer|laborer|mason|carpenter|rigger|engineer|manager|coordinator'
             r'|draughtsman|operator|painter|scaffolder|estimator')
_RESOURCE_RE    = re.compile(r'^(' + _ROLE_PAT + r')\s*([\d.]+|-|)\s*$', re.IGNORECASE)
_FIG_RE         = re.compile(r'^Figure\s+\d+', re.IGNORECASE)
_FIG_NUM_RE     = re.compile(r'Figure\s*(\d+)\s*:?\s*', re.IGNORECASE)
_NOISE_RE       = re.compile(r'planningengineer\.net|privileged\s+document|^page\s+\d+\s+of\s+\d+', re.IGNORECASE)
_BULLET_RE      = re.compile(r'^[\u2022\uf0b7•▪\-]\s*')
_PURE_NUM_RE    = re.compile(r'^\d[\d\s.\-/]*$')
_EST_HOURS_RE   = re.compile(r'^Estimated\s+Hours?', re.IGNORECASE)
_FIG_ROLE_RE    = re.compile(r'\b(Plumber|Electrician|Assistant|Helper|Labou?rer|Foreman|Supervisor|Pipefitter|Welder|Technician|Inspector)\b', re.IGNORECASE)
_FIG_HARD_STOP_RE = re.compile(r'\b(MHr|Estimated\s+Hours?|Predecessor\s+activit|Successor\s+activit|Planningengineer|Privileged\s+Document|Chapter\s+\d|Division\s+\d)\b', re.IGNORECASE)
_FIG_SECTION_HDR_RE = re.compile(r'^\d{1,2}\.\d{1,2}[\. ]')
_FIG_ACT_HDR_RE = re.compile(r'^[a-z]\)\s+[A-Z]')

_SENTENCE_ENDING_WORDS = {'abnormalities','drawings','usage','specifications','requirements','approval','commissioning','testing','installation','completion','standards','guidelines','procedures','applicable','necessary'}
_NOT_EQUIPMENT_FIRST   = {'figure','note','table','see','refer','including','description','general','introduction','overview','summary','and','or','the','a','an','supply','received','main','bespoke','all'}

_seen_chunk_ids: set = set()


def _strip_bullet(s: str) -> str: return _BULLET_RE.sub('', s).strip()
def _is_noise(s: str) -> bool:
    if not s or len(s) < 2: return True
    if _NOISE_RE.search(s): return True
    if _PURE_NUM_RE.match(s): return True
    return False
def _slug(t: str) -> str: return re.sub(r'\W+', '_', t.strip().lower())[:60]

def _make_id(prefix: str) -> str:
    base = _slug(prefix)
    if base not in _seen_chunk_ids:
        _seen_chunk_ids.add(base); return base
    i = 2
    while f"{base}_{i}" in _seen_chunk_ids: i += 1
    nid = f"{base}_{i}"; _seen_chunk_ids.add(nid); return nid


def _fig_clean_fragment(raw: str) -> str:
    s = raw.strip().lstrip(":").strip()
    s = re.sub(r'^(?:' + _FIG_ROLE_RE.pattern + r')\s*[\d.]*\s*', '', s, flags=re.IGNORECASE).strip()
    m = _FIG_HARD_STOP_RE.search(s)
    if m: s = s[:m.start()].strip()
    return s.rstrip(".,;:")

def _fig_is_prose_continuation(line: str) -> bool:
    s = line.strip()
    if not s: return False
    if _FIG_HARD_STOP_RE.search(s): return False
    if _FIG_ACT_HDR_RE.match(s): return False
    if _FIG_SECTION_HDR_RE.match(s): return False
    if re.match(r'^(Division|Chapter)', s, re.IGNORECASE): return False
    if re.match(r'^(?:' + _FIG_ROLE_RE.pattern + r')\s*[\d.]*\s*$', s, re.IGNORECASE): return False
    m_colon = re.search(r':\s+', s)
    if m_colon and len(s[m_colon.end():].strip().split()) > 4: return False
    return True


def extract_all_figures_from_lines(flat_lines: list[tuple[int, str]], page_cutoff: int = 5) -> dict:
    page_figs_raw: dict[int, dict[str, str]] = defaultdict(dict)
    pages_lines: dict[int, list[str]] = defaultdict(list)
    for pn, line in flat_lines:
        if pn > page_cutoff:
            pages_lines[pn].append(line)

    for pn, raw_lines in pages_lines.items():
        line_has_fig = [bool(_FIG_NUM_RE.search(l)) for l in raw_lines]
        anchors: list[tuple[int, str, str]] = []
        for li, raw in enumerate(raw_lines):
            for mi, m in enumerate(list(_FIG_NUM_RE.finditer(raw))):
                all_m = list(_FIG_NUM_RE.finditer(raw))
                cap_end = all_m[mi+1].start() if mi+1 < len(all_m) else len(raw)
                frag = _fig_clean_fragment(raw[m.end():cap_end])
                anchors.append((li, m.group(1), frag))

        for ai, (li, fig_num, frag) in enumerate(anchors):
            parts = [frag] if frag else []
            next_anchor_line = next((a[0] for a in anchors[ai+1:] if a[0] != li), len(raw_lines))
            cont_li = li + 1
            if cont_li < next_anchor_line and cont_li < len(raw_lines) and not line_has_fig[cont_li]:
                cont = raw_lines[cont_li].strip()
                if _fig_is_prose_continuation(cont):
                    cc = _fig_clean_fragment(cont)
                    if cc: parts.append(cc)
            caption = " ".join(p for p in parts if p).strip()
            fig_id = f"Figure {fig_num}"
            existing = page_figs_raw[pn].get(fig_id, "")
            if len(caption) > len(existing):
                page_figs_raw[pn][fig_id] = caption

    result: dict[int, list] = {}
    for pn in sorted(page_figs_raw):
        result[pn] = [
            {"figure_id": fid, "caption": cap}
            for fid, cap in sorted(page_figs_raw[pn].items(), key=lambda x: int(re.search(r'\d+', x[0]).group()))
        ]
    return result


def _looks_like_equipment_name(name: str) -> bool:
    words = name.lower().split()
    if not words: return False
    if words[0] in _NOT_EQUIPMENT_FIRST: return False
    if words[-1] in _SENTENCE_ENDING_WORDS: return False
    if len(words) > 6: return False
    if not name[0].isupper(): return False
    return True


def _has_mhr_table(lines):      return any(_MHR_RE.match(l.strip()) for l in lines)
def _has_pred_succ(lines):      return any(_PRED_RE.match(_strip_bullet(l.strip())) or _SUCC_RE.match(_strip_bullet(l.strip())) for l in lines)
def _has_activity_header(lines): return any(_ACT_HDR_RE.match(l.strip()) for l in lines)


def _parse_activity_block(letter, act_name, desc_inline, block_lines,
                           chapter, division, system, subsystem, workflow, workflow_intro, page):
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
        joined = []; i = 0
        while i < len(raw_lines):
            line = raw_lines[i].rstrip()
            while i + 1 < len(raw_lines):
                next_s = _strip_bullet(raw_lines[i+1].strip())
                if line and line[-1] not in '.!?:' and next_s and next_s[0].islower():
                    i += 1; line = line.rstrip() + ' ' + raw_lines[i].strip()
                else: break
            joined.append(line); i += 1
        return joined

    block_lines = _join_wrapped(block_lines)
    for raw in block_lines:
        s = _strip_bullet(raw.strip())
        if not s or _is_noise(s): continue
        if _PRED_RE.match(s):      mode = "pred"; continue
        if _SUCC_RE.match(s):      mode = "succ"; continue
        if _MHR_RE.match(s):       mode = "resource"; continue
        if _EST_HOURS_RE.match(s): continue
        if _FIG_NUM_RE.search(s):  continue
        if _RESOURCE_RE.match(s):  mode = "resource"; res_lines.append(s); continue
        if mode == "pred":       pred_lines.append(s)
        elif mode == "succ":     succ_lines.append(s)
        elif mode == "resource": res_lines.append(s)
        else:                    desc_extra.append(s)

    if desc_extra:
        extra = " ".join(desc_extra)
        chunk.description = (chunk.description + " " + extra).strip() if chunk.description else extra

    for line in pred_lines:
        t = line.strip().rstrip(".,;:")
        if t:
            (chunk.predecessor_notes if len(t.split()) > 12 or t.endswith(".") else chunk.predecessors).append(t)
    for line in succ_lines:
        t = line.strip().rstrip(".,;:")
        if t:
            (chunk.successor_notes if len(t.split()) > 12 or t.endswith(".") else chunk.successors).append(t)
    for s in res_lines:
        m = _RESOURCE_RE.match(s)
        if not m: continue
        role = m.group(1).strip().title()
        qs = (m.group(2) or "").strip()
        qty = None
        if qs and qs != "-":
            try: qty = float(qs)
            except ValueError: pass
        chunk.resources.append({"role": role, "qty": qty})
    return chunk


def _build_description_chunk(lines, chapter, division, system, subsystem, page):
    text_lines = [l.strip() for l in lines if l.strip() and not _is_noise(l.strip()) and not _FIG_RE.match(l.strip())]
    text = " ".join(text_lines).strip()
    if not text or len(text.split()) < 3: return None
    label = subsystem or system or division or chapter
    return DescriptionChunk(chunk_id=_make_id(f"desc_{label}"), chapter=chapter, division=division, system=system, subsystem=subsystem, text=text, page=page)


def _is_short_intro(lines):
    clean = [l.strip() for l in lines if l.strip() and not _is_noise(l.strip()) and not _FIG_RE.match(l.strip())]
    if len(clean) > 4: return False
    combined = " ".join(clean).lower()
    return not re.search(r'predecessor|successor|mhr|estimated\s+hours', combined, re.IGNORECASE)


def _extract_workflow_title(lines):
    for i, line in enumerate(lines):
        s = line.strip()
        if not s or _is_noise(s) or _FIG_RE.match(s): continue
        s_clean = s.rstrip(":").strip()
        if (re.match(r'^[A-Z][A-Za-z\s\-/()+]{3,70}$', s_clean)
                and not _SECTION_RE.match(s_clean) and not _SUBSECTION_RE.match(s_clean)
                and not _CHAPTER_RE.match(s_clean) and not _DIVISION_RE.match(s_clean)
                and len(s_clean.split()) <= 10):
            return s_clean, lines[:i] + lines[i+1:]
    return "", lines


def _block_has_named_item_boundaries(lines):
    def _next_n_have_workflow(idx, n=12):
        window = lines[idx+1:idx+1+n]
        return _has_mhr_table(window) or _has_pred_succ(window)
    for i, raw in enumerate(lines):
        s = raw.strip()
        if not s or _is_noise(s) or _FIG_RE.match(s): continue
        m = _NAMED_ITEM_RE.match(s)
        if m and _looks_like_equipment_name(m.group(1)): return True
        m2 = _PLAIN_TITLE_RE.match(s)
        if (m2 and _looks_like_equipment_name(s)
                and not _MHR_RE.match(s) and not _RESOURCE_RE.match(s)
                and not _EST_HOURS_RE.match(s) and not _SECTION_RE.match(s)
                and not _SUBSECTION_RE.match(s) and not _ACT_HDR_RE.match(s)
                and _next_n_have_workflow(i)): return True
    return False


def _split_pending_into_named_items(lines, chapter, division, system, subsystem, workflow, page):
    chunks = []; current_name = current_desc = ""; current_block = []
    def _flush():
        if not current_name: return
        c = _parse_activity_block("", current_name, current_desc, current_block, chapter, division, system, subsystem, workflow, "", page)
        chunks.append(c)
    def _nxt(idx, n=12):
        w = lines[idx+1:idx+1+n]
        return _has_mhr_table(w) or _has_pred_succ(w)
    for i, raw in enumerate(lines):
        s = raw.strip()
        if not s or _is_noise(s) or _FIG_RE.match(s): continue
        m = _NAMED_ITEM_RE.match(s)
        if m and _looks_like_equipment_name(m.group(1)):
            _flush(); current_name = m.group(1).strip(); current_desc = (m.group(2) or "").strip(); current_block = []; continue
        m2 = _PLAIN_TITLE_RE.match(s)
        if (m2 and _looks_like_equipment_name(s)
                and not _MHR_RE.match(s) and not _RESOURCE_RE.match(s)
                and not _EST_HOURS_RE.match(s) and not _SECTION_RE.match(s)
                and not _SUBSECTION_RE.match(s) and not _CHAPTER_RE.match(s)
                and not _DIVISION_RE.match(s) and not _ACT_HDR_RE.match(s)
                and _nxt(i)):
            _flush(); current_name = s.rstrip(":").strip(); current_desc = ""; current_block = []; continue
        if current_name: current_block.append(raw)
    _flush()
    return chunks


def _flush_pending_as_direct_activity(pending_lines, chapter, division, system, subsystem, workflow, page, act_chunks):
    if _block_has_named_item_boundaries(pending_lines):
        items = _split_pending_into_named_items(pending_lines, chapter, division, system, subsystem, workflow or re.sub(r'^\d[\d.]*\s*', '', system).strip(), page)
        if items: act_chunks.extend(items); return
    act_name = re.sub(r'^\d[\d.]*\s*', '', subsystem).strip() or re.sub(r'^\d[\d.]*\s*', '', system).strip() or workflow or "Unknown Activity"
    desc_lines, meta_lines = [], []
    in_meta = False
    for raw in pending_lines:
        s = _strip_bullet(raw.strip())
        if not s or _is_noise(s) or _FIG_RE.match(s): continue
        if _PRED_RE.match(s) or _SUCC_RE.match(s) or _MHR_RE.match(s) or _EST_HOURS_RE.match(s): in_meta = True
        (meta_lines if in_meta else desc_lines).append(raw)
    desc_text = " ".join(l.strip() for l in desc_lines if l.strip() and not _is_noise(l.strip()) and not _FIG_RE.match(l.strip())).strip()
    chunk = _parse_activity_block("", act_name, desc_text, meta_lines, chapter, division, system, subsystem, workflow or act_name, "", page)
    act_chunks.append(chunk)


def chunk_lines(flat_lines: list[tuple[int, str]], page_cutoff: int = 5) -> tuple[list, list]:
    global _seen_chunk_ids
    _seen_chunk_ids = set()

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
        if not pending_lines: return
        chunk = _build_description_chunk(pending_lines, cur_chapter, cur_division, cur_system, cur_subsystem, pending_page or cur_page)
        if chunk: desc_chunks.append(chunk)

    def _flush_current_activity():
        nonlocal cur_act_letter, cur_act_name, cur_act_inline, cur_act_block, cur_act_page, is_first_activity
        if cur_act_letter is None: return
        wf_intro = cur_workflow_intro if is_first_activity else ""
        chunk = _parse_activity_block(cur_act_letter, cur_act_name, cur_act_inline, cur_act_block, cur_chapter, cur_division, cur_system, cur_subsystem, cur_workflow, wf_intro, cur_act_page)
        act_chunks.append(chunk)
        cur_act_letter = None; cur_act_name = cur_act_inline = ""; cur_act_block = []; is_first_activity = False

    def _flush_pending_as_workflow_context():
        nonlocal cur_workflow, cur_workflow_intro, is_first_activity
        title, remaining = _extract_workflow_title(pending_lines)
        intro_parts = [l.strip() for l in remaining if l.strip() and not _is_noise(l.strip()) and not _FIG_RE.match(l.strip())]
        intro = " ".join(intro_parts).strip()
        cur_workflow = title or re.sub(r'^\d[\d.]*\s*', '', cur_subsystem).strip() or re.sub(r'^\d[\d.]*\s*', '', cur_system).strip()
        cur_workflow_intro = intro if _is_short_intro(remaining) else ""
        is_first_activity = True

    def _flush_pending_smart():
        if not pending_lines: return
        has_act  = _has_activity_header(pending_lines)
        has_meta = _has_pred_succ(pending_lines) or _has_mhr_table(pending_lines)
        if has_act: _flush_pending_as_workflow_context()
        elif has_meta: _flush_pending_as_direct_activity(pending_lines, cur_chapter, cur_division, cur_system, cur_subsystem, cur_workflow, pending_page or cur_page, act_chunks)
        else: _flush_pending_as_description()

    def _start_new_section(new_system, new_subsystem, page):
        nonlocal cur_system, cur_subsystem, cur_workflow, cur_workflow_intro, is_first_activity, pending_lines, pending_page
        _flush_current_activity()
        if pending_lines: _flush_pending_smart(); pending_lines = []
        if new_system and new_system != cur_system: cur_system = new_system; cur_workflow = cur_workflow_intro = ""; is_first_activity = True
        elif new_system: cur_system = new_system
        if new_subsystem is not None: cur_subsystem = new_subsystem; cur_workflow_intro = ""; is_first_activity = True
        pending_page = page

    for idx, (pn, raw) in enumerate(flat_lines):
        s = raw.strip()
        if not s or _is_noise(s): continue
        cur_page = pn
        m = _CHAPTER_RE.match(s)
        if m:
            _flush_current_activity()
            if pending_lines: _flush_pending_smart(); pending_lines = []
            cur_chapter = s; cur_division = f"Division {m.group(2)} – {m.group(3).strip()}"
            cur_system = cur_subsystem = cur_workflow = cur_workflow_intro = ""; is_first_activity = True
            pending_page = pn; continue
        m = _DIVISION_RE.match(s)
        if m and not _SECTION_RE.match(s):
            _flush_current_activity()
            if pending_lines: _flush_pending_smart(); pending_lines = []
            cur_division = s; cur_system = cur_subsystem = cur_workflow = cur_workflow_intro = ""; is_first_activity = True
            pending_page = pn; continue
        m = _SUBSECTION_RE.match(s)
        if m: _start_new_section("", s, pn); pending_page = pn; continue
        m = _SECTION_RE.match(s) or _SECTION_COLON_RE.match(s)
        if m and not _SUBSECTION_RE.match(s): _start_new_section(s.rstrip(':'), "", pn); pending_page = pn; continue
        m = _ACT_HDR_RE.match(s)
        if m:
            _flush_current_activity()
            if is_first_activity and pending_lines: _flush_pending_as_workflow_context(); pending_lines = []
            elif pending_lines: _flush_pending_smart(); pending_lines = []
            cur_act_letter = m.group(1).lower(); cur_act_name = (m.group(2) or "").strip().rstrip(":")
            cur_act_inline = (m.group(3) or "").strip(); cur_act_page = pn; cur_act_block = []; continue
        if cur_act_letter is not None: cur_act_block.append(raw); continue
        pending_lines.append(raw)
        if not pending_page: pending_page = pn

    _flush_current_activity()
    if pending_lines: _flush_pending_smart()

    all_figs = extract_all_figures_from_lines(flat_lines, page_cutoff)
    for a in act_chunks: a.figures = []
    act_by_page = sorted(((a.page, a) for a in act_chunks), key=lambda x: x[0])
    already: set[tuple] = set()
    for fig_page in sorted(all_figs):
        figs = all_figs[fig_page]
        target = None
        for page, chunk in act_by_page:
            if page <= fig_page: target = chunk
            else: break
        if target is None and act_by_page: target = act_by_page[0][1]
        if target:
            for fig in figs:
                key = (fig["figure_id"], id(target))
                if key not in already: target.figures.append(fig); already.add(key)

    return desc_chunks, act_chunks


def chunk_extraction_result(extraction: dict, page_cutoff: int = 5) -> tuple[list, list]:
    flat_lines: list[tuple[int, str]] = []
    for ep in extraction.get("pages", []):
        pn = ep.page_num
        text = ep.ocr_text if ep.is_scanned else ep.text
        for line in (text or "").split("\n"):
            flat_lines.append((pn, line))
    return chunk_lines(flat_lines, page_cutoff)


# ══════════════════════════════════════════════════════════════════════════════
# SECTION 3 — ENTITY EXTRACTION (LLM)
# ══════════════════════════════════════════════════════════════════════════════

ENTITY_SYSTEM_PROMPT = """\
You are an Open Information Extraction engine for MEP (Mechanical, Electrical,
Plumbing) engineering and construction documents.

PRIMARY OBJECTIVE:
Extract EVERY meaningful entity explicitly supported by the text.
HIGH RECALL is the top priority. Do NOT skip entities because they seem
repetitive or minor.

ENTITY TYPES:
DEVICE, SYSTEM, COMPONENT, ACTIVITY, FUNCTION, CONCEPT, ATTRIBUTE, ENERGY,
LOCATION, MATERIAL, ACTOR, OUTCOME, STANDARD, MEASUREMENT, PARAMETER, PROCESS,
SIGNAL, CONTROL, PIPE, CABLE, EQUIPMENT, SPACE, ZONE, RISK, TEST, SPECIFICATION, CONNECTION

SOURCE FIELD (MANDATORY):
Every entity MUST include a source field:
  "description" | "predecessors" | "successors" | "resources" | "figures"
  | "system" | "subsystem" | "workflow" | "metadata"

EXTRACTION RULES:
1. Extract ALL meaningful noun phrases with original engineering wording.
2. Merge semantic duplicates — keep the most complete form.
3. Extract entities from ALL chunk fields, not just description.
4. If uncertain about type, still extract — mark confidence 0.65.

CONFIDENCE: 0.90-1.00 explicit | 0.75-0.89 strong | 0.60-0.74 possible | below 0.60 skip

Return ONLY valid JSON. No markdown. No preamble.
{
  "entities": [
    {
      "id": "e1",
      "entity": "Pressure Relief Valve",
      "type": "DEVICE",
      "source": "description",
      "confidence": 0.97,
      "evidence": "exact phrase from chunk text"
    }
  ]
}
"""

RELATION_SYSTEM_PROMPT = """\
You are a Relation Extraction engine for MEP engineering documents.
Given the entity list and chunk text, extract RELATIONS between entities.

RELATION TYPES (use ONLY these predicates):
predecessor_of | successor_of | has_resource | connects_to | located_at
| measured_as | is_part_of | references | same_as | requires | produces

Return ONLY valid JSON:
{
  "relations": [
    {
      "id": "r1",
      "subject_id": "e1",
      "predicate": "predecessor_of",
      "object_id": "e2",
      "confidence": 0.92,
      "evidence": "brief text evidence"
    }
  ]
}
"""


def chunk_to_text(chunk) -> str:
    lines = [
        f"CHAPTER: {chunk.chapter}", f"DIVISION: {chunk.division}",
        f"SYSTEM: {chunk.system}", f"SUBSYSTEM: {chunk.subsystem}",
        f"CHUNK_TYPE: {chunk.chunk_type.upper()}", f"PAGE: {chunk.page}", "",
    ]
    if chunk.chunk_type == "description":
        lines.append(f"TEXT:\n{chunk.text}")
    elif chunk.chunk_type == "activity":
        lines.append(f"WORKFLOW: {chunk.workflow}")
        if chunk.workflow_intro: lines.append(f"WORKFLOW_INTRO: {chunk.workflow_intro}")
        lines.append(f"ACTIVITY: ({chunk.activity_letter.upper()}) {chunk.activity_name}")
        if chunk.description:   lines.append(f"\nDESCRIPTION:\n{chunk.description}")
        if chunk.predecessors:
            lines.append("\nPREDECESSOR ACTIVITIES:")
            for p in chunk.predecessors: lines.append(f"  • {p}")
        if chunk.successors:
            lines.append("\nSUCCESSOR ACTIVITIES:")
            for s in chunk.successors: lines.append(f"  • {s}")
        if chunk.resources:
            lines.append("\nRESOURCES (MHr/unit):")
            for r in chunk.resources:
                qty = f"{r['qty']} MHr" if r.get("qty") is not None else "qty not specified"
                lines.append(f"  • {r['role']}: {qty}")
        if chunk.figures:
            lines.append("\nREFERENCED FIGURES:")
            for f in chunk.figures:
                cap = f.get("caption", "")
                lines.append(f"  • {f['figure_id']}" + (f": {cap}" if cap else ""))
    return "\n".join(lines)


def run_entity_extraction(chunk, llm_model: str) -> dict:
    chunk_text = chunk_to_text(chunk)
    user_prompt = f"Extract all MEP entities from the following document chunk.\n\n=== CHUNK START ===\n{chunk_text}\n=== CHUNK END ===\n\nReturn JSON only."
    raw, parsed = _openrouter_call(ENTITY_SYSTEM_PROMPT, user_prompt, llm_model)
    entities = parsed.get("entities", []) if parsed else []
    rel_user = f"CHUNK TEXT:\n{chunk_text}\n\nENTITIES:\n{json.dumps(entities, indent=2)}\n\nExtract relations. Return JSON only."
    rel_raw, rel_parsed = _openrouter_call(RELATION_SYSTEM_PROMPT, rel_user, llm_model)
    relations = rel_parsed.get("relations", []) if rel_parsed else []
    return {
        "chunk_id":      chunk.chunk_id,
        "chunk_type":    chunk.chunk_type,
        "chunk_text":    chunk_text,
        "entity_prompt": user_prompt,
        "entity_raw":    raw,
        "entity_parse_error": parsed is None,
        "entities":      entities,
        "relation_prompt": rel_user,
        "relation_raw":  rel_raw,
        "relation_parse_error": rel_parsed is None,
        "relations":     relations,
    }


# ══════════════════════════════════════════════════════════════════════════════
# SECTION 4 — VLM 5-STAGE PIPELINE
# ══════════════════════════════════════════════════════════════════════════════

VALID_IMAGE_TYPES = {
    "photo",
    "2d_cad",
    "3d_drawing",
    "diagram",
    "table",
    "mixed",
    "unknown",
}

# ─── Stage 1A — unified image-type classifier ─────────────────────────────────

_VLM_S1_UNIFIED_PROMPT = """\
You are an engineering document image classifier.

TASK: Classify this image into exactly ONE of these image_type values and explain why.

IMAGE TYPE TAXONOMY (pick exactly one):
  "photo"       — Real equipment photographs or photorealistic renders
                  Examples: sprinkler photo, escalator photo, fire pump photo
  "2d_cad"      — 2-D CAD or technical drawings (plan views, elevations, sections,
                  lift rail sections, piping sketches, floor plans with MEP overlay,
                  single-line electrical diagrams, P&ID sheets)
  "3d_drawing"  — 3-D rendered engineering views (isometric BIM models, perspective
                  pipe spools, 3-D plumbing layouts, platform lift renders,
                  Revit/Navisworks 3-D viewports)
  "diagram"     — Flow diagrams / schematic diagrams with no true CAD geometry
                  (gas suppression flow chart, process schematics, block diagrams,
                  ladder logic, swimming-lane workflows)
  "table"       — Primarily a data table (manpower/hour tables, bill-of-materials,
                  schedules, comparison grids) — minimal or no drawing content
  "mixed"       — Mixed text + image pages that combine paragraphs, tables AND
                  small embedded drawings (most multi-content PDF pages fall here)
  "unknown"     — Truly cannot be determined after careful inspection

CLASSIFICATION RULES:
1. If it shows real-world photography → "photo"
2. If it is a flat orthographic CAD drawing with dimension lines, title block,
   engineering symbols → "2d_cad"
3. If it has 3-D depth, shading, BIM colour-coding, isometric projection → "3d_drawing"
4. If it is a schematic/flow diagram with boxes, arrows, process symbols but
   no true CAD geometry → "diagram"
5. If the dominant content is a data table → "table"
6. If the page mixes substantial text paragraphs with small drawings/tables → "mixed"
7. Last resort → "unknown"

Also classify whether it is CAD (true for "2d_cad" or "3d_drawing", false otherwise).

Respond with ONLY compact minified JSON — no markdown, no explanation:
{"image_type":"photo","is_cad":false,"confidence":0.92,"reason":"one concise line explaining the classification"}
"""

# ─── Stage 1B — discipline ────────────────────────────────────────────────────

_VLM_S1C_UNIVERSAL_PROMPT = """\
You are an MEP engineering discipline classifier.
This image has been pre-classified as: {image_type}

Identify the PRIMARY engineering discipline visible in this image.
Apply to ALL image types — photo, diagram, table, drawing, or mixed.

Pick exactly one discipline:
  Mechanical | Electrical | Plumbing | Piping / P&ID | HVAC |
  Fire Protection | Electronics / PCB | Civil | Structural |
  Multi-discipline | Unknown

Discipline confusion pairs:
- Duct routing, AHUs, diffusers, fans → HVAC, not Mechanical
- Pipe runs with control valves, instrument tags (FT, PT, LT) → Piping / P&ID, not Plumbing
- Water supply, drainage, sanitary lines, fixture symbols → Plumbing, not Piping / P&ID
- Single-line diagrams, bus bars, breakers, kVA/kV tags → Electrical, not Mechanical
- Sprinkler heads, fire mains, suppression systems → Fire Protection, not Plumbing
- PCB traces and component footprints → Electronics / PCB, not Electrical
- Manpower/resource tables with mixed trades → Multi-discipline
- Pages covering multiple systems equally → Multi-discipline

Reply with ONLY minified JSON, no markdown:
{"discipline":"HVAC","discipline_confidence":0.88,"observed_indicators":["indicator1","indicator2","indicator3"],"reason":"brief reason"}
"""

# ─── Stage 2 — inventory extraction ──────────────────────────────────────────

_VLM_S2_PROMPT_TMPL = """\
You are an MEP engineering image analyst. You have already determined:
{stage1_summary}

Now examine the image carefully and extract a complete flat inventory of EVERYTHING visible.

The image type is: {image_type}
Adapt your extraction to the image type:
  - photo       → identify equipment, labels, tags, surroundings, condition notes
  - 2d_cad      → identify drawing components, symbols, annotations, dimensions, title block
  - 3d_drawing  → identify 3D components, system routing, connections, colour-coding, annotations
  - diagram     → identify process nodes, flow arrows, labels, decision points, flow paths
  - table       → identify column headers, row labels, data values, units, totals
  - mixed       → identify all text sections, embedded drawings, tables, and figures

Return ONLY valid compact JSON with these two top-level keys:

"regions": list of named areas visible in the image
  Each region: {{"region_id":"r1","label":"Main Pipe Run","bbox":[x,y,w,h]}}

"inventory": every visible item — components, connections, annotations,
  dimensions, flow_indicators, legend_items, table_cells, text_blocks.
  Each item:
  {{
    "item_id": "i1",
    "raw_label": "exact text or short visual description",
    "visual_type": "component|connection|annotation|dimension|flow_indicator|legend_item|table_cell|text_block|flow_path",
    "region_id": "r1",
    "bbox": [x,y,w,h],
    "connected_to_labels": ["raw_label of item A", "raw_label of item B"]
  }}

Rules:
- No entity types, no relation types, no KG concepts yet — just grounded observations
- Include EVERY visible item regardless of size
- connected_to_labels uses raw_label strings (not item_ids)
- bbox is [x, y, width, height] in pixels, best estimate, [0,0,0,0] if unknown
- Return ONLY JSON, no markdown, no explanation
"""

# ─── Stage 3 — KG construction + Feature Extraction (IMPROVED + enhanced) ────
# Changes from original:
#   1. Full 4-step reasoning structure
#   2. Connection discovery is the PRIMARY focus (50% of effort)
#   3. Visible vs Inferred distinction
#   4. Engineering role vocabulary
#   5. Controlled vocabulary of relation types
#   6. Mandatory confidence + evidence per edge
#   NEW (from File 2 Stage 1C):
#   7. Feature extraction block added: components, connections, flow_path,
#      annotations, flow_indicators, legend_type

_VLM_S3_PROMPT_TMPL = """\
You are an MEP knowledge graph builder. You have:

Stage 1 result: {stage1_summary}
Stage 2 inventory ({item_count} items): {stage2_summary}

You are processing a {image_type} image.

Your goal is NOT to build a graph directly.
Your goal is to UNDERSTAND the engineering meaning of what is shown,
then express that understanding as nodes, edges, AND a feature summary.

Work through the 4-step reasoning process below for EVERY inventory item.

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
STEP 1 — ENTITY CLASSIFICATION
Assign each inventory item a broad semantic category first:
  Equipment, Valve, Sensor, Controller, Actuator, Pipe, Duct,
  Fitting, Panel, Instrument, Annotation, Label, LegendSymbol,
  FlowIndicator, DataCell, TextBlock

Then refine to a precise entity_type based on image_type:

For "photo":      PhysicalEquipment, EquipmentTag, SurroundingStructure
For "2d_cad":     CentrifugalPump, GateValve, CheckValve, BallValve,
                  ButterflyValve, ControlValve, SafetyValve, ReliefValve,
                  PressureGauge, FlowMeter, Sensor, Transmitter, Controller,
                  Pipe, Duct, Elbow, Tee, Reducer, Flange, Tank,
                  PressureVessel, HeatExchanger, JunctionBox, Panel,
                  Motor, AirHandlingUnit, Diffuser, Damper, FlowArrow,
                  Annotation, Label, LegendSymbol, DimensionNote
For "3d_drawing": MEPSystem, PipeRun3D, DuctRun, Equipment3D
For "diagram":    ProcessNode, FlowPath, DecisionGate, SubSystem, Annotation
For "table":      TableHeader, DataRow, DataCell, Unit, TotalRow
For "mixed":      any of the above matching the content item

STEP 2 — ENTITY ROLE DETECTION
For each entity, identify its functional ROLE in the system:
  Signal Source     — detectors, sensors, transmitters that originate signals
  Controller        — panels, PLCs, releasing boards that process and command
  Actuator          — solenoid valves, motorised valves, relays that respond to control
  End Device        — sprinklers, bells, nozzles, diffusers that perform final action
  Flow Component    — pipes, valves, pumps, tanks that carry or control fluid/gas
  Power Source      — generators, UPS, transformers, supply boards
  Measurement Device — gauges, meters, instruments that measure without controlling
  Storage Device    — tanks, vessels, reservoirs that hold fluid/gas/energy
  Distribution Element — headers, manifolds, junction boxes that split/combine flows
  Structural        — supports, hangers, enclosures, frames
  Annotation        — labels, dimensions, legends, callouts

STEP 3 — CONNECTION DISCOVERY (most important step — allocate 50% of reasoning effort)

Look carefully at the image. For EACH pair of entities, ask:
  "Is there a VISIBLE physical or logical link between these two?"

Evidence of a VISIBLE connection includes:
  • A pipe run or duct segment directly joining them
  • An electrical wire or conduit between them
  • An arrow or flow path symbol pointing from one to the other
  • A shared junction, tee point, or node where both connect
  • A leader line connecting an annotation to its equipment
  • A dashed control line from a controller to an actuator

CRITICAL RULES for connection discovery:
  — Only create an edge if a VISIBLE link exists in the image
  — Do NOT create an edge just because two items appear on the same page
  — Do NOT create an edge based on engineering common sense alone
  — If no visual link is present, leave these items unconnected
  — If you are unsure whether a link exists, set confidence ≤ 0.55 and
    still include an evidence string explaining your uncertainty

List connected pairs BEFORE assigning relation types.

STEP 4 — RELATION CLASSIFICATION
For each confirmed connected pair from Step 3, choose the MOST SPECIFIC
relation type from the controlled vocabulary below.
Always prefer a specific type over CONNECTED_TO.

ALLOWED RELATION TYPES (use ONLY these):

  Physical Flow:
    FEEDS_INTO      — fluid/gas flows from A into B
    FLOWS_TO        — general flow direction A → B
    RETURNS_TO      — return line from A back to B
    BRANCHES_FROM   — branch takeoff from a main line

  Control / Signal:
    SIGNALS_TO      — sensor/detector sends signal to panel/controller
    CONTROLS        — controller activates or commands actuator/valve
    MONITORS        — instrument reads or measures a connected component

  Electrical / Power:
    POWERED_BY      — device receives electrical power from source
    SUPPLIES        — source provides power/fluid/signal to device

  Structural / Logical:
    IS_PART_OF      — component is physically part of a larger assembly
    ISOLATES        — valve isolates a section of pipe or circuit
    BYPASSES        — bypass line around a component
    MEASURED_BY     — flow/pressure/temperature measured by instrument

  Generic (use ONLY when no specific type fits):
    CONNECTED_TO    — physical connection exists but type is unclear
    REFERENCES      — annotation or label references a component
    LOCATED_AT      — component is located at a zone or space
    HAS_VALUE       — annotation provides a numeric value for a component

Decision guide:
  Sensor → Panel             use SIGNALS_TO
  Panel → Valve              use CONTROLS
  Pump → Pipe                use FEEDS_INTO
  Pipe → Sprinkler           use FLOWS_TO
  Instrument → Pipe          use MEASURED_BY
  Power board → Equipment    use POWERED_BY or SUPPLIES
  Valve in line              use ISOLATES or FEEDS_INTO
  Bypass pipe                use BYPASSES
  Annotation → Equipment     use REFERENCES or HAS_VALUE

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
STEP 5 — FEATURE EXTRACTION SUMMARY
After completing the graph, extract a concise engineering feature summary
of what is visible. Adapt to the image type.

- components: list of equipment/device names visible (e.g. ["pump", "AHU", "gate valve"])
- connections: list of connection types visible (e.g. ["pipe run", "duct junction", "electrical conduit"])
- flow_path: describe the primary flow direction or sequence if discernible
  (e.g. "inlet → pump → heat exchanger → outlet"), or "" if not applicable
- annotations: list of annotation types present
  (e.g. ["dimension lines", "tag numbers", "flow rates", "pressure ratings"])
- flow_indicators: list of flow indicator symbols seen
  (e.g. ["arrows", "FT tags", "velocity labels"])
- legend_type: describe the legend or symbol key if present, or "none"
  (e.g. "line type legend", "equipment schedule", "symbol table")

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

Return ONLY valid compact JSON:
{{
  "nodes": [
    {{
      "item_id": "i1",
      "entity_type": "GateValve",
      "subtype": "optional finer classification",
      "role": "Flow Component",
      "properties": {{"tag_number":"V-101","size":"DN100"}},
      "confidence": 0.92
    }}
  ],
  "edges": [
    {{
      "from_item_id": "i1",
      "to_item_id": "i2",
      "relation_type": "FEEDS_INTO",
      "properties": {{"flow_direction":"A_to_B","line_type":"main"}},
      "confidence": 0.88,
      "evidence": "pipe run visible connecting gate valve outlet to deluge valve inlet"
    }}
  ],
  "features": {{
    "components": ["pump", "gate valve", "pressure gauge"],
    "connections": ["pipe run", "flanged joint"],
    "flow_path": "inlet → pump → heat exchanger → outlet",
    "annotations": ["tag numbers", "flow rates"],
    "flow_indicators": ["arrows", "FT tags"],
    "legend_type": "line type legend"
  }},
  "extraction_meta": {{
    "total_nodes": 0,
    "total_edges": 0,
    "low_confidence_nodes": 0,
    "low_confidence_edges": 0,
    "skipped_items": []
  }}
}}

Output rules:
- Every item in inventory must appear as a node
- ONLY create edges for visually confirmed connections — do NOT guess
- Every edge MUST include a confidence score (0.0–1.0)
- Every edge MUST include an evidence string explaining the VISUAL evidence
- Use specific relation types FIRST — fall back to CONNECTED_TO only as last resort
- Visible connection → confidence ≥ 0.70
- Inferred connection (no visible link, engineering assumption only) → confidence ≤ 0.55
- confidence < 0.65 items still emitted but counted in low_confidence_*
- "features" block is MANDATORY — always include all six keys
- Return ONLY JSON, no markdown
"""

# ─── KG dataclasses ────────────────────────────────────────────────────────────

@dataclass
class KGNode:
    node_id:     str
    label:       str
    entity_type: str
    subtype:     str    = ""
    properties:  dict  = field(default_factory=dict)
    source:      str   = "image"
    confidence:  float = 0.0
    fig_id:      str   = ""
    page_num:    int   = 0
    division:    str   = ""
    item_id:     str   = ""


@dataclass
class KGEdge:
    edge_id:       str
    from_node_id:  str
    to_node_id:    str
    relation_type: str
    properties:    dict  = field(default_factory=dict)
    confidence:    float = 0.0
    source:        str   = "image"
    fig_id:        str   = ""
    item_id_from:  str   = ""
    item_id_to:    str   = ""


# ─── Normalisation helpers ─────────────────────────────────────────────────────

_ENTITY_TYPE_MAP: dict[str, str] = {
    "centrifugalpump": "CentrifugalPump", "pump": "CentrifugalPump",
    "submersiblepump": "SubmersiblePump", "dosingpump": "DosingPump",
    "gatevalve": "GateValve", "valve": "GateValve", "checkvalve": "CheckValve",
    "ballvalve": "BallValve", "butterflyvalve": "ButterflyValve",
    "controlvalve": "ControlValve", "safetyvalve": "SafetyValve",
    "reliefvalve": "ReliefValve", "pressurereliefvalve": "ReliefValve",
    "pressuregauge": "PressureGauge", "gauge": "PressureGauge",
    "flowmeter": "FlowMeter", "sensor": "Sensor", "transmitter": "Transmitter",
    "controller": "Controller", "indicator": "Indicator",
    "pipe": "Pipe", "duct": "Duct", "conduit": "Conduit", "hose": "Hose",
    "piperun": "Pipe", "mainline": "Pipe",
    "elbow": "Elbow", "tee": "Tee", "reducer": "Reducer", "flange": "Flange",
    "coupling": "Coupling", "union": "Union",
    "junctionbox": "JunctionBox", "panel": "Panel", "breaker": "Breaker",
    "transformer": "Transformer", "motor": "Motor",
    "ahu": "AirHandlingUnit", "airhandlingunit": "AirHandlingUnit",
    "coolingtower": "CoolingTower", "chiller": "Chiller",
    "diffuser": "Diffuser", "damper": "Damper",
    "flowannotation": "FlowArrow", "flowarrow": "FlowArrow", "arrow": "FlowArrow",
    "dimensionnote": "DimensionNote", "dimension": "DimensionNote",
    "annotation": "Annotation", "callout": "Annotation", "label": "Label",
    "legendsymbol": "LegendSymbol", "legend": "LegendSymbol",
    "tank": "Tank", "vessel": "PressureVessel", "pressurevessels": "PressureVessel",
    "heater": "Heater", "heatexchanger": "HeatExchanger",
    "physicalequipment": "PhysicalEquipment", "equipmenttag": "EquipmentTag",
    "surroundingstructure": "SurroundingStructure",
    "mepsystem": "MEPSystem", "piperun3d": "PipeRun3D", "ductrun": "DuctRun",
    "equipment3d": "Equipment3D",
    "processnode": "ProcessNode", "flowpath": "FlowPath",
    "decisiongate": "DecisionGate", "subsystem": "SubSystem",
    "tableheader": "TableHeader", "datarow": "DataRow",
    "datacell": "DataCell", "unit": "Unit", "totalrow": "TotalRow",
    "textblock": "TextBlock",
    "component": "Component", "equipment": "Equipment", "device": "Device",
}

_PREDICATE_MAP: dict[str, str] = {
    "connected_to": "CONNECTED_TO", "connects_to": "CONNECTED_TO",
    "feeds_into": "FEEDS_INTO", "feeds": "FEEDS_INTO",
    "controls": "CONTROLS", "controlled_by": "CONTROLS",
    "measured_by": "MEASURED_BY", "measures": "MEASURED_BY",
    "branches_from": "BRANCHES_FROM", "branch": "BRANCHES_FROM",
    "returns_to": "RETURNS_TO", "return": "RETURNS_TO",
    "bypasses": "BYPASSES", "bypass": "BYPASSES",
    "isolates": "ISOLATES", "isolated_by": "ISOLATES",
    "is_part_of": "IS_PART_OF", "part_of": "IS_PART_OF",
    "located_at": "LOCATED_AT", "at": "LOCATED_AT",
    "references": "REFERENCES",
    "flows_to": "FLOWS_TO", "flow_to": "FLOWS_TO",
    "has_value": "HAS_VALUE",
    "signals_to": "SIGNALS_TO", "signal_to": "SIGNALS_TO",
    "supplies": "SUPPLIES", "supply": "SUPPLIES",
    "monitors": "MONITORS", "monitored_by": "MONITORS",
    "powered_by": "POWERED_BY", "powers": "POWERED_BY",
}

_VALID_PREDICATES = {
    "CONNECTED_TO", "FEEDS_INTO", "CONTROLS", "MEASURED_BY",
    "BRANCHES_FROM", "RETURNS_TO", "BYPASSES", "ISOLATES",
    "IS_PART_OF", "LOCATED_AT", "REFERENCES", "FLOWS_TO", "HAS_VALUE",
    "SIGNALS_TO", "SUPPLIES", "MONITORS", "POWERED_BY",
}


def _normalise_type(raw: str) -> str:
    key = re.sub(r'[\s_\-/]+', '', (raw or "").lower())
    return _ENTITY_TYPE_MAP.get(key, raw if raw else "Component")


def _normalise_predicate(raw: str) -> str:
    key = (raw or "").strip().lower()
    mapped = _PREDICATE_MAP.get(key, raw.upper() if raw else "CONNECTED_TO")
    return mapped if mapped in _VALID_PREDICATES else "CONNECTED_TO"


def _build_node_id(division: str, page_num: int, label: str) -> str:
    div_slug   = _slug(division or "unknown")
    label_slug = _slug(label or "unknown")
    return f"img::{div_slug}::p{page_num}::{label_slug}"


def _build_edge_id(from_node_id: str, predicate: str, to_node_id: str) -> str:
    return f"{from_node_id}--{predicate}--{to_node_id}"


def emit_node(
    item_id: str,
    raw_label: str,
    raw_entity_type: str,
    subtype: str,
    properties: dict,
    confidence: float,
    division: str,
    page_num: int,
    fig_id: str,
) -> KGNode:
    norm_type = _normalise_type(raw_entity_type)
    node_id   = _build_node_id(division, page_num, raw_label)
    return KGNode(
        node_id=node_id,
        label=raw_label,
        entity_type=norm_type,
        subtype=subtype or "",
        properties=properties or {},
        confidence=float(confidence),
        fig_id=fig_id,
        page_num=page_num,
        division=division,
        item_id=item_id,
    )


def emit_edge(
    from_item_id: str,
    to_item_id: str,
    raw_relation_type: str,
    properties: dict,
    confidence: float,
    item_id_to_node: dict[str, KGNode],
    fig_id: str,
    skipped_edges: list,
) -> Optional[KGEdge]:
    from_node = item_id_to_node.get(from_item_id)
    to_node   = item_id_to_node.get(to_item_id)

    if from_node is None or to_node is None:
        skipped_edges.append({
            "from_item_id": from_item_id,
            "to_item_id":   to_item_id,
            "reason":       f"item_id not resolved — from={'found' if from_node else 'MISSING'}, to={'found' if to_node else 'MISSING'}",
        })
        return None

    predicate = _normalise_predicate(raw_relation_type)
    edge_id   = _build_edge_id(from_node.node_id, predicate, to_node.node_id)

    return KGEdge(
        edge_id=edge_id,
        from_node_id=from_node.node_id,
        to_node_id=to_node.node_id,
        relation_type=predicate,
        properties=properties or {},
        confidence=float(confidence),
        fig_id=fig_id,
        item_id_from=from_item_id,
        item_id_to=to_item_id,
    )


# ─── Main VLM extraction function ─────────────────────────────────────────────

CONFIDENCE_THRESHOLD = 0.70


def run_vlm_extraction(
    fig: ExtractedFigure,
    division: str,
    vlm_model: str,
    pages: list = None,
    confidence_threshold: float = CONFIDENCE_THRESHOLD,
) -> dict:
    """
    5-stage VLM pipeline:
      P2  — Colour normalisation + CLAHE
      S1  — Image only → image_type + is_cad + discipline (all types)
      S2  — Image + S1 JSON → regions + inventory
      S3  — Image + S1 + S2 JSON → nodes + edges + features + extraction_meta
              (4-step reasoning + connection discovery primary focus +
               visible vs inferred + controlled relation vocab +
               mandatory confidence+evidence per edge +
               NEW: feature extraction: components/connections/flow_path/
               annotations/flow_indicators/legend_type)
      S4  — Normalisation
      S5  — KG Emission
    """
    stage_trace: list[dict] = []

    def _record(stage_id: str, stage_name: str, t0: float,
                status: str, summary: str, data: dict):
        stage_trace.append({
            "stage_id":   stage_id,
            "stage_name": stage_name,
            "ms":         round((time.time() - t0) * 1000, 1),
            "status":     status,
            "summary":    summary,
            "data":       data,
        })

    if fig.image is None:
        return {
            "fig_id": fig.fig_id, "error": "No image available",
            "entities": [], "relations": [],
            "_kg_nodes": [], "_kg_edges": [],
            "stage1": {}, "stage2": {}, "stage3": {},
            "features": {},
            "stage_trace": stage_trace,
        }

    # ── P2: Colour normalisation + CLAHE ──────────────────────────────────────
    t0 = time.time()
    try:
        bundle = preprocess_colour_and_contrast(fig.image)
        p2_status  = "ok"
        p2_summary = (
            f"Converted to RGB + enhanced grayscale · "
            f"method={bundle.method} · "
            f"size={bundle.colour_image.width}×{bundle.colour_image.height}px"
        )
    except Exception as ex:
        colour_img = fig.image.convert("RGB")
        bundle = ColourBundle(
            colour_image=colour_img,
            gray_image=colour_img.convert("L"),
            original_size=fig.image.size,
            method="fallback (error)",
        )
        p2_status  = "warn"
        p2_summary = f"Fallback to raw image — error: {ex}"

    _record("P2", "Colour Normalisation + CLAHE Contrast Enhancement", t0, p2_status, p2_summary, {
        "original_size":  bundle.original_size,
        "processed_size": bundle.colour_image.size,
        "method":         bundle.method,
        "cv2_available":  CV2_OK,
    })

    img_b64     = _pil_to_base64(bundle.colour_image)
    img_content = {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{img_b64}"}}
    img_count   = getattr(fig, "image_count", 1)

    composite_hint = ""
    if img_count > 1:
        composite_hint = (
            f"\nNOTE: This is a stitched composite of {img_count} sub-images — "
            f"analyse all panels."
        )

    # ── S1A: Image type classification ────────────────────────────────────────
    t_s1 = time.time()

    s1a_raw = s1b_raw = ""
    s1a_parsed = s1b_parsed = None
    s1_error = ""

    image_type   = "unknown"
    is_cad       = False
    is_cad_conf  = 0.0
    s1_notes     = ""

    discipline       = "Unknown"
    disc_conf        = 0.0
    disc_indicators: list = []

    try:
        s1a_raw, s1a_parsed = _openrouter_call(
            "You are a precise engineering image classifier. Return ONLY minified JSON.",
            [{"type": "text", "text": _VLM_S1_UNIFIED_PROMPT + composite_hint}, img_content],
            vlm_model,
        )
        if s1a_parsed:
            raw_type   = s1a_parsed.get("image_type", "unknown").lower().strip()
            image_type = raw_type if raw_type in VALID_IMAGE_TYPES else "unknown"
            is_cad     = bool(s1a_parsed.get("is_cad", image_type in ("2d_cad", "3d_drawing")))
            is_cad_conf = float(s1a_parsed.get("confidence", 0.0))
            s1_notes   = s1a_parsed.get("reason", "")
    except Exception as ex:
        s1_error = f"S1A failed: {ex}"

    _VALID_DISCIPLINES = {
        "Mechanical", "Electrical", "Plumbing", "Piping / P&ID",
        "HVAC", "Fire Protection", "Electronics / PCB",
        "Civil", "Structural", "Multi-discipline", "Unknown",
    }

    disc_prompt = _VLM_S1C_UNIVERSAL_PROMPT.replace("{image_type}", image_type)
    try:
        s1b_raw, s1b_parsed = _openrouter_call(
            "You are an MEP discipline classifier. Return ONLY minified JSON.",
            [{"type": "text", "text": disc_prompt}, img_content],
            vlm_model,
        )
        if s1b_parsed:
            raw_disc    = s1b_parsed.get("discipline", "Unknown")
            discipline  = raw_disc if raw_disc in _VALID_DISCIPLINES else "Unknown"
            disc_conf   = float(s1b_parsed.get("discipline_confidence", 0.0))
            disc_indicators = s1b_parsed.get("observed_indicators", [])
            if s1b_parsed.get("reason"):
                s1_notes += f" | discipline: {s1b_parsed['reason']}"
    except Exception as ex:
        s1_error += f" S1B (discipline) failed: {ex}"

    stage1_result = {
        "image_type":      image_type,
        "is_cad":          is_cad,
        "is_cad_conf":     is_cad_conf,
        "discipline":      discipline,
        "disc_conf":       disc_conf,
        "disc_indicators": disc_indicators,
        "confidence":      is_cad_conf,
        "notes":           s1_notes.strip(" |"),
        "sub_image_count": img_count,
    }

    fig.img_type = image_type

    s1_ok     = s1a_parsed is not None
    s1_status = "ok" if s1_ok and not s1_error else ("warn" if s1_ok else "error")
    s1_summary = (
        f"image_type={image_type} · "
        f"is_cad={is_cad} ({is_cad_conf:.0%}) · "
        f"discipline={discipline} ({disc_conf:.0%})"
        + (f" · ⚠ {s1_error}" if s1_error else "")
    )

    _record("S1", "Image Classification — image_type · is_cad · discipline (image only, ALL types)", t_s1,
            s1_status, s1_summary, {
                "stage1_result":    stage1_result,
                "s1a_prompt":       _VLM_S1_UNIFIED_PROMPT,
                "s1a_raw":          s1a_raw,
                "s1a_parsed":       s1a_parsed,
                "s1b_prompt":       disc_prompt,
                "s1b_raw":          s1b_raw,
                "s1b_parsed":       s1b_parsed,
                "error":            s1_error,
            })

    # ── S2: Inventory extraction ───────────────────────────────────────────────
    t_s2 = time.time()
    s2_raw = ""
    s2_parsed = None
    regions: list = []
    inventory: list = []
    s2_error = ""

    s1_summary_for_s2 = (
        f"image_type={image_type}, "
        f"is_cad={is_cad} (conf={is_cad_conf:.0%}), "
        f"discipline={discipline} (conf={disc_conf:.0%}), "
        f"notes={s1_notes.strip()}"
    )

    s2_prompt_text = _VLM_S2_PROMPT_TMPL.format(
        stage1_summary=s1_summary_for_s2,
        image_type=image_type,
    ) + (composite_hint if img_count > 1 else "")

    s2_user_content = [
        {"type": "text", "text": s2_prompt_text},
        {"type": "text", "text": f"\nS1_OUTPUT: {json.dumps(stage1_result, separators=(',',':'))}"},
        img_content,
    ]

    try:
        s2_raw, s2_parsed = _openrouter_call(
            "You are an MEP image inventory extractor. Return ONLY valid compact JSON.",
            s2_user_content,
            vlm_model,
        )
        if s2_parsed:
            regions   = s2_parsed.get("regions", [])
            inventory = s2_parsed.get("inventory", [])
            s2_status  = "ok"
            s2_summary = f"{len(regions)} regions · {len(inventory)} inventory items"
        else:
            s2_status  = "warn"
            s2_summary = "JSON parse failed"
    except Exception as ex:
        s2_error   = str(ex)
        s2_status  = "error"
        s2_summary = f"S2 failed: {s2_error}"

    _record("S2", "Inventory Extraction — regions + flat item list (image + S1 JSON)", t_s2,
            s2_status, s2_summary, {
                "prompt":    s2_prompt_text,
                "raw":       s2_raw,
                "parsed_ok": s2_parsed is not None,
                "regions":   regions,
                "inventory": inventory,
                "error":     s2_error,
            })

    # ── S3: KG Construction + Feature Extraction ───────────────────────────────
    t_s3 = time.time()
    s3_raw = ""
    s3_parsed = None
    raw_nodes: list = []
    raw_edges: list = []
    # NEW: feature extraction result from S3
    raw_features: dict = {}
    extraction_meta: dict = {}
    s3_error = ""

    s2_summary_text = json.dumps({"regions": regions, "inventory": inventory}, separators=(',', ':'))
    s3_prompt_text  = _VLM_S3_PROMPT_TMPL.format(
        stage1_summary=s1_summary_for_s2,
        item_count=len(inventory),
        stage2_summary=s2_summary_text[:3000],
        image_type=image_type,
    )

    s3_user_content = [
        {"type": "text", "text": s3_prompt_text},
        {"type": "text", "text": f"\nS1_OUTPUT: {json.dumps(stage1_result, separators=(',',':'))}"},
        {"type": "text", "text": f"\nS2_OUTPUT: {s2_summary_text[:2000]}"},
        img_content,
    ]

    try:
        s3_raw, s3_parsed = _openrouter_call(
            "You are an MEP knowledge graph builder. Return ONLY valid compact JSON.",
            s3_user_content,
            vlm_model,
        )
        if s3_parsed:
            raw_nodes       = s3_parsed.get("nodes", [])
            raw_edges       = s3_parsed.get("edges", [])
            raw_features    = s3_parsed.get("features", {})
            extraction_meta = s3_parsed.get("extraction_meta", {})
            s3_status       = "ok"
            s3_summary      = (
                f"{len(raw_nodes)} nodes · {len(raw_edges)} edges · "
                f"features={list(raw_features.keys())} · "
                f"meta={extraction_meta}"
            )
        else:
            s3_status  = "warn"
            s3_summary = "JSON parse failed"
    except Exception as ex:
        s3_error   = str(ex)
        s3_status  = "error"
        s3_summary = f"S3 failed: {s3_error}"

    _record("S3", "KG Construction + Feature Extraction — 4-step reasoning · connection discovery (primary) · visible vs inferred · controlled relation vocab · components/connections/flow_path/annotations/flow_indicators/legend_type", t_s3,
            s3_status, s3_summary, {
                "prompt":          s3_prompt_text,
                "raw":             s3_raw,
                "parsed_ok":       s3_parsed is not None,
                "raw_nodes":       raw_nodes,
                "raw_edges":       raw_edges,
                "features":        raw_features,
                "extraction_meta": extraction_meta,
                "error":           s3_error,
            })

    # ── S4: Normalisation ──────────────────────────────────────────────────────
    t_s4 = time.time()
    kg_nodes:       list[KGNode] = []
    kg_edges:       list[KGEdge] = []
    low_conf_nodes: list[KGNode] = []
    low_conf_edges: list[KGEdge] = []
    skipped_edges:  list[dict]  = []
    type_remaps:    list[str]   = []
    pred_remaps:    list[str]   = []

    item_label_map: dict[str, str] = {
        item.get("item_id", ""): item.get("raw_label", "")
        for item in inventory
        if item.get("item_id")
    }

    item_id_to_node: dict[str, KGNode] = {}
    for node_raw in raw_nodes:
        iid        = node_raw.get("item_id", "")
        raw_label  = item_label_map.get(iid, iid)
        raw_type   = node_raw.get("entity_type", "Component")
        norm_type  = _normalise_type(raw_type)
        if raw_type != norm_type:
            type_remaps.append(f"{raw_label!r}: {raw_type!r} → {norm_type!r}")

        node = emit_node(
            item_id=iid,
            raw_label=raw_label or iid,
            raw_entity_type=raw_type,
            subtype=node_raw.get("subtype", ""),
            properties=node_raw.get("properties", {}),
            confidence=float(node_raw.get("confidence", 0.0)),
            division=division,
            page_num=fig.page_num,
            fig_id=fig.fig_id,
        )
        kg_nodes.append(node)
        item_id_to_node[iid] = node
        if node.confidence < confidence_threshold:
            low_conf_nodes.append(node)

    for edge_raw in raw_edges:
        from_iid  = edge_raw.get("from_item_id", "")
        to_iid    = edge_raw.get("to_item_id", "")
        raw_pred  = edge_raw.get("relation_type", "CONNECTED_TO")
        norm_pred = _normalise_predicate(raw_pred)
        if raw_pred.upper() != norm_pred:
            pred_remaps.append(f"{raw_pred!r} → {norm_pred!r}")

        edge = emit_edge(
            from_item_id=from_iid,
            to_item_id=to_iid,
            raw_relation_type=raw_pred,
            properties=edge_raw.get("properties", {}),
            confidence=float(edge_raw.get("confidence", 0.0)),
            item_id_to_node=item_id_to_node,
            fig_id=fig.fig_id,
            skipped_edges=skipped_edges,
        )
        if edge is not None:
            kg_edges.append(edge)
            if edge.confidence < confidence_threshold:
                low_conf_edges.append(edge)

    kg_meta = {
        "total_nodes":           len(kg_nodes),
        "total_edges":           len(kg_edges),
        "low_confidence_nodes":  len(low_conf_nodes),
        "low_confidence_edges":  len(low_conf_edges),
        "skipped_edges":         len(skipped_edges),
        "type_remaps":           len(type_remaps),
        "pred_remaps":           len(pred_remaps),
    }

    s4_summary = (
        f"{len(kg_nodes)} nodes · {len(kg_edges)} edges · "
        f"{len(skipped_edges)} skipped · "
        f"{len(type_remaps)} type remaps · {len(pred_remaps)} pred remaps"
    )
    _record("S4", "Normalisation — types · predicates · node_ids · edge_ids", t_s4,
            "ok", s4_summary, {
                "type_remaps":          type_remaps,
                "pred_remaps":          pred_remaps,
                "skipped_edges":        skipped_edges,
                "kg_meta":              kg_meta,
                "low_conf_node_ids":    [n.node_id for n in low_conf_nodes[:10]],
                "low_conf_edge_ids":    [e.edge_id for e in low_conf_edges[:10]],
            })

    # ── S5: KG Emission ────────────────────────────────────────────────────────
    t_s5 = time.time()
    _record("S5", "KG Emission — KGNode / KGEdge dataclasses appended to vision_data", t_s5,
            "ok",
            f"{len(kg_nodes)} KGNode · {len(kg_edges)} KGEdge emitted",
            {
                "kg_nodes":             [vars(n) for n in kg_nodes],
                "kg_edges":             [vars(e) for e in kg_edges],
                "low_confidence_nodes": [vars(n) for n in low_conf_nodes],
                "low_confidence_edges": [vars(e) for e in low_conf_edges],
                "skipped_edges":        skipped_edges,
                "kg_meta":              kg_meta,
                "node_id_format_note":  "img::{division}::p{page}::{label_slug}",
            })

    # ── Build flat entities/relations for legacy UI ───────────────────────────
    entities = [
        {
            "id":         node.node_id,
            "entity":     node.label,
            "type":       node.entity_type,
            "subtype":    node.subtype,
            "source":     "image",
            "confidence": node.confidence,
            "evidence":   node.item_id,
            "properties": node.properties,
        }
        for node in kg_nodes
    ]
    relations = [
        {
            "id":         edge.edge_id,
            "subject_id": edge.from_node_id,
            "predicate":  edge.relation_type,
            "object_id":  edge.to_node_id,
            "confidence": edge.confidence,
            "evidence":   str(edge.properties),
        }
        for edge in kg_edges
    ]

    return {
        "fig_id":          fig.fig_id,
        "caption":         fig.caption,
        "page_num":        fig.page_num,
        "img_type":        image_type,
        "image_count":     img_count,
        "summary":         f"{len(kg_nodes)} nodes · {len(kg_edges)} edges via 5-stage pipeline",
        "stage1":          stage1_result,
        "stage2":          {"regions": regions, "inventory": inventory},
        "stage3":          {"nodes": raw_nodes, "edges": raw_edges, "features": raw_features, "extraction_meta": extraction_meta},
        # NEW top-level features key for easy access in UI
        "features":        raw_features,
        "entities":        entities,
        "relations":       relations,
        "_kg_nodes":       [vars(n) for n in kg_nodes],
        "_kg_edges":       [vars(e) for e in kg_edges],
        "_low_conf_nodes": [vars(n) for n in low_conf_nodes],
        "_low_conf_edges": [vars(e) for e in low_conf_edges],
        "_skipped_edges":  skipped_edges,
        "_kg_meta":        kg_meta,
        "parse_error":     (s1a_parsed is None and s2_parsed is None and s3_parsed is None),
        "stage_trace":     stage_trace,
        "preprocessing": {
            "method":    bundle.method,
            "orig_size": bundle.original_size,
            "proc_size": bundle.colour_image.size,
            "cv2_ok":    CV2_OK,
        },
    }


# ══════════════════════════════════════════════════════════════════════════════
# SECTION 5 — UNIFIED KG OUTPUT
# ══════════════════════════════════════════════════════════════════════════════

def merge_kg_output(text_results: list[dict], vlm_results: list[dict]) -> dict:
    all_entities: list[dict] = []
    all_relations: list[dict] = []
    seen_entities: set[str] = set()
    seen_relations: set[str] = set()

    for r in text_results:
        for e in r.get("entities", []):
            key = f"{e.get('entity','')}|{e.get('type','')}"
            if key not in seen_entities:
                e["_source_file"] = "text"; e["_chunk_id"] = r.get("chunk_id", "")
                all_entities.append(e); seen_entities.add(key)
        for rel in r.get("relations", []):
            rkey = f"{rel.get('subject_id','')}|{rel.get('predicate','')}|{rel.get('object_id','')}"
            if rkey not in seen_relations:
                rel["_source_file"] = "text"; rel["_chunk_id"] = r.get("chunk_id", "")
                all_relations.append(rel); seen_relations.add(rkey)

    for r in vlm_results:
        for e in r.get("entities", []):
            key = f"{e.get('entity','')}|{e.get('type','')}"
            if key not in seen_entities:
                e["_source_file"] = "image"; e["_fig_id"] = r.get("fig_id", "")
                all_entities.append(e); seen_entities.add(key)
        for rel in r.get("relations", []):
            rkey = f"{rel.get('subject_id','')}|{rel.get('predicate','')}|{rel.get('object_id','')}"
            if rkey not in seen_relations:
                rel["_source_file"] = "image"; rel["_fig_id"] = r.get("fig_id", "")
                all_relations.append(rel); seen_relations.add(rkey)

    return {
        "entity_count":   len(all_entities),
        "relation_count": len(all_relations),
        "entities":       all_entities,
        "relations":      all_relations,
    }


# ══════════════════════════════════════════════════════════════════════════════
# CSS & UI HELPERS
# ══════════════════════════════════════════════════════════════════════════════

CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=JetBrains+Mono:wght@400;600&family=Outfit:wght@300;400;600;700;800&display=swap');

*, *::before, *::after { box-sizing: border-box; }
body, .stApp { background: #060912 !important; color: #c8d0e0; font-family: 'Outfit', sans-serif; }
section[data-testid="stSidebar"] { background: #0a0e1a !important; border-right: 1px solid #1a2035; }

.stTabs [data-baseweb="tab-list"] {
  background: #0a0e1a !important;
  border-bottom: 2px solid #1a2440 !important;
  gap: 2px !important; padding: 0 4px !important;
}
.stTabs [data-baseweb="tab"] {
  background: transparent !important; border: none !important;
  border-bottom: 3px solid transparent !important; color: #4a5568 !important;
  font-family: 'JetBrains Mono', monospace !important; font-size: .72rem !important;
  font-weight: 600 !important; letter-spacing: .06em !important;
  text-transform: uppercase !important; padding: 10px 18px !important;
  transition: all .2s ease !important; border-radius: 0 !important;
}
.stTabs [data-baseweb="tab"]:hover { color: #94a3b8 !important; background: #0d1225 !important; }
.stTabs [aria-selected="true"] {
  color: #00d4ff !important; border-bottom-color: #00d4ff !important; background: #060d1a !important;
}
.stTabs [data-baseweb="tab-panel"] { padding: 20px 0 !important; }
.stTabs .stTabs [data-baseweb="tab-list"] { background: #060912 !important; border-bottom: 1px solid #1a2035 !important; }
.stTabs .stTabs [data-baseweb="tab"] { font-size: .65rem !important; padding: 7px 13px !important; color: #374151 !important; }
.stTabs .stTabs [aria-selected="true"] { color: #a78bfa !important; border-bottom-color: #a78bfa !important; }

.pipe-title {
  font-family: 'JetBrains Mono', monospace; font-size: 1.35rem; font-weight: 700;
  background: linear-gradient(135deg, #00d4ff, #7c3aed, #00ff88);
  -webkit-background-clip: text; -webkit-text-fill-color: transparent;
  letter-spacing: 0.04em; margin-bottom: 2px;
}
.pipe-sub { font-size: .75rem; color: #3a4560; font-family: 'JetBrains Mono', monospace; margin-bottom: 16px; }

.tab-banner {
  display: flex; align-items: center; gap: 12px;
  background: linear-gradient(90deg, #0d1428 0%, #060912 100%);
  border: 1px solid #1e2a45; border-left: 4px solid;
  border-radius: 10px; padding: 12px 20px; margin-bottom: 20px;
}
.tab-banner-icon { font-size: 1.3rem; }
.tab-banner-title { font-size: 1rem; font-weight: 700; color: #e2e8f0; }
.tab-banner-sub { font-size: .72rem; color: #4a5568; font-family: 'JetBrains Mono', monospace; margin-top: 2px; }

.dc { background: #090e1c; border: 1px solid #1e3020; border-left: 4px solid #22c55e; border-radius: 10px; overflow: hidden; margin-bottom: 10px; }
.dc-hdr  { background: #0c1510; padding: 9px 14px; display: flex; align-items: center; gap: 10px; }
.dc-badge { font-size: .66rem; font-weight: 700; background: #22c55e18; color: #22c55e; border: 1px solid #22c55e44; border-radius: 4px; padding: 2px 8px; font-family: 'JetBrains Mono', monospace; }
.dc-title { font-size: .9rem; font-weight: 600; color: #e2e8f0; flex: 1; }
.dc-meta  { font-size: .6rem; color: #374151; font-family: 'JetBrains Mono', monospace; }
.dc-body  { font-size: .82rem; color: #94a3b8; line-height: 1.65; padding: 10px 16px; white-space: pre-wrap; word-break: break-word; }
.dc-id    { font-size: .56rem; color: #1f2a40; padding: 2px 14px 6px; font-family: 'JetBrains Mono', monospace; }

.ac { background: #090e1c; border: 1px solid #1e2d45; border-left: 4px solid #3b82f6; border-radius: 10px; overflow: hidden; margin-bottom: 10px; }
.ac-hdr  { background: #0a1120; padding: 9px 14px; display: flex; align-items: center; gap: 10px; }
.ac-badge { font-size: .66rem; font-weight: 700; background: #3b82f618; color: #60a5fa; border: 1px solid #3b82f644; border-radius: 4px; padding: 2px 8px; font-family: 'JetBrains Mono', monospace; }
.ac-title { font-size: .9rem; font-weight: 600; color: #e2e8f0; flex: 1; }
.ac-wf   { font-size: .6rem; color: #374151; font-family: 'JetBrains Mono', monospace; }
.ac-id   { font-size: .56rem; color: #1f2a40; padding: 2px 14px 6px; font-family: 'JetBrains Mono', monospace; }
.ac-sec  { border-top: 1px solid #111827; padding: 7px 14px; }
.ac-sec-lbl { font-size: .58rem; font-weight: 700; letter-spacing: .08em; text-transform: uppercase; margin-bottom: 5px; font-family: 'JetBrains Mono', monospace; }
.ac-body { font-size: .81rem; color: #94a3b8; line-height: 1.6; white-space: pre-wrap; word-break: break-word; }
.intro-banner { background: #111827; border-left: 3px solid #67e8f9; border-radius: 5px; padding: 7px 12px; margin-bottom: 8px; font-size: .79rem; color: #6b7280; line-height: 1.55; }
.intro-lbl { font-size: .58rem; font-weight: 700; color: #67e8f9; text-transform: uppercase; letter-spacing: .07em; }

.tag { display: inline-block; border-radius: 4px; padding: 2px 8px; font-size: .65rem; font-family: 'JetBrains Mono', monospace; margin: 2px; }
.tag-pred { background: #2a0d0d; border: 1px solid #ef444433; color: #f87171; }
.tag-succ { background: #0d2a12; border: 1px solid #22c55e33; color: #4ade80; }
.tag-res  { background: #2a1d0d; border: 1px solid #f59e0b33; color: #fbbf24; }
.tag-fig  { background: #1a0d2a; border: 1px solid #a855f744; color: #c084fc; }

.ent-grid { display: grid; grid-template-columns: repeat(auto-fill, minmax(240px, 1fr)); gap: 9px; margin: 10px 0 16px; }
.ent-card { background: #090e1c; border: 1px solid #1a2035; border-radius: 8px; padding: 11px 14px; }
.ent-dot  { width: 7px; height: 7px; border-radius: 50%; display: inline-block; margin-right: 6px; flex-shrink: 0; }
.ent-type { font-family: 'JetBrains Mono', monospace; font-size: .58rem; letter-spacing: .08em; text-transform: uppercase; font-weight: 700; }
.ent-name { font-size: .83rem; font-weight: 600; color: #e2e8f0; margin: 5px 0 3px; line-height: 1.3; }
.ent-meta { font-family: 'JetBrains Mono', monospace; font-size: .58rem; color: #374151; }
.ent-evid { font-size: .67rem; color: #2a3550; font-style: italic; margin-top: 3px; line-height: 1.4; }
.conf-bar { height: 2px; border-radius: 2px; margin-top: 8px; }

.rel-row  { background: #090e1c; border: 1px solid #1a2035; border-radius: 6px; padding: 8px 12px; margin: 4px 0; display: flex; align-items: center; gap: 8px; font-family: 'JetBrains Mono', monospace; font-size: .7rem; }
.rel-subj { color: #60a5fa; }
.rel-pred { color: #a78bfa; background: #1a0d2a; border: 1px solid #7c3aed33; border-radius: 4px; padding: 1px 7px; }
.rel-obj  { color: #4ade80; }
.rel-conf { color: #374151; margin-left: auto; }

.stat-row  { display: flex; gap: 7px; flex-wrap: wrap; margin: 14px 0; }
.stat-card { background: #0a0e1a; border: 1px solid #1a2035; border-radius: 8px; padding: 10px 16px; text-align: center; min-width: 80px; }
.stat-num  { font-size: 1.35rem; font-weight: 800; font-family: 'JetBrains Mono', monospace; line-height: 1; }
.stat-lbl  { font-size: .58rem; color: #374151; text-transform: uppercase; letter-spacing: .06em; margin-top: 3px; }

.code-blk  { background: #040608; border: 1px solid #1a2035; border-radius: 8px; padding: 14px; font-family: 'JetBrains Mono', monospace; font-size: .7rem; color: #6b7280; white-space: pre-wrap; word-break: break-word; line-height: 1.7; max-height: 320px; overflow-y: auto; }

.fig-card  { background: #090e1c; border: 1px solid #2d1a45; border-left: 3px solid #a855f7; border-radius: 8px; padding: 12px 16px; margin-bottom: 12px; }
.fig-hdr   { font-family: 'JetBrains Mono', monospace; font-size: .68rem; color: #c084fc; margin-bottom: 6px; }
.fig-sum   { font-size: .8rem; color: #94a3b8; margin-bottom: 8px; }

.callout-info { background: #090e20; border: 1px solid #1e3a5f55; border-left: 3px solid #3b82f6; border-radius: 6px; padding: 10px 16px; margin: 10px 0; font-size: .79rem; color: #60a5fa; line-height: 1.6; }
.callout-warn { background: #150e04; border: 1px solid #92400e55; border-left: 3px solid #d97706; border-radius: 6px; padding: 10px 16px; margin: 10px 0; font-size: .79rem; color: #fbbf24; line-height: 1.6; }
.callout-ok   { background: #050f09; border: 1px solid #16a34a44; border-left: 3px solid #22c55e; border-radius: 6px; padding: 10px 16px; margin: 10px 0; font-size: .79rem; color: #4ade80; line-height: 1.6; }

.src-tag { font-family: 'JetBrains Mono', monospace; font-size: .6rem; padding: 2px 9px; border-radius: 12px; background: #0d1225; border: 1px solid #1e2a45; color: #6b7280; display: inline-block; margin: 2px; }

.pipeline-wrap { border: 1px solid #1a2440; border-radius: 12px; overflow: hidden; margin: 14px 0; }
.pipeline-header { background: linear-gradient(90deg, #0d1428, #060912); border-bottom: 1px solid #1a2440; padding: 10px 18px; display: flex; align-items: center; gap: 12px; }
.pipeline-title { font-family: 'JetBrains Mono', monospace; font-size: .72rem; font-weight: 700; color: #f97316; letter-spacing: .08em; text-transform: uppercase; }
.pipeline-body { padding: 0; }

.stage-row { display: grid; grid-template-columns: 64px 1fr; border-bottom: 1px solid #111827; }
.stage-row:last-child { border-bottom: none; }
.stage-left { display: flex; flex-direction: column; align-items: center; justify-content: flex-start; padding: 14px 8px; background: #08090f; border-right: 1px solid #111827; gap: 4px; }
.stage-pill { font-family: 'JetBrains Mono', monospace; font-size: .65rem; font-weight: 700; border-radius: 5px; padding: 3px 8px; white-space: nowrap; border: 1px solid; }
.stage-ms { font-family: 'JetBrains Mono', monospace; font-size: .52rem; color: #374151; margin-top: 2px; }
.stage-right { padding: 12px 16px; }
.stage-name-row { display: flex; align-items: center; gap: 8px; margin-bottom: 5px; }
.stage-name-txt { font-size: .82rem; font-weight: 600; color: #e2e8f0; }
.stage-status-dot { width: 7px; height: 7px; border-radius: 50%; flex-shrink: 0; }
.stage-summary { font-size: .75rem; color: #6b7280; font-family: 'JetBrains Mono', monospace; margin-bottom: 6px; line-height: 1.5; }

.st-ok   { background: #052210; border-color: #22c55e44; color: #4ade80; }
.dot-ok  { background: #22c55e; }
.st-warn { background: #1a1000; border-color: #d9770644; color: #fbbf24; }
.dot-warn{ background: #d97706; }
.st-skip { background: #0f0f0f; border-color: #37415144; color: #6b7280; }
.dot-skip{ background: #374151; }
.st-err  { background: #1a0808; border-color: #ef444444; color: #f87171; }
.dot-err { background: #ef4444; }

.stage-detail { margin-top: 8px; }
.detail-sect-lbl { font-size: .56rem; font-weight: 700; letter-spacing: .08em; text-transform: uppercase; color: #374151; font-family: 'JetBrains Mono', monospace; margin-bottom: 4px; }

.s1-verdict { display: inline-flex; align-items: center; gap: 8px; border-radius: 6px; padding: 5px 12px; font-family: 'JetBrains Mono', monospace; font-size: .7rem; font-weight: 700; margin: 3px; border: 1px solid; }
.s1-photo   { background: rgba(249,115,22,0.12);  border-color: rgba(249,115,22,0.35);  color: #fb923c; }
.s1-2d_cad  { background: rgba(123,92,240,0.12);  border-color: rgba(123,92,240,0.35);  color: #a78bfa; }
.s1-3d_drawing { background: rgba(59,130,246,0.12); border-color: rgba(59,130,246,0.35); color: #60a5fa; }
.s1-diagram { background: rgba(16,185,129,0.12);  border-color: rgba(16,185,129,0.35);  color: #34d399; }
.s1-table   { background: rgba(245,158,11,0.12);  border-color: rgba(245,158,11,0.35);  color: #fbbf24; }
.s1-mixed   { background: rgba(236,72,153,0.12);  border-color: rgba(236,72,153,0.35);  color: #f472b6; }
.s1-unknown { background: rgba(107,114,128,0.12); border-color: rgba(107,114,128,0.35); color: #9ca3af; }
.s1-disc    { background: rgba(16,185,129,0.10);  border-color: rgba(16,185,129,0.30);  color: #34d399; }

.inv-item { background: #090e1c; border: 1px solid #1a2035; border-radius: 6px; padding: 5px 10px; margin: 3px; display: inline-flex; flex-direction: column; gap: 1px; font-family: 'JetBrains Mono', monospace; font-size: .62rem; }
.inv-label  { color: #e2e8f0; font-weight: 600; }
.inv-type   { color: #60a5fa; font-size: .57rem; }
.inv-region { color: #374151; font-size: .55rem; }

.norm-change { display: inline-block; background: #0f0a1e; border: 1px solid #4c1d9544; border-radius: 4px; padding: 2px 7px; margin: 2px; font-family: 'JetBrains Mono', monospace; font-size: .6rem; color: #a78bfa; }

.kg-node-card { background: #050f09; border: 1px solid #16a34a22; border-left: 2px solid #22c55e; border-radius: 5px; padding: 5px 9px; margin: 3px; display: inline-flex; flex-direction: column; gap: 1px; font-family: 'JetBrains Mono', monospace; font-size: .62rem; }
.kg-node-id    { color: #4ade80; font-size: .55rem; word-break: break-all; }
.kg-node-label { color: #e2e8f0; font-weight: 600; }
.kg-node-type  { color: #22d3ee; font-size: .57rem; }

.kg-edge-row { background: #090614; border: 1px solid #3730a333; border-radius: 5px; padding: 5px 10px; margin: 3px 0; display: flex; align-items: center; gap: 6px; font-family: 'JetBrains Mono', monospace; font-size: .62rem; }
.edge-subj { color: #818cf8; }
.edge-pred { color: #a78bfa; background: #1a0d2a; border: 1px solid #7c3aed33; border-radius: 3px; padding: 1px 5px; }
.edge-obj  { color: #6366f1; }
.edge-conf { color: #374151; margin-left: auto; }

.conf-chip { font-family: 'JetBrains Mono', monospace; font-size: .55rem; border-radius: 3px; padding: 1px 5px; border: 1px solid; display: inline-block; }
.conf-hi  { background: #052210; border-color: #22c55e44; color: #4ade80; }
.conf-mid { background: #1a1000; border-color: #d9770644; color: #fbbf24; }
.conf-lo  { background: #1a0808; border-color: #ef444444; color: #f87171; }

.skip-edge-row { background: #150a0a; border: 1px solid #7f1d1d44; border-left: 2px solid #ef4444; border-radius: 4px; padding: 5px 10px; margin: 3px 0; font-family: 'JetBrains Mono', monospace; font-size: .62rem; color: #f87171; }
.low-conf-badge { display: inline-block; background: #1a1000; border: 1px solid #d9770644; color: #fbbf24; border-radius: 4px; padding: 2px 7px; font-family: 'JetBrains Mono', monospace; font-size: .58rem; margin: 2px; }

/* ── Feature extraction grid (ported from File 2) ─────────────────────────── */
.feat-grid {
  display: grid; grid-template-columns: 1fr 1fr; gap: 8px;
  margin: 8px 0 10px;
}
.feat-cell {
  background: rgba(255,255,255,0.02);
  border: 1px solid #1a2035; border-radius: 8px; padding: 9px 11px;
}
.feat-cell-lbl {
  font-family: 'JetBrains Mono', monospace; font-size: .56rem;
  letter-spacing: .1em; color: #374151; text-transform: uppercase; margin-bottom: 5px;
}
.feat-tag {
  display: inline-block; font-family: 'JetBrains Mono', monospace; font-size: .6rem;
  padding: 2px 7px; border-radius: 99px; margin: 2px 3px 2px 0;
  background: rgba(123,92,240,0.08); border: 1px solid rgba(123,92,240,0.2); color: #a78bfa;
}
.feat-tag-none { font-family: 'JetBrains Mono', monospace; font-size: .62rem; color: #374151; font-style: italic; }
.feat-flowpath {
  font-family: 'JetBrains Mono', monospace; font-size: .7rem; color: #a78bfa;
  padding: 6px 10px; background: rgba(123,92,240,0.06);
  border: 1px solid rgba(123,92,240,0.15); border-radius: 6px; margin: 4px 0 8px;
}
.feat-legend {
  font-family: 'JetBrains Mono', monospace; font-size: .7rem; color: #6b7280;
  padding: 6px 10px; background: rgba(255,255,255,0.02);
  border: 1px solid #1a2035; border-radius: 6px; margin: 4px 0 8px;
}

.tbl-wrap { overflow-x: auto; margin: 8px 0 16px; }
.tbl-wrap table { width: 100%; border-collapse: collapse; font-family: 'JetBrains Mono', monospace; font-size: .7rem; }
.tbl-wrap th { background: #0d1225; color: #60a5fa; border: 1px solid #1e2a45; padding: 6px 10px; text-align: left; font-weight: 700; letter-spacing: .04em; }
.tbl-wrap td { background: #090e1c; color: #94a3b8; border: 1px solid #111827; padding: 5px 10px; }
.tbl-wrap tr:hover td { background: #0d1428; }
.tbl-page-badge { display: inline-block; background: #1a0d2a; border: 1px solid #a855f744; color: #c084fc; border-radius: 4px; padding: 2px 8px; font-family: 'JetBrains Mono', monospace; font-size: .6rem; margin-bottom: 8px; }
</style>
"""

ETYPE_COLORS = {
    "CentrifugalPump": "#60a5fa", "SubmersiblePump": "#60a5fa", "DosingPump": "#60a5fa",
    "GateValve": "#22d3ee", "CheckValve": "#22d3ee", "BallValve": "#22d3ee",
    "ButterflyValve": "#22d3ee", "ControlValve": "#22d3ee", "SafetyValve": "#22d3ee", "ReliefValve": "#22d3ee",
    "PressureGauge": "#f97316", "FlowMeter": "#f97316", "Sensor": "#f97316",
    "Transmitter": "#f97316", "Controller": "#a78bfa", "Indicator": "#f97316",
    "Pipe": "#06b6d4", "Duct": "#06b6d4", "Conduit": "#06b6d4",
    "Elbow": "#22d3ee", "Tee": "#22d3ee", "Reducer": "#22d3ee",
    "JunctionBox": "#818cf8", "Panel": "#818cf8", "Breaker": "#818cf8",
    "Motor": "#60a5fa", "Transformer": "#fbbf24",
    "AirHandlingUnit": "#34d399", "CoolingTower": "#34d399", "Chiller": "#34d399",
    "Diffuser": "#34d399", "Damper": "#34d399",
    "FlowArrow": "#fb923c", "DimensionNote": "#94a3b8",
    "Annotation": "#94a3b8", "Label": "#6b7280", "LegendSymbol": "#c084fc",
    "Tank": "#fbbf24", "PressureVessel": "#fbbf24",
    "HeatExchanger": "#f472b6", "Heater": "#f472b6",
    "PhysicalEquipment": "#fb923c", "EquipmentTag": "#fbbf24", "SurroundingStructure": "#6b7280",
    "MEPSystem": "#60a5fa", "PipeRun3D": "#06b6d4", "DuctRun": "#22d3ee", "Equipment3D": "#818cf8",
    "ProcessNode": "#34d399", "FlowPath": "#22d3ee", "DecisionGate": "#f97316", "SubSystem": "#a78bfa",
    "TableHeader": "#60a5fa", "DataRow": "#94a3b8", "DataCell": "#6b7280", "Unit": "#fbbf24", "TotalRow": "#4ade80",
    "TextBlock": "#6b7280",
    "Component": "#6b7280", "Equipment": "#6b7280", "Device": "#6b7280",
    "DEVICE": "#60a5fa", "SYSTEM": "#22d3ee", "COMPONENT": "#4ade80",
    "ACTIVITY": "#a78bfa", "STANDARD": "#fbbf24", "TEST": "#fb7185",
    "MEASUREMENT": "#f97316", "MATERIAL": "#86efac", "ACTOR": "#67e8f9",
    "PIPE": "#06b6d4", "EQUIPMENT": "#818cf8", "PROCESS": "#34d399",
    "SPECIFICATION": "#fcd34d", "RISK": "#ef4444", "LOCATION": "#e879f9",
    "PARAMETER": "#fb923c", "CONTROL": "#38bdf8", "CONNECTION": "#f472b6",
    "CABLE": "#a3e635", "ZONE": "#fb923c", "SPACE": "#c084fc",
    "NOTE": "#6b7280",
}

IMAGE_TYPE_DISPLAY = {
    "photo":       ("📷", "Photo",      "s1-photo"),
    "2d_cad":      ("📐", "2D CAD",     "s1-2d_cad"),
    "3d_drawing":  ("🏗", "3D Drawing", "s1-3d_drawing"),
    "diagram":     ("🔄", "Diagram",    "s1-diagram"),
    "table":       ("📊", "Table",      "s1-table"),
    "mixed":       ("📄", "Mixed",      "s1-mixed"),
    "unknown":     ("❓", "Unknown",    "s1-unknown"),
}

_STATUS_CSS = {
    "ok":    ("st-ok",   "dot-ok"),
    "warn":  ("st-warn", "dot-warn"),
    "skip":  ("st-skip", "dot-skip"),
    "error": ("st-err",  "dot-err"),
}


def _e(t): return str(t).replace('&', '&amp;').replace('<', '&lt;').replace('>', '&gt;')

def _conf_chip(conf) -> str:
    if not isinstance(conf, (int, float)):
        return f'<span class="conf-chip conf-mid">{_e(str(conf))}</span>'
    cls = "conf-hi" if conf >= 0.75 else ("conf-mid" if conf >= 0.60 else "conf-lo")
    return f'<span class="conf-chip {cls}">{float(conf):.0%}</span>'


def _stat_row(items: list[tuple]):
    html = '<div class="stat-row">'
    for n, l, c in items:
        html += f'<div class="stat-card"><div class="stat-num" style="color:{c}">{n}</div><div class="stat-lbl">{l}</div></div>'
    html += '</div>'
    st.markdown(html, unsafe_allow_html=True)


def _tab_banner(icon: str, title: str, sub: str, color: str):
    st.markdown(
        f'<div class="tab-banner" style="border-left-color:{color}">'
        f'<span class="tab-banner-icon">{icon}</span>'
        f'<div><div class="tab-banner-title">{title}</div>'
        f'<div class="tab-banner-sub">{sub}</div></div>'
        f'</div>',
        unsafe_allow_html=True
    )


def _render_desc(dc: DescriptionChunk):
    label = re.sub(r'^\d[\d.]*\s*', '', dc.display_label()).strip()
    meta  = dc.metadata_summary()
    st.markdown(
        f'<div class="dc"><div class="dc-hdr">'
        f'<span class="dc-badge">📝 DESCRIPTION</span>'
        f'<span class="dc-title">{_e(label or dc.chunk_id)}</span>'
        f'<span class="dc-meta">p.{dc.page}</span>'
        f'</div><div class="dc-id">{_e(dc.chunk_id)} · {_e(meta)}</div>'
        f'<div class="dc-body">{_e(dc.text[:1200])}{"…" if len(dc.text)>1200 else ""}</div></div>',
        unsafe_allow_html=True
    )


def _render_act(ac: ActivityChunk):
    letter = f"[{ac.activity_letter.upper()}]" if ac.activity_letter else "[ITEM]"
    html = (
        f'<div class="ac"><div class="ac-hdr">'
        f'<span class="ac-badge">⚙ ACTIVITY {_e(letter)}</span>'
        f'<span class="ac-title">{_e(ac.activity_name or ac.workflow or "—")}</span>'
        f'<span class="ac-wf">{_e(ac.workflow or "")} · p.{ac.page}</span>'
        f'</div><div class="ac-id">{_e(ac.chunk_id)} · {_e(ac.metadata_summary())}</div>'
    )
    if ac.workflow_intro:
        html += f'<div class="ac-sec"><div class="intro-banner"><div class="intro-lbl">📖 Workflow Intro</div>{_e(ac.workflow_intro[:400])}</div></div>'
    if ac.description:
        html += f'<div class="ac-sec"><div class="ac-sec-lbl" style="color:#8b949e">📝 Description</div><div class="ac-body">{_e(ac.description[:800])}</div></div>'
    if ac.predecessors:
        tags = "".join(f'<span class="tag tag-pred">⬅ {_e(p)}</span>' for p in ac.predecessors)
        html += f'<div class="ac-sec"><div class="ac-sec-lbl" style="color:#f87171">⬅ Predecessors</div><div>{tags}</div></div>'
    if ac.successors:
        tags = "".join(f'<span class="tag tag-succ">➡ {_e(s)}</span>' for s in ac.successors)
        html += f'<div class="ac-sec"><div class="ac-sec-lbl" style="color:#4ade80">➡ Successors</div><div>{tags}</div></div>'
    if ac.resources:
        tags = "".join(f'<span class="tag tag-res">⚙ {_e(r["role"])}{": "+str(r["qty"])+" MHr" if r["qty"] is not None else ""}</span>' for r in ac.resources)
        html += f'<div class="ac-sec"><div class="ac-sec-lbl" style="color:#fbbf24">⚙ Resources</div><div>{tags}</div></div>'
    if ac.figures:
        tags = "".join(f'<span class="tag tag-fig">🖼 {_e(f["figure_id"])}{": "+_e(f["caption"]) if f["caption"] else ""}</span>' for f in ac.figures)
        html += f'<div class="ac-sec"><div class="ac-sec-lbl" style="color:#c084fc">🖼 Figures</div><div>{tags}</div></div>'
    html += "</div>"
    st.markdown(html, unsafe_allow_html=True)


def _render_entity_grid(entities: list, source_label: str = ""):
    if not entities:
        st.markdown('<div class="callout-warn">⚠ No entities extracted.</div>', unsafe_allow_html=True)
        return
    sources: dict = {}
    for e in entities:
        s = e.get("source", "unknown")
        sources[s] = sources.get(s, 0) + 1
    src_tags = "".join(f'<span class="src-tag">{_e(s)}: {n}</span>' for s, n in sorted(sources.items()))
    st.markdown(f'<div style="margin-bottom:10px">{src_tags}</div>', unsafe_allow_html=True)

    cards = ""
    for e in entities:
        etype = e.get("type", "?")
        color = ETYPE_COLORS.get(etype, "#6b7280")
        conf  = e.get("confidence", 0)
        conf_w = f"{conf:.0%}" if isinstance(conf, float) else str(conf)
        conf_c = "#4ade80" if isinstance(conf, float) and conf >= 0.75 else "#fbbf24"
        name   = e.get("entity") or e.get("name") or "?"
        evid   = str(e.get("evidence", ""))[:100]
        subtype = e.get("subtype", "")
        cards += (
            f'<div class="ent-card">'
            f'<div style="display:flex;align-items:center;justify-content:space-between">'
            f'<div><span class="ent-dot" style="background:{color}"></span>'
            f'<span class="ent-type" style="color:{color}">{_e(etype)}</span>'
            + (f'<span style="color:#374151;font-size:.55rem;margin-left:4px">/ {_e(subtype)}</span>' if subtype else '') +
            f'</div>'
            f'<span style="font-family:monospace;font-size:.57rem;color:{conf_c}">{conf_w}</span>'
            f'</div>'
            f'<div class="ent-name">{_e(name)}</div>'
            f'<div class="ent-meta">src: {_e(e.get("source","?"))}'
            + (f' · {_e(source_label)}' if source_label else '') + f'</div>'
            f'{"<div class=ent-evid>"+_e(evid)+"</div>" if evid else ""}'
            f'<div class="conf-bar" style="background:linear-gradient(90deg,{color} {int(conf*100) if isinstance(conf,float) else 80}%,#111827 0%)"></div>'
            f'</div>'
        )
    st.markdown(f'<div class="ent-grid">{cards}</div>', unsafe_allow_html=True)


def _render_relation_list(relations: list):
    if not relations:
        return
    for rel in relations[:30]:
        subj = rel.get("subject_id", rel.get("subject", "?"))
        pred = rel.get("predicate", "?")
        obj  = rel.get("object_id", rel.get("object", "?"))
        conf = rel.get("confidence", "")
        conf_s = f"{conf:.2f}" if isinstance(conf, float) else str(conf)
        st.markdown(
            f'<div class="rel-row">'
            f'<span class="rel-subj">{_e(str(subj)[-40:])}</span>'
            f'<span class="rel-pred">{_e(pred)}</span>'
            f'<span class="rel-obj">{_e(str(obj)[-40:])}</span>'
            f'<span class="rel-conf">{conf_s}</span>'
            f'</div>', unsafe_allow_html=True
        )


def _render_chunk_result(r: dict, show_prompts: bool, show_raw: bool):
    if r.get("error"):
        st.error(f"Error: {r['error']}")
        return
    ent_count = len(r.get("entities", []))
    rel_count = len(r.get("relations", []))
    _stat_row([
        (ent_count, "Entities",  "#4ade80"),
        (rel_count, "Relations", "#60a5fa"),
        ("✓" if not r.get("entity_parse_error") else "✗", "JSON OK",
         "#22c55e" if not r.get("entity_parse_error") else "#ef4444"),
    ])
    if show_prompts:
        st.markdown('<div style="color:#6b7280;font-family:monospace;font-size:.7rem;margin-bottom:4px">CHUNK TEXT SENT TO LLM:</div>', unsafe_allow_html=True)
        st.markdown(f'<div class="code-blk">{_e(r.get("chunk_text","")[:3000])}</div>', unsafe_allow_html=True)
    if show_raw:
        st.markdown('<div style="color:#6b7280;font-family:monospace;font-size:.7rem;margin:8px 0 4px">RAW LLM RESPONSE:</div>', unsafe_allow_html=True)
        st.markdown(f'<div class="code-blk">{_e(r.get("entity_raw","")[:2000])}</div>', unsafe_allow_html=True)
    if r.get("entity_parse_error"):
        st.markdown('<div class="callout-warn">⚠ JSON parse error in entity response.</div>', unsafe_allow_html=True)
    t1, t2, t3 = st.tabs(["🧩 Entities", "🔗 Relations", "📋 Raw JSON"])
    with t1: _render_entity_grid(r.get("entities", []))
    with t2:
        if r.get("relations"): _render_relation_list(r.get("relations", []))
        else: st.info("No relations extracted.")
    with t3: st.json({"entities": r.get("entities", []), "relations": r.get("relations", [])})


# ══════════════════════════════════════════════════════════════════════════════
# FEATURE EXTRACTION RENDERER (ported from File 2, styled for File 1's dark theme)
# ══════════════════════════════════════════════════════════════════════════════

def _render_feature_tags_html(items: list, empty_label: str = "None detected") -> str:
    if not items:
        return f'<span class="feat-tag-none">{empty_label}</span>'
    return "".join(f'<span class="feat-tag">{_e(item)}</span>' for item in items)


def _render_feature_extraction(features: dict):
    """Render the feature extraction block (components, connections, flow_path,
    annotations, flow_indicators, legend_type) extracted during S3."""
    if not features:
        st.markdown('<div class="callout-warn" style="font-size:.72rem;">⚠ No feature data extracted.</div>', unsafe_allow_html=True)
        return

    components      = features.get("components", [])
    connections     = features.get("connections", [])
    annotations     = features.get("annotations", [])
    flow_indicators = features.get("flow_indicators", [])
    flow_path       = features.get("flow_path", "")
    legend_type     = features.get("legend_type", "")

    st.markdown(
        f'<div class="feat-grid">'
        f'<div class="feat-cell"><div class="feat-cell-lbl">⚙ Components</div>{_render_feature_tags_html(components)}</div>'
        f'<div class="feat-cell"><div class="feat-cell-lbl">🔗 Connections</div>{_render_feature_tags_html(connections)}</div>'
        f'<div class="feat-cell"><div class="feat-cell-lbl">📝 Annotations</div>{_render_feature_tags_html(annotations)}</div>'
        f'<div class="feat-cell"><div class="feat-cell-lbl">➡ Flow Indicators</div>{_render_feature_tags_html(flow_indicators)}</div>'
        f'</div>'
        f'<div class="detail-sect-lbl" style="margin-top:4px">🔄 Flow Path</div>'
        f'<div class="feat-flowpath">'
        + (_e(flow_path) if flow_path else '<span class="feat-tag-none">Not discernible</span>') +
        f'</div>'
        f'<div class="detail-sect-lbl">📋 Legend Type</div>'
        f'<div class="feat-legend">'
        + (_e(legend_type) if legend_type else '<span class="feat-tag-none">None detected</span>') +
        f'</div>',
        unsafe_allow_html=True
    )


# ══════════════════════════════════════════════════════════════════════════════
# VLM PIPELINE TRACE RENDERER
# ══════════════════════════════════════════════════════════════════════════════

def _render_stage_detail(stage: dict):
    sid  = stage["stage_id"]
    data = stage.get("data", {})

    if sid == "P2":
        html = (
            f'<div class="detail-sect-lbl">PREPROCESSING</div>'
            f'<span class="norm-change">method: {_e(data.get("method","?"))}</span>'
            f'<span class="norm-change">orig: {_e(str(data.get("original_size","?")))}</span>'
            f'<span class="norm-change">proc: {_e(str(data.get("processed_size","?")))}</span>'
            f'<span class="norm-change">cv2: {"✓" if data.get("cv2_available") else "✗ PIL fallback"}</span>'
        )
        st.markdown(f'<div class="stage-detail">{html}</div>', unsafe_allow_html=True)

    elif sid == "S1":
        s1 = data.get("stage1_result", {})
        image_type   = s1.get("image_type", "unknown")
        is_cad       = s1.get("is_cad", False)
        cad_conf     = s1.get("is_cad_conf", 0.0)
        discipline   = s1.get("discipline", "Unknown")
        disc_conf    = s1.get("disc_conf", 0.0)
        notes        = s1.get("notes", "")
        inds         = s1.get("disc_indicators", [])
        img_cnt      = s1.get("sub_image_count", 1)

        icon, label, css_cls = IMAGE_TYPE_DISPLAY.get(image_type, ("❓", image_type, "s1-unknown"))

        html = (
            f'<div class="stage-detail">'
            f'<div class="detail-sect-lbl">STAGE 1A — IMAGE TYPE CLASSIFICATION</div>'
            f'<div class="s1-verdict {css_cls}">{icon} {_e(label)} &nbsp; {_conf_chip(cad_conf)}</div>'
            f'<div class="detail-sect-lbl" style="margin-top:8px">CAD FLAG</div>'
            f'<div class="s1-verdict {"s1-2d_cad" if is_cad else "s1-unknown"}">{"✅ CAD" if is_cad else "❌ Non-CAD"} &nbsp; {_conf_chip(cad_conf)}</div>'
            f'<div class="detail-sect-lbl" style="margin-top:8px">STAGE 1B — DISCIPLINE (all image types)</div>'
            f'<div class="s1-verdict s1-disc">◈ {_e(discipline)} &nbsp; {_conf_chip(disc_conf)}</div>'
        )
        if inds:
            html += '<div class="detail-sect-lbl" style="margin-top:8px">OBSERVED INDICATORS</div><div>'
            for ind in inds:
                html += f'<span class="norm-change">{_e(ind)}</span>'
            html += '</div>'
        if img_cnt > 1:
            html += f'<div style="margin-top:6px"><span class="low-conf-badge">🖼×{img_cnt} composite — all panels analysed</span></div>'
        if notes:
            html += f'<div style="margin-top:6px;font-size:.72rem;color:#4b5563;font-style:italic">{_e(notes[:200])}</div>'
        html += '</div>'
        st.markdown(html, unsafe_allow_html=True)

        err = data.get("error", "")
        if err:
            st.markdown(f'<div class="callout-warn" style="margin-top:4px">⚠ {_e(err)}</div>', unsafe_allow_html=True)

        with st.expander("📤 S1A raw (image type) · S1B raw (discipline)", expanded=False):
            st.markdown("**S1A — Image type classification**")
            st.markdown(f'<div class="code-blk">{_e(data.get("s1a_raw","(empty)"))}</div>', unsafe_allow_html=True)
            st.markdown("**S1B — Discipline (all types)**")
            st.markdown(f'<div class="code-blk">{_e(data.get("s1b_raw","(empty)"))}</div>', unsafe_allow_html=True)

    elif sid == "S2":
        regions   = data.get("regions", [])
        inventory = data.get("inventory", [])

        html = f'<div class="stage-detail">'
        if regions:
            html += f'<div class="detail-sect-lbl">REGIONS ({len(regions)})</div><div style="display:flex;flex-wrap:wrap;gap:4px;margin-bottom:8px">'
            for r in regions:
                html += f'<span class="norm-change">{_e(r.get("region_id","?"))}: {_e(r.get("label","?"))}</span>'
            html += '</div>'

        if inventory:
            html += f'<div class="detail-sect-lbl">INVENTORY ({len(inventory)} items)</div>'
            html += '<div style="display:flex;flex-wrap:wrap;gap:4px">'
            for item in inventory[:40]:
                vtype = item.get("visual_type", "?")
                color_map = {
                    "component": "#60a5fa", "connection": "#22d3ee",
                    "annotation": "#94a3b8", "dimension": "#fbbf24",
                    "flow_indicator": "#f97316", "legend_item": "#c084fc",
                    "table_cell": "#34d399", "text_block": "#6b7280",
                    "flow_path": "#06b6d4",
                }
                color = color_map.get(vtype, "#6b7280")
                html += (
                    f'<div class="inv-item">'
                    f'<span class="inv-label">{_e(item.get("raw_label","?"))}</span>'
                    f'<span class="inv-type" style="color:{color}">{_e(vtype)}</span>'
                    f'<span class="inv-region">{_e(item.get("region_id",""))}</span>'
                    f'</div>'
                )
            if len(inventory) > 40:
                html += f'<span style="font-family:monospace;font-size:.6rem;color:#374151">… +{len(inventory)-40} more</span>'
            html += '</div>'

        err = data.get("error", "")
        if err:
            html += f'<div class="callout-warn" style="margin-top:4px">⚠ {_e(err)}</div>'
        html += '</div>'
        st.markdown(html, unsafe_allow_html=True)

        with st.expander("📤 S2 prompt · raw response", expanded=False):
            st.markdown(f'<div class="code-blk">{_e(data.get("prompt","")[:2000])}</div>', unsafe_allow_html=True)
            st.markdown("**Raw response:**")
            st.markdown(f'<div class="code-blk">{_e(data.get("raw","")[:3000])}</div>', unsafe_allow_html=True)

    elif sid == "S3":
        raw_nodes = data.get("raw_nodes", [])
        raw_edges = data.get("raw_edges", [])
        features  = data.get("features", {})
        meta      = data.get("extraction_meta", {})

        html = f'<div class="stage-detail">'
        if raw_nodes:
            html += f'<div class="detail-sect-lbl">RAW NODES ({len(raw_nodes)})</div>'
            html += '<div style="display:flex;flex-wrap:wrap;gap:4px;margin-bottom:8px">'
            for n in raw_nodes[:25]:
                raw_t = n.get("entity_type", "?")
                color = ETYPE_COLORS.get(raw_t, "#6b7280")
                html += (
                    f'<div class="inv-item">'
                    f'<span class="inv-label">{_e(n.get("item_id","?"))}</span>'
                    f'<span class="inv-type" style="color:{color}">{_e(raw_t)}</span>'
                    f'<span class="inv-region">{_conf_chip(n.get("confidence",0))}</span>'
                    f'</div>'
                )
            if len(raw_nodes) > 25:
                html += f'<span style="font-family:monospace;font-size:.6rem;color:#374151">… +{len(raw_nodes)-25} more</span>'
            html += '</div>'

        if raw_edges:
            html += f'<div class="detail-sect-lbl">RAW EDGES ({len(raw_edges)})</div>'
            for e in raw_edges[:12]:
                html += (
                    f'<div class="kg-edge-row">'
                    f'<span class="edge-subj">{_e(e.get("from_item_id","?"))}</span>'
                    f'<span class="edge-pred">{_e(e.get("relation_type","?"))}</span>'
                    f'<span class="edge-obj">{_e(e.get("to_item_id","?"))}</span>'
                    f'{_conf_chip(e.get("confidence",0))}'
                    f'</div>'
                )

        if meta:
            html += f'<div class="detail-sect-lbl" style="margin-top:8px">EXTRACTION META</div>'
            html += '<div style="display:flex;flex-wrap:wrap;gap:4px">'
            for k, v in meta.items():
                html += f'<span class="norm-change">{_e(k)}: {_e(str(v))}</span>'
            html += '</div>'

        err = data.get("error", "")
        if err:
            html += f'<div class="callout-warn" style="margin-top:4px">⚠ {_e(err)}</div>'
        html += '</div>'
        st.markdown(html, unsafe_allow_html=True)

        # ── NEW: Feature Extraction section inside S3 trace ──────────────────
        if features:
            st.markdown(
                '<div class="detail-sect-lbl" style="margin-top:10px;color:#f97316">'
                '📊 FEATURE EXTRACTION (components · connections · flow_path · annotations · flow_indicators · legend_type)'
                '</div>',
                unsafe_allow_html=True
            )
            _render_feature_extraction(features)

        with st.expander("📤 S3 prompt · raw response", expanded=False):
            st.markdown(f'<div class="code-blk">{_e(data.get("prompt","")[:2000])}</div>', unsafe_allow_html=True)
            st.markdown("**Raw response:**")
            st.markdown(f'<div class="code-blk">{_e(data.get("raw","")[:3000])}</div>', unsafe_allow_html=True)

    elif sid == "S4":
        type_ch  = data.get("type_remaps", [])
        pred_ch  = data.get("pred_remaps", [])
        skipped  = data.get("skipped_edges", [])
        lc_nodes = data.get("low_conf_node_ids", [])
        lc_edges = data.get("low_conf_edge_ids", [])

        html = '<div class="stage-detail">'
        if type_ch:
            html += '<div class="detail-sect-lbl">TYPE REMAPS</div><div style="margin-bottom:6px">'
            for tc in type_ch[:10]: html += f'<span class="norm-change">{_e(tc)}</span>'
            html += '</div>'
        if pred_ch:
            html += '<div class="detail-sect-lbl">PREDICATE REMAPS</div><div style="margin-bottom:6px">'
            for pc in pred_ch[:10]: html += f'<span class="norm-change">{_e(pc)}</span>'
            html += '</div>'
        if skipped:
            html += f'<div class="detail-sect-lbl">SKIPPED EDGES ({len(skipped)})</div>'
            for s in skipped[:6]:
                html += f'<div class="skip-edge-row">⚠ {_e(s.get("from_item_id","?"))} → {_e(s.get("to_item_id","?"))} · {_e(s.get("reason",""))}</div>'
        if lc_nodes:
            html += '<div class="detail-sect-lbl" style="margin-top:6px">LOW CONFIDENCE NODES</div><div>'
            for nid in lc_nodes[:8]: html += f'<span class="low-conf-badge">{_e(nid[-35:])}</span>'
            html += '</div>'
        if lc_edges:
            html += '<div class="detail-sect-lbl" style="margin-top:6px">LOW CONFIDENCE EDGES</div><div>'
            for eid in lc_edges[:8]: html += f'<span class="low-conf-badge">{_e(eid[-50:])}</span>'
            html += '</div>'
        if not type_ch and not pred_ch and not skipped:
            html += '<span style="font-family:monospace;font-size:.62rem;color:#4ade80">✓ All types/predicates already canonical — no remaps needed</span>'
        html += '</div>'
        st.markdown(html, unsafe_allow_html=True)

    elif sid == "S5":
        kg_nodes = data.get("kg_nodes", [])
        kg_edges = data.get("kg_edges", [])
        skipped  = data.get("skipped_edges", [])
        meta     = data.get("kg_meta", {})
        note     = data.get("node_id_format_note", "")

        html = '<div class="stage-detail">'
        if kg_nodes:
            html += f'<div class="detail-sect-lbl">KG NODES ({len(kg_nodes)})</div>'
            html += '<div style="display:flex;flex-wrap:wrap;gap:4px;margin-bottom:8px">'
            for n in kg_nodes[:15]:
                color = ETYPE_COLORS.get(n.get("entity_type",""), "#6b7280")
                html += (
                    f'<div class="kg-node-card">'
                    f'<span class="kg-node-label">{_e(n.get("label","?"))}</span>'
                    f'<span class="kg-node-type" style="color:{color}">{_e(n.get("entity_type","?"))}</span>'
                    f'<span class="kg-node-id">{_e(n.get("node_id","")[-35:])}</span>'
                    f'{_conf_chip(n.get("confidence",0))}'
                    f'</div>'
                )
            html += '</div>'
        if kg_edges:
            html += f'<div class="detail-sect-lbl">KG EDGES ({len(kg_edges)})</div>'
            for e in kg_edges[:10]:
                fn = str(e.get("from_node_id","?")).split("::")[-1]
                tn = str(e.get("to_node_id","?")).split("::")[-1]
                html += (
                    f'<div class="kg-edge-row">'
                    f'<span class="edge-subj">{_e(fn)}</span>'
                    f'<span class="edge-pred">{_e(e.get("relation_type","?"))}</span>'
                    f'<span class="edge-obj">{_e(tn)}</span>'
                    f'{_conf_chip(e.get("confidence",0))}'
                    f'</div>'
                )
        if meta:
            html += '<div class="detail-sect-lbl" style="margin-top:8px">KG META</div><div style="display:flex;flex-wrap:wrap;gap:4px">'
            for k, v in meta.items():
                html += f'<span class="norm-change">{_e(k)}: {_e(str(v))}</span>'
            html += '</div>'
        if note:
            html += f'<div style="margin-top:8px;font-size:.62rem;color:#374151;font-family:monospace;border-left:2px solid #374151;padding-left:8px">{_e(note)}</div>'
        html += '</div>'
        st.markdown(html, unsafe_allow_html=True)


def _render_vlm_pipeline_trace(stage_trace: list[dict], show_raw: bool = False):
    if not stage_trace:
        st.markdown('<div class="callout-info">No pipeline trace available.</div>', unsafe_allow_html=True)
        return

    total_ms = sum(s.get("ms", 0) for s in stage_trace)

    st.markdown(
        f'<div class="pipeline-wrap">'
        f'<div class="pipeline-header">'
        f'<span class="pipeline-title">⚙ VLM 5-Stage Pipeline Trace</span>'
        f'<span style="font-family:monospace;font-size:.6rem;color:#374151">'
        f'{len(stage_trace)} stages · {total_ms:.0f}ms total'
        f'</span>'
        f'</div>'
        f'<div class="pipeline-body">',
        unsafe_allow_html=True
    )

    section_labels = {
        "P2": ("╸╸ Preprocessing (P2 only — colour + CLAHE)", "#22d3ee"),
        "S1": ("╸╸ Stage 1 — Image Classification (type + discipline for ALL image types)", "#f97316"),
        "S2": ("╸╸ Stage 2 — Inventory Extraction (image + S1 JSON)", "#a78bfa"),
        "S3": ("╸╸ Stage 3 — KG Construction + Feature Extraction · 4-step reasoning · connection discovery (primary) · visible vs inferred · controlled relation vocab + components/connections/flow_path/annotations/flow_indicators/legend_type", "#fbbf24"),
        "S4": ("╸╸ Stage 4 — Normalisation", "#60a5fa"),
        "S5": ("╸╸ Stage 5 — KG Emission", "#22c55e"),
    }

    for stage in stage_trace:
        sid = stage["stage_id"]
        if sid in section_labels:
            label, color = section_labels[sid]
            st.markdown(
                f'<div style="padding:8px 18px 4px;font-family:monospace;font-size:.6rem;'
                f'color:{color};letter-spacing:.06em;text-transform:uppercase;border-bottom:1px solid #111827">'
                f'{label}</div>',
                unsafe_allow_html=True
            )

        ok_cls, dot_cls = _STATUS_CSS.get(stage.get("status", "ok"), ("st-ok", "dot-ok"))
        st.markdown(
            f'<div class="stage-row">'
            f'<div class="stage-left">'
            f'<span class="stage-pill {ok_cls}">{_e(sid)}</span>'
            f'<span class="stage-ms">{stage.get("ms",0):.0f}ms</span>'
            f'</div>'
            f'<div class="stage-right">'
            f'<div class="stage-name-row">'
            f'<span class="stage-status-dot {dot_cls}"></span>'
            f'<span class="stage-name-txt">{_e(stage["stage_name"])}</span>'
            f'</div>'
            f'<div class="stage-summary">{_e(stage["summary"])}</div>',
            unsafe_allow_html=True
        )
        _render_stage_detail(stage)
        st.markdown('</div></div>', unsafe_allow_html=True)

    st.markdown('</div></div>', unsafe_allow_html=True)


# ══════════════════════════════════════════════════════════════════════════════
# MAIN — TABBED LAYOUT
# ══════════════════════════════════════════════════════════════════════════════

def main():
    st.markdown(CSS, unsafe_allow_html=True)

    st.markdown(
        '<div class="pipe-title">⚙ MEP Intelligence Pipeline</div>'
        '<div class="pipe-sub">ingest → chunk → entity/relation extraction (LLM + VLM 5-stage) → KG-ready output</div>',
        unsafe_allow_html=True
    )

    with st.sidebar:
        st.markdown("### 🔑 OpenRouter API")
        api_key = st.text_input("API Key", type="password", placeholder="sk-or-v1-...",
                                value=st.session_state.get("or_api_key", ""))
        if api_key:
            st.session_state["or_api_key"] = api_key
        if st.session_state.get("or_api_key"):
            st.success("✓ API key set")
        else:
            st.warning("Enter API key to run LLM/VLM extraction")

        st.markdown("---")
        st.markdown("### 🤖 Model Selection")
        llm_label = st.selectbox("LLM (text entities)", list(LLM_MODELS.keys()))
        vlm_label = st.selectbox("VLM (image entities)", list(VLM_MODELS.keys()))
        st.session_state["llm_model"] = LLM_MODELS[llm_label]
        st.session_state["vlm_model"] = VLM_MODELS[vlm_label]

        st.markdown("---")
        st.markdown("### ⚙ Settings")
        page_cutoff = st.slider("Skip first N pages", 0, 20, 5)

        st.markdown("---")
        st.markdown("### 🔍 Display Options")
        filter_text  = st.text_input("Search chunks", placeholder="pump, valve…")
        show_prompts = st.checkbox("Show LLM/VLM prompts", True)
        show_raw     = st.checkbox("Show raw LLM responses", False)
        group_by     = st.selectbox("Group chunks by", ["None", "Division", "System", "Chunk Type"])

        st.markdown("---")
        st.markdown("### 🔬 VLM Pipeline")
        st.caption("P2 (CLAHE): " + ("✅ cv2" if CV2_OK else "⚠ PIL fallback"))
        st.caption("S1: ALL image types classified (photo/2d_cad/3d_drawing/diagram/table/mixed)")
        st.caption("S2: discipline extracted for ALL types (not just CAD)")
        st.caption("S3: 4-step reasoning · connection discovery (50% effort) · visible vs inferred · controlled vocab · NEW: feature extraction (components/connections/flow_path/annotations/flow_indicators/legend_type)")

    uploaded = st.file_uploader(
        "Upload document (PDF, DOCX, DXF, PNG, JPG)",
        type=["pdf", "docx", "doc", "dxf", "dwg", "png", "jpg", "jpeg", "bmp", "tiff"]
    )
    if not uploaded:
        st.markdown('<div class="callout-info">⬆ Upload a document to begin the MEP Intelligence Pipeline.</div>', unsafe_allow_html=True)
        return

    col_btn, col_status = st.columns([1, 3])
    with col_btn:
        run_ingestion = st.button("🚀 Run Ingestion + Chunking", type="primary", use_container_width=True)

    if run_ingestion:
        with st.spinner("Extracting document…"):
            file_bytes = uploaded.read()
            ext_result = load_document(file_bytes, uploaded.name, page_cutoff)
            st.session_state["extraction"] = ext_result

        with st.spinner("Chunking…"):
            desc_chunks, act_chunks = chunk_extraction_result(ext_result, page_cutoff)
            st.session_state["desc_chunks"]  = desc_chunks
            st.session_state["act_chunks"]   = act_chunks
            st.session_state["text_results"] = {}
            st.session_state["vlm_results"]  = {}
            st.session_state["kg_output"]    = None

        with col_status:
            st.success(
                f"✅ {len(ext_result.get('pages',[]))} pages · "
                f"{len(ext_result.get('figures',[]))} figures · "
                f"{len(ext_result.get('tables',[]))} tables | "
                f"{len(desc_chunks)} desc + {len(act_chunks)} activity chunks"
            )

    extraction       = st.session_state.get("extraction", {})
    desc_chunks      = st.session_state.get("desc_chunks", [])
    act_chunks       = st.session_state.get("act_chunks",  [])
    text_results_map = st.session_state.get("text_results", {})
    vlm_results_map  = st.session_state.get("vlm_results",  {})
    kg_output        = st.session_state.get("kg_output",    None)

    if not extraction:
        return

    (
        tab_overview,
        tab_chunks,
        tab_figures,
        tab_tables,
        tab_llm,
        tab_vlm,
        tab_kg,
    ) = st.tabs([
        "📊 Overview",
        "📄 Chunks",
        "🖼 Figures",
        "📋 Tables",
        "🧠 LLM Entities",
        "🔬 VLM Pipeline",
        "🗺 KG Output",
    ])

    with tab_overview:
        _tab_banner("📊", "Document Overview", "Ingestion stats for the uploaded file", "#22d3ee")

        pages   = extraction.get("pages", [])
        figures = extraction.get("figures", [])
        tables  = extraction.get("tables", [])
        scanned = [p for p in pages if p.is_scanned]
        composite_figs = [f for f in figures if getattr(f, "image_count", 1) > 1]

        _stat_row([
            (len(pages),           "Pages",         "#22d3ee"),
            (len(figures),         "Figures",       "#c084fc"),
            (len(composite_figs),  "Composites",    "#f97316"),
            (len(tables),          "Tables",        "#fbbf24"),
            (len(scanned),         "OCR Pages",     "#f97316"),
            (extraction.get("file_type","?").upper(), "Type", "#6b7280"),
        ])
        _stat_row([
            (len(desc_chunks), "Desc Chunks",   "#22c55e"),
            (len(act_chunks),  "Act Chunks",    "#60a5fa"),
            (sum(1 for a in act_chunks if a.predecessors), "With Pred", "#f87171"),
            (sum(1 for a in act_chunks if a.successors),   "With Succ", "#4ade80"),
            (sum(1 for a in act_chunks if a.resources),    "With Res",  "#fbbf24"),
        ])

        if pages:
            st.markdown("#### Page breakdown")
            pg_rows = ""
            for ep in pages[:30]:
                kind = "🔍 OCR" if ep.is_scanned else "📝 Text"
                wc   = len((ep.ocr_text or ep.text or "").split())
                pg_rows += f"<tr><td>p.{ep.page_num}</td><td>{kind}</td><td>{wc} words</td><td>{len(ep.tables)} tbl</td></tr>"
            st.markdown(
                f'<div class="tbl-wrap"><table>'
                f'<thead><tr><th>Page</th><th>Type</th><th>Words</th><th>Tables</th></tr></thead>'
                f'<tbody>{pg_rows}</tbody></table></div>',
                unsafe_allow_html=True
            )
            if len(pages) > 30:
                st.caption(f"… and {len(pages)-30} more pages")

    with tab_chunks:
        _tab_banner("📄", "MEP Chunks", f"{len(desc_chunks)} description · {len(act_chunks)} activity", "#3b82f6")

        if not desc_chunks and not act_chunks:
            st.markdown('<div class="callout-warn">No chunks — click 🚀 Run Ingestion + Chunking first.</div>', unsafe_allow_html=True)
        else:
            filtered_desc = desc_chunks[:]
            filtered_act  = act_chunks[:]
            if filter_text:
                q = filter_text.lower()
                filtered_desc = [d for d in filtered_desc if q in d.text.lower() or q in d.display_label().lower()]
                filtered_act  = [a for a in filtered_act  if q in (a.description+a.activity_name+a.workflow+a.workflow_intro).lower()]
            if filter_text:
                st.caption(f'Filtered by "{filter_text}" → {len(filtered_desc)} desc · {len(filtered_act)} act')

            sub_all, sub_desc, sub_act = st.tabs([
                f"🗂 All ({len(filtered_desc)+len(filtered_act)})",
                f"📝 Description ({len(filtered_desc)})",
                f"⚙ Activity ({len(filtered_act)})",
            ])

            def _render_chunk_list(d_list, a_list):
                combined = [(d.page, "d", d) for d in d_list] + [(a.page, "a", a) for a in a_list]
                combined.sort(key=lambda x: x[0])
                if group_by == "None":
                    for _, t, c in combined: (_render_desc if t=="d" else _render_act)(c)
                else:
                    def _gkey(item):
                        _, t, c = item
                        if group_by == "Division":   return c.division or "?"
                        if group_by == "System":     return re.sub(r'^\d[\d.]*\s*','',c.system).strip() or "?"
                        return "📝 Description" if t=="d" else "⚙ Activity"
                    groups: dict = defaultdict(list)
                    for item in combined: groups[_gkey(item)].append(item)
                    for gname, items in sorted(groups.items()):
                        with st.expander(f"📁 {gname}  ({len(items)})", expanded=False):
                            for _, t, c in items: (_render_desc if t=="d" else _render_act)(c)

            with sub_all:  _render_chunk_list(filtered_desc, filtered_act)
            with sub_desc:
                [_render_desc(d) for d in filtered_desc] if filtered_desc else st.info("No description chunks.")
            with sub_act:
                if filtered_act:
                    by_wf: dict = defaultdict(list)
                    for ac in filtered_act: by_wf[f"{ac.division}::{ac.system}::{ac.workflow}"].append(ac)
                    for wk, acts in sorted(by_wf.items()):
                        f0 = acts[0]
                        sys_d = re.sub(r'^\d[\d.]*\s*','', f0.system).strip()
                        label = " → ".join(dict.fromkeys(p for p in [
                            re.sub(r'^Chapter\s+\d+:\s*','', f0.chapter).strip(),
                            re.sub(r'^Division\s+\d+\s*[-–]\s*','', f0.division).strip(),
                            sys_d, f0.workflow or sys_d,
                        ] if p))
                        with st.expander(f"📁 {label}  ({len(acts)})", expanded=False):
                            for ac in acts: _render_act(ac)
                else:
                    st.info("No activity chunks.")

    with tab_figures:
        figures = extraction.get("figures", [])
        composite_count = sum(1 for f in figures if getattr(f, "image_count", 1) > 1)
        _tab_banner("🖼", "Extracted Figures",
                    f"{len(figures)} figures · {composite_count} stitched composites", "#c084fc")

        if not figures:
            st.markdown('<div class="callout-info">No figures found in this document.</div>', unsafe_allow_html=True)
        else:
            cols_per_row = 3
            for row_start in range(0, len(figures), cols_per_row):
                row_figs = figures[row_start:row_start + cols_per_row]
                cols = st.columns(cols_per_row)
                for col, fig in zip(cols, row_figs):
                    with col:
                        img_count = getattr(fig, "image_count", 1)
                        type_info = f' · <span style="color:#60a5fa;font-family:monospace;font-size:.6rem">{_e(fig.img_type)}</span>' if fig.img_type else ""
                        comp_info = f' · <span style="color:#c084fc;font-family:monospace;font-size:.6rem">🖼×{img_count}</span>' if img_count > 1 else ""
                        st.markdown(
                            f'<div class="fig-card">'
                            f'<div class="fig-hdr">{_e(fig.fig_id)} · p.{fig.page_num}{type_info}{comp_info}</div>'
                            f'{"<div class=fig-sum>"+_e(fig.caption[:100])+"</div>" if fig.caption else ""}'
                            f'</div>',
                            unsafe_allow_html=True
                        )
                        if fig.image:
                            thumb = fig.image.copy()
                            thumb.thumbnail((300, 220))
                            st.image(thumb, use_container_width=True)

    with tab_tables:
        tables = extraction.get("tables", [])
        _tab_banner("📋", "Extracted Tables", f"{len(tables)} tables found in document", "#fbbf24")

        if not tables:
            st.markdown('<div class="callout-info">No tables found in this document.</div>', unsafe_allow_html=True)
        else:
            for ti, tbl in enumerate(tables):
                rows = tbl.get("rows", [])
                pg   = tbl.get("page", "?")
                with st.expander(f"📋 Table {ti+1}  ·  p.{pg}  ·  {len(rows)} rows", expanded=ti == 0):
                    st.markdown(f'<span class="tbl-page-badge">page {pg}</span>', unsafe_allow_html=True)
                    if rows:
                        header = rows[0]
                        body   = rows[1:]
                        th = "".join(f"<th>{_e(str(c or ''))}</th>" for c in header)
                        tb = "".join(
                            "<tr>" + "".join(f"<td>{_e(str(c or ''))}</td>" for c in row) + "</tr>"
                            for row in body[:50]
                        )
                        st.markdown(
                            f'<div class="tbl-wrap"><table>'
                            f'<thead><tr>{th}</tr></thead>'
                            f'<tbody>{tb}</tbody></table></div>',
                            unsafe_allow_html=True
                        )
                        if len(body) > 50:
                            st.caption(f"… {len(body)-50} more rows")

    with tab_llm:
        _tab_banner("🧠", "LLM Entity & Relation Extraction", "Select a chunk and run extraction", "#a78bfa")

        all_chunks = desc_chunks + act_chunks
        if not all_chunks:
            st.markdown('<div class="callout-info">Run 🚀 Ingestion first.</div>', unsafe_allow_html=True)
        elif not st.session_state.get("or_api_key"):
            st.markdown('<div class="callout-warn">⚠ Enter your OpenRouter API key in the sidebar.</div>', unsafe_allow_html=True)
        else:
            chunk_labels = []
            for c in all_chunks:
                if c.chunk_type == "description":
                    label = f"📝 [DESC] {re.sub(r'^d+[d.]*s*','',c.display_label()).strip() or c.chunk_id} · p.{c.page}"
                else:
                    letter = f"[{c.activity_letter.upper()}] " if c.activity_letter else ""
                    label = f"⚙ [ACT] {letter}{c.activity_name or c.workflow or c.chunk_id} · p.{c.page}"
                chunk_labels.append(label)

            if text_results_map:
                total_ent = sum(len(r.get("entities", [])) for r in text_results_map.values())
                total_rel = sum(len(r.get("relations", [])) for r in text_results_map.values())
                _stat_row([
                    (len(text_results_map), "Chunks Extracted", "#a78bfa"),
                    (total_ent,             "Total Entities",   "#4ade80"),
                    (total_rel,             "Total Relations",  "#60a5fa"),
                    (len(all_chunks) - len(text_results_map), "Remaining", "#6b7280"),
                ])

            col_sel, col_res = st.columns([1, 2])
            with col_sel:
                selected_label = st.selectbox("Select chunk", options=chunk_labels,
                                              key="llm_chunk_selector", label_visibility="collapsed")
                selected_idx   = chunk_labels.index(selected_label)
                selected_chunk = all_chunks[selected_idx]
                (_render_desc if selected_chunk.chunk_type == "description" else _render_act)(selected_chunk)

                already_done = selected_chunk.chunk_id in text_results_map
                btn_label = "🔄 Re-run Extraction" if already_done else "🧠 Extract Entities & Relations"
                if st.button(btn_label, key="llm_run_btn", use_container_width=True):
                    with st.spinner(f"Extracting from {selected_chunk.chunk_id[:40]}…"):
                        try:
                            result = run_entity_extraction(selected_chunk, st.session_state["llm_model"])
                            text_results_map[selected_chunk.chunk_id] = result
                            st.session_state["text_results"] = text_results_map
                            st.session_state["kg_output"] = None
                            st.rerun()
                        except Exception as ex:
                            st.error(f"Error: {ex}")

            with col_res:
                if selected_chunk.chunk_id in text_results_map:
                    r = text_results_map[selected_chunk.chunk_id]
                    st.markdown(f'<div class="callout-ok">✅ Results for: <b>{_e(selected_chunk.chunk_id)}</b></div>', unsafe_allow_html=True)
                    _render_chunk_result(r, show_prompts, show_raw)
                else:
                    st.markdown('<div class="callout-info">👈 Select a chunk and click Extract.</div>', unsafe_allow_html=True)

            if text_results_map:
                with st.expander(f"📋 All extracted results ({len(text_results_map)} chunks)", expanded=False):
                    for cid, r in text_results_map.items():
                        with st.expander(
                            f"{'⚙' if 'act' in cid else '📝'} {cid[:60]} — {len(r.get('entities',[]))} ent · {len(r.get('relations',[]))} rel",
                            expanded=False
                        ):
                            _render_chunk_result(r, show_prompts, show_raw)

    with tab_vlm:
        _tab_banner("🔬", "VLM 5-Stage Pipeline",
                    "P2 preprocessing · S1 image-type+discipline · S2 inventory · S3 KG+Features (4-step reasoning + connection discovery + feature extraction) · S4/S5 normalise+emit",
                    "#f97316")

        figures    = extraction.get("figures", [])
        pages_list = extraction.get("pages", [])

        if not figures:
            st.markdown('<div class="callout-info">No figures found — VLM stage skipped.</div>', unsafe_allow_html=True)
        elif not st.session_state.get("or_api_key"):
            st.markdown('<div class="callout-warn">⚠ Enter your OpenRouter API key in the sidebar.</div>', unsafe_allow_html=True)
        else:
            st.markdown(
                '<div class="callout-info" style="font-size:.72rem;line-height:2.0">'
                '<b>Pipeline stages:</b><br>'
                '&nbsp; <b>P2</b> — Colour normalisation + CLAHE<br>'
                '&nbsp; <b>S1A</b> — Image only → <code>image_type</code> + <code>is_cad</code> + <code>confidence</code><br>'
                '&nbsp; <b>S1B</b> — Image only → <code>discipline</code> for ALL image types<br>'
                '&nbsp; <b>S2</b> — Image + S1 JSON → <code>regions</code> + <code>inventory</code><br>'
                '&nbsp; <b>S3</b> — Image + S1 JSON + S2 JSON → <code>nodes</code> + <code>edges</code> + <code>features</code> '
                '(4-step reasoning: entity classification → role detection → <b>connection discovery [primary, 50% effort]</b> → relation classification; '
                'visible vs inferred distinction; '
                'controlled vocab: SIGNALS_TO · CONTROLS · FEEDS_INTO · MONITORS · POWERED_BY · SUPPLIES · etc.; '
                'mandatory confidence + evidence per edge; '
                '<b>NEW: feature extraction — components · connections · flow_path · annotations · flow_indicators · legend_type</b>)<br>'
                '&nbsp; <b>S4</b> — Normalisation: type vocab · predicate vocab · deterministic node_ids · edge_ids<br>'
                '&nbsp; <b>S5</b> — KG Emission: <code>KGNode</code> + <code>KGEdge</code> dataclasses<br>'
                '<b>Note:</b> Multi-image figures are stitched into a single composite before processing.'
                '</div>',
                unsafe_allow_html=True
            )

            if vlm_results_map:
                total_vent   = sum(len(r.get("entities", [])) for r in vlm_results_map.values())
                total_vrel   = sum(len(r.get("relations", [])) for r in vlm_results_map.values())
                total_vnodes = sum(len(r.get("_kg_nodes", [])) for r in vlm_results_map.values())
                _stat_row([
                    (len(vlm_results_map), "Figures Done",   "#f97316"),
                    (total_vent,           "KG Entities",    "#fbbf24"),
                    (total_vrel,           "KG Relations",   "#fb923c"),
                    (total_vnodes,         "KG Nodes",       "#22c55e"),
                    (len(figures) - len(vlm_results_map), "Remaining", "#6b7280"),
                ])

            def _division_for_fig(fig: ExtractedFigure) -> str:
                all_c = desc_chunks + act_chunks
                best = None
                for c in all_c:
                    if c.page <= fig.page_num:
                        if best is None or c.page > best.page:
                            best = c
                if best: return best.division
                return all_c[0].division if all_c else ""

            fig_labels = [
                f"🖼 {fig.fig_id} · p.{fig.page_num}"
                + (f" [×{fig.image_count}]" if getattr(fig, "image_count", 1) > 1 else "")
                + (f" · {fig.img_type}" if fig.img_type else "")
                + (f": {fig.caption[:40]}" if fig.caption else "")
                for fig in figures
            ]

            col_fsel, col_fres = st.columns([1, 2])

            with col_fsel:
                selected_fig_label = st.selectbox("Select figure", options=fig_labels,
                                                  key="vlm_fig_selector", label_visibility="collapsed")
                selected_fig_idx   = fig_labels.index(selected_fig_label)
                selected_fig       = figures[selected_fig_idx]

                img_count = getattr(selected_fig, "image_count", 1)
                comp_disp = f' · <span style="color:#c084fc;font-family:monospace;font-size:.6rem">🖼×{img_count}</span>' if img_count > 1 else ""
                type_disp = f' · <span style="color:#60a5fa;font-family:monospace;font-size:.6rem">{_e(selected_fig.img_type)}</span>' if selected_fig.img_type else ""

                st.markdown(
                    f'<div class="fig-card"><div class="fig-hdr">'
                    f'🖼 {_e(selected_fig.fig_id)} · p.{selected_fig.page_num}'
                    f'{type_disp}{comp_disp}'
                    f'</div>'
                    f'{"<div class=fig-sum>"+_e(selected_fig.caption)+"</div>" if selected_fig.caption else ""}'
                    f'</div>', unsafe_allow_html=True
                )
                if selected_fig.image:
                    disp = selected_fig.image.copy()
                    disp.thumbnail((340, 280))
                    st.image(disp, use_container_width=False)

                already_done_vlm = selected_fig.fig_id in vlm_results_map
                vlm_btn_label = "🔄 Re-run VLM Pipeline" if already_done_vlm else "🔬 Run 5-Stage VLM Pipeline"
                if st.button(vlm_btn_label, key="vlm_run_btn", use_container_width=True):
                    with st.spinner(f"Running 5-stage VLM on {selected_fig.fig_id}…"):
                        try:
                            res = run_vlm_extraction(
                                selected_fig,
                                _division_for_fig(selected_fig),
                                st.session_state["vlm_model"],
                                pages=pages_list,
                            )
                            vlm_results_map[selected_fig.fig_id] = res
                            st.session_state["vlm_results"] = vlm_results_map
                            st.session_state["kg_output"] = None
                            st.rerun()
                        except Exception as ex:
                            st.error(f"Error: {ex}")

            with col_fres:
                if selected_fig.fig_id in vlm_results_map:
                    r = vlm_results_map[selected_fig.fig_id]

                    s1          = r.get("stage1", {})
                    img_cnt     = r.get("image_count", 1)
                    image_type  = s1.get("image_type", "unknown")
                    img_icon, img_label, _ = IMAGE_TYPE_DISPLAY.get(image_type, ("❓", image_type, "s1-unknown"))
                    composite_note = f" · {img_cnt} sub-panels stitched" if img_cnt > 1 else ""

                    st.markdown(
                        f'<div class="callout-ok">'
                        f'✅ VLM Pipeline complete — {r.get("summary","")}{composite_note}<br>'
                        f'<span style="font-family:monospace;font-size:.65rem">'
                        f'{img_icon} {img_label} · '
                        f'is_cad={s1.get("is_cad",False)} ({s1.get("is_cad_conf",0):.0%}) · '
                        f'discipline={s1.get("discipline","?")} ({s1.get("disc_conf",0):.0%})'
                        f'</span>'
                        f'</div>',
                        unsafe_allow_html=True
                    )

                    if r.get("error"):
                        st.error(r["error"])
                    else:
                        meta = r.get("_kg_meta", {})
                        _stat_row([
                            (len(r.get("entities",[])),  "KG Nodes (S3→S5)",   "#fbbf24"),
                            (len(r.get("relations",[])), "KG Edges (S3→S5)",   "#fb923c"),
                            (meta.get("low_confidence_nodes",0), "Low-Conf Nodes", "#d97706"),
                            (meta.get("skipped_edges",0),        "Skipped Edges",  "#ef4444"),
                            ("✓" if not r.get("parse_error") else "✗", "JSON OK",
                             "#22c55e" if not r.get("parse_error") else "#ef4444"),
                        ])

                        inv_count = len(r.get("stage2", {}).get("inventory", []))
                        reg_count = len(r.get("stage2", {}).get("regions", []))
                        st.caption(f"S2 inventory: {inv_count} items · {reg_count} regions")

                        # ── VLM result tabs — Features tab added ──────────────
                        trace_tab, feat_tab, ent_tab, rel_tab, s2_tab, kg_tab, json_tab = st.tabs([
                            "🔬 Pipeline Trace",
                            "📊 Features",       # NEW tab
                            "🧩 KG Nodes",
                            "🔗 KG Edges",
                            "📦 S2 Inventory",
                            "🗺 KG Raw",
                            "📋 JSON",
                        ])

                        with trace_tab:
                            _render_vlm_pipeline_trace(r.get("stage_trace", []), show_raw=show_raw)

                        # ── NEW: dedicated Features tab ───────────────────────
                        with feat_tab:
                            features = r.get("features", {})
                            if features:
                                st.markdown(
                                    '<div style="font-family:\'JetBrains Mono\',monospace;font-size:.65rem;'
                                    'color:#f97316;text-transform:uppercase;letter-spacing:.08em;margin-bottom:10px">'
                                    '📊 Feature Extraction — extracted during S3 alongside KG construction'
                                    '</div>',
                                    unsafe_allow_html=True
                                )
                                _render_feature_extraction(features)
                            else:
                                st.markdown('<div class="callout-warn">⚠ No feature data in this result. Re-run pipeline to extract features.</div>', unsafe_allow_html=True)

                        with ent_tab:
                            _render_entity_grid(r.get("entities", []), source_label="image")
                        with rel_tab:
                            if r.get("relations"): _render_relation_list(r.get("relations", []))
                            else: st.info("No edges extracted.")
                        with s2_tab:
                            s2_data = r.get("stage2", {})
                            regions   = s2_data.get("regions", [])
                            inventory = s2_data.get("inventory", [])
                            if regions:
                                st.markdown(f"**Regions ({len(regions)})**")
                                st.json(regions)
                            if inventory:
                                st.markdown(f"**Inventory ({len(inventory)} items)**")
                                st.json(inventory[:50])
                                if len(inventory) > 50:
                                    st.caption(f"… +{len(inventory)-50} more items")
                        with kg_tab:
                            st.markdown("**KG Nodes (S5)**")
                            if r.get("_kg_nodes"): st.json(r["_kg_nodes"][:20])
                            else: st.info("No KG nodes.")
                            st.markdown("**KG Edges (S5)**")
                            if r.get("_kg_edges"): st.json(r["_kg_edges"][:20])
                            else: st.info("No KG edges.")
                            if r.get("_low_conf_nodes"):
                                st.markdown("**Low-confidence nodes**")
                                st.json(r["_low_conf_nodes"][:10])
                            if r.get("_skipped_edges"):
                                st.markdown("**Skipped edges**")
                                st.json(r["_skipped_edges"][:10])
                        with json_tab:
                            st.json({
                                "stage1":    r.get("stage1", {}),
                                "stage2":    r.get("stage2", {}),
                                "stage3":    r.get("stage3", {}),
                                "features":  r.get("features", {}),
                                "_kg_meta":  r.get("_kg_meta", {}),
                                "_kg_nodes": r.get("_kg_nodes", []),
                                "_kg_edges": r.get("_kg_edges", []),
                            })
                else:
                    st.markdown('<div class="callout-info">👈 Select a figure and click Run to execute the 5-stage VLM pipeline.</div>', unsafe_allow_html=True)

            if vlm_results_map:
                with st.expander(f"📋 All pipeline results ({len(vlm_results_map)} figures)", expanded=False):
                    for fid, r in vlm_results_map.items():
                        s1 = r.get("stage1", {})
                        img_cnt    = r.get("image_count", 1)
                        image_type = s1.get("image_type", "unknown")
                        img_icon, img_label, _ = IMAGE_TYPE_DISPLAY.get(image_type, ("❓", image_type, "s1-unknown"))
                        with st.expander(
                            f"🖼 {fid} · p.{r.get('page_num','?')}"
                            + (f" [×{img_cnt}]" if img_cnt > 1 else "")
                            + f" · {img_icon} {img_label}"
                            + f" · {s1.get('discipline','?')}"
                            + f" — {len(r.get('entities',[]))} nodes",
                            expanded=False
                        ):
                            if r.get("summary"): st.caption(r["summary"])
                            _render_vlm_pipeline_trace(r.get("stage_trace", []))

    with tab_kg:
        _tab_banner("🗺", "Unified KG Output", "Merged entities + relations from text & image extraction", "#22c55e")

        text_results_list = list(text_results_map.values())
        vlm_results_list  = list(vlm_results_map.values())

        if not text_results_list and not vlm_results_list:
            st.markdown('<div class="callout-info">Extract at least one chunk (LLM tab) or figure (VLM tab) to generate KG output.</div>', unsafe_allow_html=True)
        else:
            _, col_rebuild = st.columns([4, 1])
            with col_rebuild:
                if st.button("🔄 Rebuild KG", use_container_width=True):
                    kg_output = merge_kg_output(text_results_list, vlm_results_list)
                    st.session_state["kg_output"] = kg_output
                    st.rerun()

            if kg_output is None:
                kg_output = merge_kg_output(text_results_list, vlm_results_list)
                st.session_state["kg_output"] = kg_output

            _stat_row([
                (kg_output["entity_count"],   "Total Entities",  "#22c55e"),
                (kg_output["relation_count"], "Total Relations", "#60a5fa"),
                (sum(1 for e in kg_output["entities"] if e.get("_source_file")=="text"),  "From Text",  "#a78bfa"),
                (sum(1 for e in kg_output["entities"] if e.get("_source_file")=="image"), "From Image", "#f97316"),
            ])

            kg_tab1, kg_tab2, kg_tab3 = st.tabs(["🧩 All Entities", "🔗 All Relations", "📥 Download JSON"])
            with kg_tab1:
                _render_entity_grid(kg_output["entities"])
            with kg_tab2:
                if kg_output["relations"]: _render_relation_list(kg_output["relations"])
                else: st.info("No relations yet.")
            with kg_tab3:
                kg_json = json.dumps(kg_output, indent=2, default=str)
                st.code(kg_json[:5000] + ("\n…" if len(kg_json) > 5000 else ""), language="json")
                st.download_button("⬇ Download KG JSON", data=kg_json,
                                   file_name="mep_kg_output.json", mime="application/json")

            st.markdown('<div class="callout-ok">✅ KG output ready — text + image entities merged and deduplicated.</div>', unsafe_allow_html=True)


if __name__ == "__main__":
    main()