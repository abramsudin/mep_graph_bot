import streamlit as st
import base64
import json
import io
import time
from PIL import Image
from openai import OpenAI

# ─── Page config ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="CAD Classifier",
    page_icon="📐",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# ─── Custom CSS ────────────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Space+Mono:wght@400;700&family=DM+Sans:wght@300;400;500;600&display=swap');

*, *::before, *::after { box-sizing: border-box; margin: 0; padding: 0; }

html, body, [data-testid="stAppViewContainer"] {
    background: #0a0a0f;
    color: #e8e8f0;
    font-family: 'DM Sans', sans-serif;
}
[data-testid="stAppViewContainer"] {
    background: radial-gradient(ellipse at 20% 0%, #1a0a2e 0%, #0a0a0f 50%),
                radial-gradient(ellipse at 80% 100%, #0a1a2e 0%, transparent 50%);
    min-height: 100vh;
}
#MainMenu, footer, header { visibility: hidden; }
[data-testid="stToolbar"] { display: none; }

.app-header {
    text-align: center;
    padding: 3rem 2rem 2rem;
    border-bottom: 1px solid rgba(255,255,255,0.06);
    margin-bottom: 2.5rem;
}
.app-header .badge {
    display: inline-block;
    font-family: 'Space Mono', monospace;
    font-size: 0.65rem;
    letter-spacing: 0.2em;
    color: #7b5cf0;
    background: rgba(123,92,240,0.1);
    border: 1px solid rgba(123,92,240,0.3);
    padding: 0.3rem 1rem;
    border-radius: 2rem;
    margin-bottom: 1rem;
}
.app-header h1 {
    font-family: 'Space Mono', monospace;
    font-size: clamp(1.8rem, 4vw, 2.8rem);
    font-weight: 700;
    color: #fff;
    letter-spacing: -0.02em;
    line-height: 1.1;
}
.app-header h1 span { color: #7b5cf0; }
.app-header p { margin-top: 0.75rem; color: #888; font-size: 0.95rem; font-weight: 300; }

.model-section {
    background: rgba(255,255,255,0.02);
    border: 1px solid rgba(255,255,255,0.07);
    border-radius: 16px;
    padding: 1.25rem 1.5rem;
    margin-bottom: 1.5rem;
}
.model-section-title {
    font-family: 'Space Mono', monospace;
    font-size: 0.65rem;
    letter-spacing: 0.2em;
    color: #555;
    text-transform: uppercase;
    margin-bottom: 0.75rem;
}
.model-tag {
    display: inline-block;
    font-family: 'Space Mono', monospace;
    font-size: 0.65rem;
    padding: 0.2rem 0.6rem;
    border-radius: 99px;
    margin-left: 0.5rem;
    vertical-align: middle;
}
.tag-gemini  { background: rgba(66,133,244,0.15); border:1px solid rgba(66,133,244,0.3); color:#60a5fa; }
.tag-gpt     { background: rgba(16,185,129,0.15); border:1px solid rgba(16,185,129,0.3); color:#34d399; }

[data-testid="stFileUploader"] {
    background: rgba(255,255,255,0.02) !important;
    border: 2px dashed rgba(123,92,240,0.3) !important;
    border-radius: 16px !important;
    padding: 2rem !important;
    transition: border-color 0.3s !important;
}
[data-testid="stFileUploader"]:hover { border-color: rgba(123,92,240,0.6) !important; }
[data-testid="stFileUploader"] label { color: #aaa !important; font-family: 'DM Sans', sans-serif !important; }

.card {
    background: rgba(255,255,255,0.03);
    border: 1px solid rgba(255,255,255,0.07);
    border-radius: 16px;
    padding: 1.5rem;
    margin-bottom: 1.25rem;
}
.card-title {
    font-family: 'Space Mono', monospace;
    font-size: 0.7rem;
    letter-spacing: 0.15em;
    color: #666;
    text-transform: uppercase;
    margin-bottom: 1rem;
    padding-bottom: 0.75rem;
    border-bottom: 1px solid rgba(255,255,255,0.05);
}
.verdict-banner {
    border-radius: 16px;
    padding: 2rem;
    margin-bottom: 1.5rem;
    display: flex;
    align-items: center;
    gap: 1.5rem;
}
.verdict-banner.is-cad {
    background: linear-gradient(135deg, rgba(123,92,240,0.15), rgba(59,130,246,0.08));
    border: 1px solid rgba(123,92,240,0.3);
}
.verdict-banner.not-cad {
    background: linear-gradient(135deg, rgba(239,68,68,0.12), rgba(239,68,68,0.04));
    border: 1px solid rgba(239,68,68,0.25);
}
.verdict-banner.uncertain {
    background: linear-gradient(135deg, rgba(245,158,11,0.12), rgba(245,158,11,0.04));
    border: 1px solid rgba(245,158,11,0.3);
}
.verdict-icon { font-size: 2.5rem; }
.verdict-label { font-family: 'Space Mono', monospace; font-size: 0.65rem; letter-spacing: 0.2em; color: #888; margin-bottom: 0.25rem; }
.verdict-value { font-family: 'Space Mono', monospace; font-size: 1.5rem; font-weight: 700; color: #fff; }
.verdict-reason { font-size: 0.85rem; color: #aaa; margin-top: 0.3rem; }

.conf-wrap { margin: 0.5rem 0 1rem; }
.conf-label { display: flex; justify-content: space-between; font-family: 'Space Mono', monospace; font-size: 0.75rem; color: #888; margin-bottom: 0.5rem; }
.conf-label strong { color: #e8e8f0; }
.conf-bar-bg { background: rgba(255,255,255,0.06); border-radius: 99px; height: 6px; overflow: hidden; }
.conf-bar-fill { height: 100%; border-radius: 99px; }
.conf-high  { background: linear-gradient(90deg, #7b5cf0, #3b82f6); }
.conf-mid   { background: linear-gradient(90deg, #f59e0b, #ef4444); }
.conf-low   { background: #ef4444; }

.dim-badge {
    display: inline-flex; align-items: center; gap: 0.5rem;
    padding: 0.4rem 1rem; border-radius: 99px;
    font-family: 'Space Mono', monospace; font-size: 0.85rem; font-weight: 700; margin-bottom: 1rem;
}
.dim-2d { background: rgba(59,130,246,0.15); border: 1px solid rgba(59,130,246,0.35); color: #60a5fa; }
.dim-3d { background: rgba(16,185,129,0.15); border: 1px solid rgba(16,185,129,0.35); color: #34d399; }
.dim-uncertain { background: rgba(245,158,11,0.15); border: 1px solid rgba(245,158,11,0.35); color: #fbbf24; }

/* Discipline badge colors */
.disc-badge {
    display: inline-flex; align-items: center; gap: 0.5rem;
    padding: 0.35rem 0.9rem; border-radius: 99px;
    font-family: 'Space Mono', monospace; font-size: 0.75rem; font-weight: 700; margin-bottom: 0.75rem; margin-right: 0.5rem;
}
.disc-mechanical   { background: rgba(239,68,68,0.15);  border: 1px solid rgba(239,68,68,0.35);  color: #f87171; }
.disc-electrical   { background: rgba(245,158,11,0.15); border: 1px solid rgba(245,158,11,0.35); color: #fbbf24; }
.disc-civil        { background: rgba(16,185,129,0.15); border: 1px solid rgba(16,185,129,0.35); color: #34d399; }
.disc-architectural{ background: rgba(139,92,246,0.15); border: 1px solid rgba(139,92,246,0.35); color: #a78bfa; }
.disc-piping       { background: rgba(59,130,246,0.15); border: 1px solid rgba(59,130,246,0.35); color: #60a5fa; }
.disc-aerospace    { background: rgba(236,72,153,0.15); border: 1px solid rgba(236,72,153,0.35); color: #f472b6; }
.disc-electronics  { background: rgba(6,182,212,0.15);  border: 1px solid rgba(6,182,212,0.35);  color: #22d3ee; }
.disc-structural   { background: rgba(251,146,60,0.15); border: 1px solid rgba(251,146,60,0.35); color: #fb923c; }
.disc-uncertain    { background: rgba(245,158,11,0.15); border: 1px solid rgba(245,158,11,0.35); color: #fbbf24; }

/* Image type badge */
.imgtype-badge {
    display: inline-flex; align-items: center; gap: 0.5rem;
    padding: 0.4rem 1rem; border-radius: 99px;
    font-family: 'Space Mono', monospace; font-size: 0.85rem; font-weight: 700; margin-bottom: 1rem;
    background: rgba(239,68,68,0.15); border: 1px solid rgba(239,68,68,0.35); color: #f87171;
}

/* Summary card */
.summary-grid {
    display: grid;
    grid-template-columns: 1fr 1fr 1fr;
    gap: 1rem;
    margin-top: 0.5rem;
}
.summary-cell {
    background: rgba(255,255,255,0.03);
    border: 1px solid rgba(255,255,255,0.07);
    border-radius: 12px;
    padding: 1rem 1.2rem;
}
.summary-cell-label {
    font-family: 'Space Mono', monospace;
    font-size: 0.6rem;
    letter-spacing: 0.15em;
    color: #555;
    text-transform: uppercase;
    margin-bottom: 0.4rem;
}
.summary-cell-value {
    font-family: 'Space Mono', monospace;
    font-size: 0.95rem;
    font-weight: 700;
    color: #e8e8f0;
}

.meta-row {
    display: flex; justify-content: space-between; align-items: center;
    padding: 0.6rem 0; border-bottom: 1px solid rgba(255,255,255,0.04); font-size: 0.875rem;
}
.meta-row:last-child { border-bottom: none; }
.meta-key { color: #666; font-size: 0.8rem; }
.meta-val { font-family: 'Space Mono', monospace; font-size: 0.8rem; color: #e8e8f0; }

.stage-pill {
    display: inline-flex; align-items: center; gap: 0.5rem;
    font-family: 'Space Mono', monospace; font-size: 0.7rem;
    color: #7b5cf0; background: rgba(123,92,240,0.08);
    border: 1px solid rgba(123,92,240,0.2);
    padding: 0.25rem 0.75rem; border-radius: 99px; margin-bottom: 1rem;
}
.stage-dot {
    width: 6px; height: 6px; border-radius: 50%; background: #7b5cf0;
    animation: pulse 1.5s infinite;
}
@keyframes pulse { 0%, 100% { opacity: 1; } 50% { opacity: 0.3; } }

.retry-badge {
    display: inline-block;
    font-family: 'Space Mono', monospace;
    font-size: 0.65rem;
    color: #f59e0b;
    background: rgba(245,158,11,0.1);
    border: 1px solid rgba(245,158,11,0.25);
    padding: 0.15rem 0.6rem;
    border-radius: 99px;
    margin-left: 0.5rem;
}

/* Feature extraction grid */
.feature-grid {
    display: grid;
    grid-template-columns: 1fr 1fr;
    gap: 0.75rem;
    margin-top: 0.75rem;
    margin-bottom: 1rem;
}
.feature-cell {
    background: rgba(255,255,255,0.02);
    border: 1px solid rgba(255,255,255,0.06);
    border-radius: 10px;
    padding: 0.9rem 1rem;
}
.feature-cell-label {
    font-family: 'Space Mono', monospace;
    font-size: 0.6rem;
    letter-spacing: 0.12em;
    color: #555;
    text-transform: uppercase;
    margin-bottom: 0.5rem;
}
.feature-tag {
    display: inline-block;
    font-family: 'Space Mono', monospace;
    font-size: 0.62rem;
    padding: 0.15rem 0.5rem;
    border-radius: 99px;
    margin: 0.15rem 0.2rem 0.15rem 0;
    background: rgba(123,92,240,0.08);
    border: 1px solid rgba(123,92,240,0.2);
    color: #a78bfa;
}
.feature-tag-none {
    font-family: 'Space Mono', monospace;
    font-size: 0.65rem;
    color: #444;
    font-style: italic;
}

/* Entity-relation card */
.er-section { margin-top: 0.75rem; }
.er-entity-row {
    display: flex; align-items: flex-start; gap: 0.75rem;
    padding: 0.6rem 0;
    border-bottom: 1px solid rgba(255,255,255,0.04);
    font-size: 0.82rem;
}
.er-entity-row:last-child { border-bottom: none; }
.er-entity-name {
    font-family: 'Space Mono', monospace;
    font-size: 0.75rem;
    color: #7b5cf0;
    min-width: 130px;
    flex-shrink: 0;
}
.er-entity-type {
    font-family: 'Space Mono', monospace;
    font-size: 0.62rem;
    padding: 0.1rem 0.45rem;
    border-radius: 99px;
    background: rgba(123,92,240,0.1);
    border: 1px solid rgba(123,92,240,0.2);
    color: #a78bfa;
    white-space: nowrap;
    margin-right: 0.5rem;
    align-self: center;
}
.er-entity-desc { color: #888; font-size: 0.78rem; flex: 1; }

.er-relation-row {
    display: flex; align-items: center; gap: 0.5rem;
    padding: 0.5rem 0;
    border-bottom: 1px solid rgba(255,255,255,0.04);
    font-size: 0.8rem;
    flex-wrap: wrap;
}
.er-relation-row:last-child { border-bottom: none; }
.er-node {
    font-family: 'Space Mono', monospace;
    font-size: 0.72rem;
    color: #e8e8f0;
    background: rgba(255,255,255,0.05);
    border: 1px solid rgba(255,255,255,0.1);
    padding: 0.15rem 0.55rem;
    border-radius: 6px;
}
.er-arrow {
    font-family: 'Space Mono', monospace;
    font-size: 0.65rem;
    color: #3b82f6;
    background: rgba(59,130,246,0.08);
    border: 1px solid rgba(59,130,246,0.2);
    padding: 0.1rem 0.5rem;
    border-radius: 99px;
    white-space: nowrap;
}

.stButton > button {
    background: linear-gradient(135deg, #7b5cf0, #3b82f6) !important;
    color: white !important; border: none !important; border-radius: 10px !important;
    font-family: 'DM Sans', sans-serif !important; font-weight: 600 !important;
    font-size: 0.95rem !important; padding: 0.75rem 2rem !important;
    width: 100% !important; cursor: pointer !important; transition: opacity 0.2s !important;
}
.stButton > button:hover { opacity: 0.85 !important; }

.stExpander {
    background: rgba(255,255,255,0.02) !important;
    border: 1px solid rgba(255,255,255,0.06) !important;
    border-radius: 10px !important;
}
.stSpinner > div { border-top-color: #7b5cf0 !important; }
.stAlert { border-radius: 10px !important; }
.section-divider {
    height: 1px;
    background: linear-gradient(90deg, transparent, rgba(123,92,240,0.3), transparent);
    margin: 2rem 0;
}

[data-testid="stSelectbox"] > div > div {
    background: rgba(255,255,255,0.04) !important;
    border: 1px solid rgba(255,255,255,0.1) !important;
    border-radius: 10px !important;
    color: #e8e8f0 !important;
}
[data-testid="stTextInput"] > div > div > input {
    background: rgba(255,255,255,0.04) !important;
    border: 1px solid rgba(255,255,255,0.1) !important;
    border-radius: 10px !important;
    color: #e8e8f0 !important;
}
[data-testid="stSlider"] > div { padding: 0.5rem 0; }
</style>
""", unsafe_allow_html=True)


# ─── Constants ─────────────────────────────────────────────────────────────────
CONFIDENCE_THRESHOLD = 0.70
MAX_RETRIES = 3


# ─── Model registry ────────────────────────────────────────────────────────────
MODELS = {
    "gemini-2.0-flash-001 (Fast · Recommended)": {
        "id":       "google/gemini-2.0-flash-001",
        "provider": "gemini",
        "note":     "Best speed/accuracy balance for CAD classification",
        "quality":  "good",
    },
    "gemini-2.5-pro (Best Quality)": {
        "id":       "google/gemini-2.5-pro-preview-03-25",
        "provider": "gemini",
        "note":     "Highest accuracy — recommended for ambiguous drawings",
        "quality":  "best",
    },
    "GPT-4o (OpenAI)": {
        "id":       "openai/gpt-4o",
        "provider": "gpt",
        "note":     "Strong vision understanding",
        "quality":  "good",
    },
    "GPT-4o-mini (Not recommended for CAD)": {
        "id":       "openai/gpt-4o-mini",
        "provider": "gpt",
        "note":     "⚠ Lightweight model — lower accuracy on technical drawings",
        "quality":  "weak",
    },
}

PROVIDER_TAG = {
    "gemini": '<span class="model-tag tag-gemini">Gemini</span>',
    "gpt":    '<span class="model-tag tag-gpt">GPT</span>',
}

# ─── Valid classification values ───────────────────────────────────────────────
VALID_DIMENSIONS = {"2D CAD", "3D CAD"}

VALID_DISCIPLINES = {
    "Mechanical",
    "Electrical",
    "Plumbing",
    "Piping / P&ID",
    "HVAC",
    "Fire Protection",
    "Electronics / PCB",
    "Unknown",
}

VALID_IMAGE_TYPES = {
    "Photograph",
    "Flow Diagram",
    "Document Layout",
    "Schematic Diagram",
    "Hand-drawn Sketch",
    "Infographic",
    "Graph / Chart",
    "Screenshot / UI",
    "Map / Site Plan",
    "Other",
}

# ─── Prompts ───────────────────────────────────────────────────────────────────

PROMPT_LEVEL_1 = """
You are a MEP CAD image classifier. Analyze this image carefully.

NEGATIVE indicators (strongly suggest NOT MEP CAD):
- Photographs or photorealistic renders
- Freehand sketches or artistic illustrations
- Architectural floor plans without MEP systems overlaid
- Structural drawings (beams, columns, rebar, foundations)
- Civil drawings (roads, grading, site plans)
- Graphs, charts, or infographics without MEP geometry
- Screenshots of software UIs or hand-drawn diagrams

POSITIVE indicators (suggest MEP CAD):
- Clean geometric lines representing pipes, ducts, conduits, or cables
- Dimension lines with numeric annotations on MEP components
- MEP engineering symbols (HVAC, piping, electrical, plumbing, fire protection)
- Equipment schedules, legends, or a title block with project details

Respond with ONLY compact minified JSON, no spaces, no markdown, no explanation:
{"is_cad":true/false,"confidence":0.00,"reason":"one concise line"}

Confidence must be a float between 0.0 and 1.0 reflecting how certain you are.
"""

PROMPT_LEVEL_1B_NOT_CAD = """
You are an image type classifier for engineering and technical images.
The previous analysis determined this image is NOT a MEP CAD drawing.

Context from previous stage: {stage1_context}

Your task: Identify what TYPE of image this is.

Choose exactly one from this list:
- Photograph            (real-world photo or photorealistic render)
- Flow Diagram          (process flow, P&ID schematic, block diagram, logic flow)
- Document Layout       (text document, report, form, spreadsheet, table)
- Schematic Diagram     (circuit schematic, wiring diagram, single-line diagram)
- Hand-drawn Sketch     (freehand sketch, rough diagram, whiteboard drawing)
- Infographic           (visual summary, poster, data visualization with illustrations)
- Graph / Chart         (bar chart, pie chart, line graph, plot)
- Screenshot / UI       (software screenshot, UI mockup, web page capture)
- Map / Site Plan       (geographic map, site layout, architectural floor plan)
- Other                 (does not fit any above category)

Also assess whether this image, despite not being CAD, still represents an MEP-related
topic (e.g., a photo of an HVAC unit, a hand-drawn piping sketch, a flow diagram of a
water treatment system). Set "is_mep_related" accordingly.

Respond with ONLY compact minified JSON, no spaces, no markdown, no explanation:
{"image_type":"Flow Diagram","image_type_confidence":0.00,"is_mep_related":true/false,"mep_relevance_reason":"brief reason","reason":"one concise line describing what is seen"}
"""

PROMPT_LEVEL_2 = """
You are a MEP CAD dimension classifier. This image is confirmed MEP CAD.
Determine whether it is 2D or 3D CAD.

Context from previous stage: {stage1_context}

2D MEP CAD — key indicators:
- Flat orthographic projections with no depth cues (plan views, elevations, sections)
- Dimension lines and annotations on a single flat plane
- Line-based geometry only — no shading, gradients, or shadows

3D MEP CAD — key indicators:
- Isometric or perspective view showing depth (pipe spools, duct runs, cable trays)
- Visible shading, surface gradients, or material textures on equipment
- BIM-style (Revit/Navisworks) viewport with color-coded MEP systems in 3D space

IMPORTANT: Only output "2D CAD" or "3D CAD" — never "Not CAD" or any other value.

Respond with ONLY compact minified JSON, no spaces, no markdown, no explanation:
{"classification":"2D CAD","confidence":0.00,"reason":"one concise line"}
"""

PROMPT_LEVEL_3_CAD = """
You are an expert MEP diagram analyzer. This image is a confirmed MEP CAD drawing.

Context from previous stages:
{prev_context}

Your task has TWO parts:

PART A — Discipline Classification:
Pick exactly one discipline: Mechanical, Electrical, Plumbing, Piping / P&ID, HVAC,
Fire Protection, Electronics / PCB, Unknown

Discipline confusion pairs to watch for:
- Duct routing, AHUs, diffusers, fans → HVAC, not Mechanical
- Pipe runs with control valves and instrument tags (FT, PT, LT) → Piping / P&ID, not Plumbing
- Water supply, drainage, sanitary lines, fixture symbols → Plumbing, not Piping / P&ID
- Single-line diagrams, bus bars, breakers, kVA/kV tags → Electrical, not Mechanical
- Ladder logic with relay contacts and coils → Electrical, not Mechanical
- Machined parts with GD&T tolerances and bolted assemblies → Mechanical, not Piping / P&ID
- Sprinkler heads, fire mains, suppression systems → Fire Protection, not Plumbing
- PCB traces and component footprints → Electronics / PCB, not Electrical

PART B — Feature Extraction:
Extract the following features from the image:
- components: list of equipment, devices, or physical elements visible (e.g. "pump", "AHU", "valve", "breaker")
- connections: list of connection types visible (e.g. "pipe run", "duct junction", "electrical conduit", "bus bar")
- flow_path: describe the primary flow direction or sequence if discernible (e.g. "inlet → pump → heat exchanger → outlet")
- annotations: list of annotation types present (e.g. "dimension lines", "tag numbers", "flow rates", "pressure ratings")
- flow_indicators: list of flow indicator symbols seen (e.g. "arrows", "flow direction tags", "FT tags", "velocity labels")
- legend_type: describe the legend or symbol key if present (e.g. "line type legend", "equipment schedule", "symbol table", "none")

Only choose "Unknown" discipline if the drawing truly cannot be classified.

Respond with ONLY compact minified JSON, no spaces, no markdown:
{"discipline":"Mechanical","discipline_confidence":0.90,"observed_indicators":["indicator1","indicator2","indicator3"],"reason":"brief reason","components":["pump","valve"],"connections":["pipe run","flanged joint"],"flow_path":"inlet → pump → heat exchanger → outlet","annotations":["tag numbers","flow rates"],"flow_indicators":["arrows","FT tags"],"legend_type":"line type legend"}
"""

PROMPT_LEVEL_3_NON_CAD = """
You are an expert MEP diagram analyzer. This image is NOT a CAD drawing but may still
represent MEP engineering content (photo, flow diagram, schematic, sketch, etc.).

Context from previous stages:
{prev_context}

Your task has TWO parts:

PART A — MEP Discipline Identification:
Even for non-CAD images, identify the MEP discipline if the content is MEP-related.
Pick exactly one: Mechanical, Electrical, Plumbing, Piping / P&ID, HVAC,
Fire Protection, Electronics / PCB, Unknown

If the image has no MEP content at all, use "Unknown" with low confidence.

PART B — Feature Extraction:
Extract the following features as they appear in this type of image:
- components: list of equipment, devices, or elements visible or represented
  (e.g. for a photo: "chiller unit", "cooling tower"; for a flow diagram: "pump symbol", "tank node")
- connections: list of connection types (pipes, wires, arrows, lines, etc.)
- flow_path: describe the primary flow or process sequence if discernible
- annotations: list of labels, text callouts, legends, or annotation types present
- flow_indicators: list of flow indicators (arrows, direction labels, valve symbols, etc.)
- legend_type: describe any legend, key, or symbol reference present (or "none")

Respond with ONLY compact minified JSON, no spaces, no markdown:
{"discipline":"HVAC","discipline_confidence":0.85,"observed_indicators":["indicator1","indicator2"],"reason":"brief reason","components":["AHU","duct","diffuser"],"connections":["duct run","flex connection"],"flow_path":"AHU → supply duct → diffusers → return","annotations":["equipment labels","flow arrows"],"flow_indicators":["directional arrows"],"legend_type":"none"}
"""

PROMPT_LEVEL_4 = """
You are an expert MEP knowledge graph extractor. Analyze this image for entities and relations.

Context from all previous stages:
{prev_context}

Your task: Extract structured entities and relations from this MEP image/diagram.

ENTITIES — identify all meaningful elements:
Each entity should have:
- "id": short unique identifier (e.g. "P1", "V2", "AHU1")
- "name": descriptive name of the element
- "type": category — one of: Equipment, Component, Flow_Element, Control_Element,
  Annotation, Zone, System, Junction, Symbol
- "description": brief description of what it is or does in this diagram

RELATIONS — identify all meaningful connections between entities:
Each relation should have:
- "source": entity id
- "target": entity id
- "relation": type of relationship — e.g. "feeds_into", "controlled_by", "connected_to",
  "branches_from", "returns_to", "supplies", "drains_to", "signals_to", "part_of",
  "annotates", "monitors"
- "label": optional short label describing the medium or connection (e.g. "chilled water", "conduit", "4-20mA signal")

Extract as many meaningful entities and relations as visible. If the image has limited
MEP content, extract what is visible and note it in "extraction_note".

Respond with ONLY compact minified JSON, no spaces, no markdown:
{"entities":[{"id":"P1","name":"Primary Pump","type":"Equipment","description":"Centrifugal pump circulating chilled water"},{"id":"V1","name":"Isolation Valve","type":"Component","description":"Gate valve on pump inlet"}],"relations":[{"source":"V1","target":"P1","relation":"feeds_into","label":"chilled water"},{"source":"P1","target":"HX1","relation":"supplies","label":"chilled water"}],"extraction_note":"Partial view; outlet connections not visible"}
"""


# ─── API helpers ───────────────────────────────────────────────────────────────

def encode_image(image_bytes: bytes) -> str:
    return base64.standard_b64encode(image_bytes).decode("utf-8")


def safe_parse_json(text: str) -> dict:
    text = text.strip()
    for fence in ["```json", "```"]:
        if text.startswith(fence):
            text = text[len(fence):]
    if text.endswith("```"):
        text = text[:-3]
    return json.loads(text.strip())


def call_openrouter(
    api_key: str,
    model_id: str,
    prompt: str,
    b64: str,
    mime: str,
    max_retries: int = MAX_RETRIES,
) -> tuple[dict, str, int]:
    client = OpenAI(
        base_url="https://openrouter.ai/api/v1",
        api_key=api_key,
    )
    last_error = None
    for attempt in range(1, max_retries + 1):
        try:
            response = client.chat.completions.create(
                model=model_id,
                max_tokens=800,
                temperature=0.0,
                messages=[{
                    "role": "user",
                    "content": [
                        {
                            "type": "image_url",
                            "image_url": {"url": f"data:{mime};base64,{b64}"}
                        },
                        {
                            "type": "text",
                            "text": prompt
                        }
                    ]
                }]
            )
            raw = response.choices[0].message.content
            parsed = safe_parse_json(raw)
            return parsed, raw, attempt
        except json.JSONDecodeError as e:
            last_error = f"JSON parse error (attempt {attempt}/{max_retries}): {e}"
        except Exception as e:
            last_error = f"API error (attempt {attempt}/{max_retries}): {e}"
        if attempt < max_retries:
            time.sleep(1.5 * attempt)

    raise RuntimeError(last_error)


def build_context_string(stages: dict) -> str:
    """Build a concise context string from accumulated stage results."""
    parts = []
    if "stage1" in stages:
        s = stages["stage1"]
        parts.append(f"Stage1A (Is CAD?): is_cad={s.get('is_cad')}, confidence={s.get('confidence')}, reason={s.get('reason')}")
    if "stage1b" in stages:
        s = stages["stage1b"]
        parts.append(f"Stage1B (Image Type): image_type={s.get('image_type')}, is_mep_related={s.get('is_mep_related')}, reason={s.get('reason')}")
    if "stage2" in stages:
        s = stages["stage2"]
        parts.append(f"Stage1B (Dimension): classification={s.get('classification')}, confidence={s.get('confidence')}, reason={s.get('reason')}")
    if "stage3" in stages:
        s = stages["stage3"]
        parts.append(f"Stage1C (Discipline): discipline={s.get('discipline')}, confidence={s.get('discipline_confidence')}, reason={s.get('reason')}, components={s.get('components')}, flow_path={s.get('flow_path')}")
    return " | ".join(parts)


# ─── UI helpers ────────────────────────────────────────────────────────────────

def conf_class(v: float) -> str:
    return "conf-high" if v >= CONFIDENCE_THRESHOLD else ("conf-mid" if v >= 0.50 else "conf-low")

def conf_label_text(v: float) -> str:
    if v >= 0.85:   return "HIGH"
    elif v >= 0.70: return "MEDIUM"
    elif v >= 0.50: return "LOW"
    else:           return "VERY LOW"

def render_confidence_bar(label: str, value: float, threshold: float):
    pct = int(value * 100)
    st.markdown(f"""
    <div class="conf-wrap">
      <div class="conf-label">
        <span>{label}</span>
        <strong>{pct}% — {conf_label_text(value)}</strong>
      </div>
      <div class="conf-bar-bg">
        <div class="conf-bar-fill {conf_class(value)}" style="width:{pct}%"></div>
      </div>
      <div style="font-size:0.7rem;color:#555;margin-top:0.3rem;font-family:'Space Mono',monospace;">
        Threshold: {int(threshold*100)}% &nbsp;|&nbsp;
        {"✅ Above threshold" if value >= threshold else "⚠ Below threshold"}
      </div>
    </div>""", unsafe_allow_html=True)


def render_text_row(key: str, val: str):
    st.markdown(f"""
    <div class="meta-row">
      <span class="meta-key">{key}</span>
      <span class="meta-val">{val}</span>
    </div>""", unsafe_allow_html=True)


def discipline_css_class(discipline: str) -> str:
    mapping = {
        "Mechanical":        "disc-mechanical",
        "Electrical":        "disc-electrical",
        "Civil":             "disc-civil",
        "Architectural":     "disc-architectural",
        "Piping / P&ID":     "disc-piping",
        "Aerospace":         "disc-aerospace",
        "Electronics / PCB": "disc-electronics",
        "Structural":        "disc-structural",
    }
    return mapping.get(discipline, "disc-uncertain")


def render_feature_tags(items: list, empty_label: str = "None detected") -> str:
    if not items:
        return f'<span class="feature-tag-none">{empty_label}</span>'
    return "".join(f'<span class="feature-tag">{item}</span>' for item in items)


def render_feature_extraction(data: dict):
    components      = data.get("components", [])
    connections     = data.get("connections", [])
    flow_path       = data.get("flow_path", "")
    annotations     = data.get("annotations", [])
    flow_indicators = data.get("flow_indicators", [])
    legend_type     = data.get("legend_type", "")

    st.markdown(f"""
    <div class="feature-grid">
      <div class="feature-cell">
        <div class="feature-cell-label">⚙ Components</div>
        {render_feature_tags(components)}
      </div>
      <div class="feature-cell">
        <div class="feature-cell-label">🔗 Connections</div>
        {render_feature_tags(connections)}
      </div>
      <div class="feature-cell">
        <div class="feature-cell-label">📝 Annotations</div>
        {render_feature_tags(annotations)}
      </div>
      <div class="feature-cell">
        <div class="feature-cell-label">➡ Flow Indicators</div>
        {render_feature_tags(flow_indicators)}
      </div>
    </div>
    <div style="margin-bottom:0.75rem;">
      <div class="feature-cell-label" style="font-family:'Space Mono',monospace;font-size:0.6rem;letter-spacing:0.12em;color:#555;text-transform:uppercase;margin-bottom:0.4rem;">🔄 Flow Path</div>
      <div style="font-family:'Space Mono',monospace;font-size:0.78rem;color:#a78bfa;padding:0.5rem 0.75rem;background:rgba(123,92,240,0.06);border:1px solid rgba(123,92,240,0.15);border-radius:8px;">
        {flow_path if flow_path else '<span style="color:#444;font-style:italic;">Not discernible</span>'}
      </div>
    </div>
    <div style="margin-bottom:1rem;">
      <div class="feature-cell-label" style="font-family:'Space Mono',monospace;font-size:0.6rem;letter-spacing:0.12em;color:#555;text-transform:uppercase;margin-bottom:0.4rem;">📋 Legend Type</div>
      <div style="font-family:'Space Mono',monospace;font-size:0.78rem;color:#888;padding:0.5rem 0.75rem;background:rgba(255,255,255,0.02);border:1px solid rgba(255,255,255,0.06);border-radius:8px;">
        {legend_type if legend_type else '<span style="color:#444;font-style:italic;">None detected</span>'}
      </div>
    </div>
    """, unsafe_allow_html=True)


def render_entity_relation(data: dict):
    entities  = data.get("entities", [])
    relations = data.get("relations", [])
    note      = data.get("extraction_note", "")

    if note:
        st.markdown(f'<div style="font-size:0.75rem;color:#555;font-style:italic;margin-bottom:0.75rem;">📌 {note}</div>', unsafe_allow_html=True)

    st.markdown('<div class="card-title" style="margin-top:0.5rem;">🔷 Entities</div>', unsafe_allow_html=True)
    if entities:
        st.markdown('<div class="er-section">', unsafe_allow_html=True)
        for ent in entities:
            st.markdown(f"""
            <div class="er-entity-row">
              <span class="er-entity-name">{ent.get('id','?')} · {ent.get('name','?')}</span>
              <span class="er-entity-type">{ent.get('type','?')}</span>
              <span class="er-entity-desc">{ent.get('description','')}</span>
            </div>""", unsafe_allow_html=True)
        st.markdown('</div>', unsafe_allow_html=True)
    else:
        st.markdown('<span style="color:#444;font-size:0.8rem;font-style:italic;">No entities extracted.</span>', unsafe_allow_html=True)

    st.markdown('<div class="card-title" style="margin-top:1rem;">🔗 Relations</div>', unsafe_allow_html=True)
    if relations:
        st.markdown('<div class="er-section">', unsafe_allow_html=True)
        for rel in relations:
            label_html = f'<span class="er-arrow">{rel.get("label","")}</span>' if rel.get("label") else ""
            st.markdown(f"""
            <div class="er-relation-row">
              <span class="er-node">{rel.get('source','?')}</span>
              <span style="color:#555;font-size:0.7rem;">──</span>
              <span class="er-arrow">{rel.get('relation','?')}</span>
              <span style="color:#555;font-size:0.7rem;">──▶</span>
              <span class="er-node">{rel.get('target','?')}</span>
              {label_html}
            </div>""", unsafe_allow_html=True)
        st.markdown('</div>', unsafe_allow_html=True)
    else:
        st.markdown('<span style="color:#444;font-size:0.8rem;font-style:italic;">No relations extracted.</span>', unsafe_allow_html=True)


# ─── Shared helpers for non-CAD stages 1C + 1D ────────────────────────────────

def run_stage_1c_non_cad(api_key, model_id, b64, mime, retry_count, stage_results, threshold):
    """Run Stage 1C (Discipline + Features) for non-CAD images and render results."""
    st.markdown("""
    <div class="stage-pill"><span class="stage-dot"></span>STAGE 1C · Discipline + Feature Extraction</div>
    """, unsafe_allow_html=True)

    ctx3 = build_context_string(stage_results)
    prompt_l3 = PROMPT_LEVEL_3_NON_CAD.replace("{prev_context}", ctx3)

    with st.spinner("Identifying MEP discipline and extracting features…"):
        try:
            l3, raw3, attempts3 = call_openrouter(
                api_key, model_id, prompt_l3, b64, mime, max_retries=retry_count
            )
        except RuntimeError as e:
            st.error(f"Stage 1C failed after {retry_count} attempts: {e}")
            return None

    stage_results["stage3"] = l3

    discipline          = l3.get("discipline", "Unknown")
    disc_conf           = float(l3.get("discipline_confidence", 0.0))
    l3_reason           = l3.get("reason", "—")
    observed_indicators = l3.get("observed_indicators", [])
    is_uncertain_disc   = disc_conf < threshold or discipline == "Unknown"

    retry_badge3 = (
        f'<span class="retry-badge">↻ {attempts3} attempt{"s" if attempts3 > 1 else ""}</span>'
        if attempts3 > 1 else ""
    )

    disc_css  = "disc-uncertain" if is_uncertain_disc else discipline_css_class(discipline)
    disc_disp = "Uncertain" if is_uncertain_disc else discipline
    st.markdown(f'<div class="disc-badge {disc_css}">◈ {disc_disp} {retry_badge3}</div>', unsafe_allow_html=True)
    render_confidence_bar("Discipline Confidence", disc_conf, threshold)

    indicators_html = "".join(
        f'<span style="display:inline-block;font-family:\'Space Mono\',monospace;font-size:0.65rem;'
        f'padding:0.2rem 0.6rem;border-radius:99px;margin:0.2rem 0.3rem 0.2rem 0;'
        f'background:rgba(123,92,240,0.08);border:1px solid rgba(123,92,240,0.2);color:#a78bfa;">'
        f'{ind}</span>'
        for ind in observed_indicators
    ) if observed_indicators else ""

    st.markdown(f"""
    <div style="margin-bottom:0.75rem;">{indicators_html}</div>
    <div style="font-size:0.8rem;color:#666;font-style:italic;margin-bottom:1rem;">{l3_reason}</div>
    """, unsafe_allow_html=True)

    st.markdown('<div class="card-title" style="margin-top:0.5rem;">📊 Feature Extraction</div>', unsafe_allow_html=True)
    render_feature_extraction(l3)

    with st.expander("Raw JSON — Stage 1C (Discipline + Features)"):
        st.json(l3)

    return l3, disc_disp, disc_conf


def run_stage_1d(api_key, model_id, b64, mime, retry_count, stage_results):
    """Run Stage 1D (Entity-Relation Extraction) and render results."""
    st.markdown("""
    <div class="stage-pill"><span class="stage-dot"></span>STAGE 1D · Entities & Relations</div>
    """, unsafe_allow_html=True)

    ctx4 = build_context_string(stage_results)
    prompt_l4 = PROMPT_LEVEL_4.replace("{prev_context}", ctx4)

    with st.spinner("Extracting entities and relations…"):
        try:
            l4, raw4, attempts4 = call_openrouter(
                api_key, model_id, prompt_l4, b64, mime, max_retries=retry_count
            )
        except RuntimeError as e:
            st.error(f"Stage 1D failed after {retry_count} attempts: {e}")
            return None

    retry_badge4 = (
        f'<span class="retry-badge">↻ {attempts4} attempt{"s" if attempts4 > 1 else ""}</span>'
        if attempts4 > 1 else ""
    )
    st.markdown(
        f'<div style="margin-bottom:0.5rem;font-family:\'Space Mono\',monospace;font-size:0.65rem;color:#555;">'
        f'ENTITY-RELATION GRAPH {retry_badge4}</div>',
        unsafe_allow_html=True
    )

    st.markdown('<div class="card">', unsafe_allow_html=True)
    render_entity_relation(l4)
    st.markdown('</div>', unsafe_allow_html=True)

    with st.expander("Raw JSON — Stage 1D (Entities & Relations)"):
        st.json(l4)

    return l4


# ─── Main ──────────────────────────────────────────────────────────────────────

def main():
    st.markdown("""
    <div class="app-header">
      <div class="badge">◈ 4-STAGE MEP CLASSIFICATION ENGINE</div>
      <h1>CAD <span>Classifier</span></h1>
      <p>Is it CAD? · What dimension? · Discipline + Features · Entities & Relations — Powered by OpenRouter</p>
    </div>
    """, unsafe_allow_html=True)

    # ── Credentials + model selector ──────────────────────────────────────────
    col_key, col_model = st.columns([1, 1], gap="large")

    with col_key:
        st.markdown('<div class="model-section"><div class="model-section-title">🔑 OpenRouter API Key</div>', unsafe_allow_html=True)
        api_key = st.text_input(
            "OpenRouter API Key",
            type="password",
            placeholder="sk-or-v1-...",
            label_visibility="collapsed",
            help="Get your key at openrouter.ai"
        )
        st.markdown(
            '<div style="font-size:0.75rem;color:#555;margin-top:0.5rem">'
            'Get a free key at <a href="https://openrouter.ai" target="_blank" style="color:#7b5cf0">openrouter.ai</a>'
            '</div></div>',
            unsafe_allow_html=True
        )

    with col_model:
        st.markdown('<div class="model-section"><div class="model-section-title">🤖 Vision Model</div>', unsafe_allow_html=True)
        model_name = st.selectbox(
            "Model",
            options=list(MODELS.keys()),
            label_visibility="collapsed",
            index=0,
        )
        meta = MODELS[model_name]
        tag  = PROVIDER_TAG[meta["provider"]]
        note_color = "#f59e0b" if meta["quality"] == "weak" else "#555"
        st.markdown(
            f'<div style="font-size:0.75rem;color:{note_color};margin-top:0.5rem">'
            f'{tag} <span style="margin-left:0.25rem">{meta["note"]}</span>'
            f'</div>'
            f'<div style="font-family:monospace;font-size:0.65rem;color:#444;margin-top:0.3rem">{meta["id"]}</div>'
            f'</div>',
            unsafe_allow_html=True
        )

    # ── Advanced settings ──────────────────────────────────────────────────────
    with st.expander("⚙ Advanced settings"):
        threshold = st.slider(
            "Confidence threshold (below = flagged as uncertain)",
            min_value=0.40, max_value=0.95,
            value=CONFIDENCE_THRESHOLD, step=0.05, format="%.2f",
        )
        retry_count = st.slider(
            "Max retries on failure",
            min_value=1, max_value=5, value=MAX_RETRIES, step=1,
        )

    st.markdown("<div style='height:0.5rem'></div>", unsafe_allow_html=True)

    # ── Upload ─────────────────────────────────────────────────────────────────
    uploaded = st.file_uploader(
        "Drop your CAD image here",
        type=["png", "jpg", "jpeg", "webp", "bmp"],
        help="Supported: PNG, JPG, JPEG, WEBP, BMP"
    )

    if not uploaded:
        st.markdown("""
        <div style="text-align:center;padding:3rem;color:#444;">
          <div style="font-size:3rem;margin-bottom:1rem;">📐</div>
          <div style="font-family:'Space Mono',monospace;font-size:0.8rem;letter-spacing:0.1em;">
            Upload an engineering drawing to begin classification
          </div>
          <div style="margin-top:1rem;color:#333;font-size:0.75rem;">
            Pipeline: Is it CAD? · Image Type (if not CAD) · Dimension (if CAD) · Discipline + Features · Entities & Relations
          </div>
        </div>""", unsafe_allow_html=True)
        return

    # ── Image preview + run button ─────────────────────────────────────────────
    col_img, col_right = st.columns([1, 1], gap="large")

    with col_img:
        st.markdown('<div class="card"><div class="card-title">📎 Uploaded Image</div>', unsafe_allow_html=True)
        img_bytes = uploaded.read()
        image = Image.open(io.BytesIO(img_bytes))
        st.image(image, use_container_width=True)
        w, h = image.size
        st.markdown(f"""
        <div class="meta-row" style="margin-top:0.75rem">
          <span class="meta-key">Filename</span><span class="meta-val">{uploaded.name}</span>
        </div>
        <div class="meta-row">
          <span class="meta-key">Dimensions</span><span class="meta-val">{w} × {h} px</span>
        </div>
        <div class="meta-row">
          <span class="meta-key">Format</span><span class="meta-val">{image.format or uploaded.type}</span>
        </div>
        <div class="meta-row">
          <span class="meta-key">Model</span><span class="meta-val">{meta["id"].split("/")[-1]}</span>
        </div>
        <div class="meta-row">
          <span class="meta-key">Threshold</span><span class="meta-val">{int(threshold*100)}%</span>
        </div>
        </div>""", unsafe_allow_html=True)

    with col_right:
        st.markdown('<div style="height:0.5rem"></div>', unsafe_allow_html=True)
        run_btn = st.button("▶  Run Full Classification")

        if not run_btn:
            st.markdown("""
            <div style="padding:2rem;text-align:center;color:#555;font-size:0.85rem;">
              Press <strong style="color:#7b5cf0">Run Full Classification</strong> to run the
              pipeline:<br><br>
              <span style="color:#888">1A. Is it CAD?</span><br>
              <span style="color:#888">1B (CAD). Dimension (2D / 3D)</span><br>
              <span style="color:#888">1B (Not CAD). Image Type classification</span><br>
              <span style="color:#888">1C. Discipline + Feature Extraction</span><br>
              <span style="color:#888">1D. Entities & Relations</span>
            </div>""", unsafe_allow_html=True)
            return

        if not api_key:
            st.error("Please enter your OpenRouter API key.")
            return

        mime_map = {
            "png": "image/png", "jpg": "image/jpeg",
            "jpeg": "image/jpeg", "webp": "image/webp", "bmp": "image/bmp",
        }
        ext      = uploaded.name.rsplit(".", 1)[-1].lower()
        mime     = mime_map.get(ext, "image/jpeg")
        b64      = encode_image(img_bytes)
        model_id = meta["id"]

        # Accumulated context passed between stages
        stage_results = {}

        # ══════════════════════════════════════════════════════════════════════
        # STAGE 1A — Is it CAD?
        # ══════════════════════════════════════════════════════════════════════
        st.markdown("""
        <div class="stage-pill"><span class="stage-dot"></span>STAGE 1A · Q1: Is it CAD?</div>
        """, unsafe_allow_html=True)

        with st.spinner("Checking for CAD signals…"):
            try:
                l1, raw1, attempts1 = call_openrouter(
                    api_key, model_id, PROMPT_LEVEL_1, b64, mime, max_retries=retry_count
                )
            except RuntimeError as e:
                st.error(f"Stage 1A failed after {retry_count} attempts: {e}")
                return

        stage_results["stage1"] = l1

        is_cad    = l1.get("is_cad", False)
        l1_conf   = float(l1.get("confidence", 0.0))
        l1_reason = l1.get("reason", "—")

        # ── Stage 1A verdict display ───────────────────────────────────────
        # Only show "uncertain" banner when confidence is so low the model
        # genuinely cannot decide between CAD and non-CAD (< 0.40 hardcoded).
        # A confident non-CAD result (is_cad=False, high confidence) is NOT
        # uncertain — it just routes to the non-CAD branch.
        HARD_UNCERTAIN_THRESHOLD = 0.40
        is_truly_uncertain_1a = l1_conf < HARD_UNCERTAIN_THRESHOLD

        if is_truly_uncertain_1a:
            banner_cls, verdict_icon, verdict_text = "uncertain", "⚠️", "Uncertain"
        elif is_cad:
            banner_cls, verdict_icon, verdict_text = "is-cad",   "✅", "CAD"
        else:
            banner_cls, verdict_icon, verdict_text = "not-cad",  "❌", "Not CAD"

        retry_badge = (
            f'<span class="retry-badge">↻ {attempts1} attempt{"s" if attempts1 > 1 else ""}</span>'
            if attempts1 > 1 else ""
        )

        st.markdown(f"""
        <div class="verdict-banner {banner_cls}">
          <div class="verdict-icon">{verdict_icon}</div>
          <div>
            <div class="verdict-label">STAGE 1A — IS IT CAD? {retry_badge}</div>
            <div class="verdict-value">{verdict_text}</div>
            <div class="verdict-reason">{l1_reason}</div>
          </div>
        </div>""", unsafe_allow_html=True)

        render_confidence_bar("Detection Confidence", l1_conf, threshold)

        # Stop only when the model truly cannot decide at all
        if is_truly_uncertain_1a:
            st.markdown(f"""
            <div class="card" style="border-color:rgba(245,158,11,0.3);background:rgba(245,158,11,0.05)">
              <div class="card-title">⚠ UNCERTAIN — HUMAN REVIEW REQUIRED</div>
              <p style="font-size:0.9rem;color:#aaa;">
                Confidence <strong style="color:#fbbf24">{int(l1_conf*100)}%</strong>
                is extremely low — the model cannot determine whether this is CAD or not.
                Try a higher-quality model or review manually.
              </p>
            </div>""", unsafe_allow_html=True)
            with st.expander("Raw JSON — Stage 1A"):
                st.json(l1)
            return

        st.markdown('<div class="section-divider"></div>', unsafe_allow_html=True)

        # ══════════════════════════════════════════════════════════════════════
        # BRANCH A: Not CAD → Stage 1B (Image Type) → 1C → 1D
        # ══════════════════════════════════════════════════════════════════════
        if not is_cad:
            # ── Stage 1B: Image Type Classification ───────────────────────────
            st.markdown("""
            <div class="stage-pill"><span class="stage-dot"></span>STAGE 1B · Image Type Classification</div>
            """, unsafe_allow_html=True)

            ctx = build_context_string(stage_results)
            prompt_1b = PROMPT_LEVEL_1B_NOT_CAD.replace("{stage1_context}", ctx)

            with st.spinner("Identifying image type…"):
                try:
                    l1b, raw1b, attempts1b = call_openrouter(
                        api_key, model_id, prompt_1b, b64, mime, max_retries=retry_count
                    )
                except RuntimeError as e:
                    st.error(f"Stage 1B failed after {retry_count} attempts: {e}")
                    with st.expander("Raw JSON — Stage 1A"):
                        st.json(l1)
                    return

            stage_results["stage1b"] = l1b

            image_type     = l1b.get("image_type", "Other")
            imgtype_conf   = float(l1b.get("image_type_confidence", 0.0))
            is_mep_related = l1b.get("is_mep_related", False)
            mep_rel_reason = l1b.get("mep_relevance_reason", "—")
            l1b_reason     = l1b.get("reason", "—")

            if image_type not in VALID_IMAGE_TYPES:
                image_type = "Other"

            retry_badge_1b = (
                f'<span class="retry-badge">↻ {attempts1b} attempt{"s" if attempts1b > 1 else ""}</span>'
                if attempts1b > 1 else ""
            )

            mep_indicator = (
                '<span style="font-family:\'Space Mono\',monospace;font-size:0.65rem;padding:0.15rem 0.5rem;'
                'border-radius:99px;background:rgba(16,185,129,0.1);border:1px solid rgba(16,185,129,0.3);'
                'color:#34d399;margin-left:0.5rem;">MEP-Related ✓</span>'
                if is_mep_related else
                '<span style="font-family:\'Space Mono\',monospace;font-size:0.65rem;padding:0.15rem 0.5rem;'
                'border-radius:99px;background:rgba(100,100,100,0.1);border:1px solid rgba(100,100,100,0.3);'
                'color:#666;margin-left:0.5rem;">Non-MEP</span>'
            )

            st.markdown(f"""
            <div class="imgtype-badge">🖼 {image_type} {retry_badge_1b}</div>
            {mep_indicator}
            <div style="font-size:0.82rem;color:#888;margin:0.75rem 0 0.5rem;">{l1b_reason}</div>
            <div style="font-size:0.78rem;color:#555;font-style:italic;margin-bottom:1rem;">MEP relevance: {mep_rel_reason}</div>
            """, unsafe_allow_html=True)

            render_confidence_bar("Image Type Confidence", imgtype_conf, threshold)

            with st.expander("Raw JSON — Stage 1A"):
                st.json(l1)
            with st.expander("Raw JSON — Stage 1B (Image Type)"):
                st.json(l1b)

            st.markdown('<div class="section-divider"></div>', unsafe_allow_html=True)

            # ── Stage 1C: Discipline + Features (always runs for non-CAD) ────
            result_1c = run_stage_1c_non_cad(
                api_key, model_id, b64, mime, retry_count, stage_results, threshold
            )
            if result_1c is None:
                return
            l3, disc_disp, disc_conf = result_1c

            st.markdown('<div class="section-divider"></div>', unsafe_allow_html=True)

            # ── Stage 1D: Entity-Relation Extraction ──────────────────────────
            l4 = run_stage_1d(api_key, model_id, b64, mime, retry_count, stage_results)
            if l4 is None:
                return

            st.markdown('<div class="section-divider"></div>', unsafe_allow_html=True)

            # ── Non-CAD Summary ───────────────────────────────────────────────
            st.markdown(f"""
            <div class="card" style="border-color:rgba(123,92,240,0.3);background:rgba(123,92,240,0.05)">
              <div class="card-title">🏁 FULL CLASSIFICATION SUMMARY (Non-CAD)</div>
              <div class="summary-grid">
                <div class="summary-cell">
                  <div class="summary-cell-label">Q1 · Is it CAD?</div>
                  <div class="summary-cell-value">Not CAD ❌</div>
                  <div style="font-size:0.7rem;color:#555;margin-top:0.3rem;font-family:'Space Mono',monospace;">conf {int(l1_conf*100)}%</div>
                </div>
                <div class="summary-cell">
                  <div class="summary-cell-label">Q2 · Image Type</div>
                  <div class="summary-cell-value">{image_type}</div>
                  <div style="font-size:0.7rem;color:#555;margin-top:0.3rem;font-family:'Space Mono',monospace;">conf {int(imgtype_conf*100)}%</div>
                </div>
                <div class="summary-cell">
                  <div class="summary-cell-label">Q3 · Discipline</div>
                  <div class="summary-cell-value">{disc_disp}</div>
                  <div style="font-size:0.7rem;color:#555;margin-top:0.3rem;font-family:'Space Mono',monospace;">conf {int(disc_conf*100)}%</div>
                </div>
              </div>
            </div>""", unsafe_allow_html=True)
            return

        # ══════════════════════════════════════════════════════════════════════
        # BRANCH B: CAD → Stage 1B (Dimension) → 1C → 1D
        # ══════════════════════════════════════════════════════════════════════
        st.markdown("""
        <div class="stage-pill"><span class="stage-dot"></span>STAGE 1B · Q2: What Dimension?</div>
        """, unsafe_allow_html=True)

        ctx2 = build_context_string(stage_results)
        prompt_l2 = PROMPT_LEVEL_2.replace("{stage1_context}", ctx2)

        with st.spinner("Classifying drawing dimension (2D vs 3D)…"):
            try:
                l2, raw2, attempts2 = call_openrouter(
                    api_key, model_id, prompt_l2, b64, mime, max_retries=retry_count
                )
            except RuntimeError as e:
                st.error(f"Stage 1B failed after {retry_count} attempts: {e}")
                with st.expander("Raw JSON — Stage 1A"):
                    st.json(l1)
                return

        stage_results["stage2"] = l2

        classification  = l2.get("classification", "Unknown")
        l2_conf         = float(l2.get("confidence", 0.0))
        l2_reason       = l2.get("reason", "—")

        if classification not in VALID_DIMENSIONS:
            classification = "Unknown"

        is_uncertain_1b = l2_conf < threshold or classification == "Unknown"

        retry_badge2 = (
            f'<span class="retry-badge">↻ {attempts2} attempt{"s" if attempts2 > 1 else ""}</span>'
            if attempts2 > 1 else ""
        )

        if is_uncertain_1b:
            dim_cls, dim_icon, display_cls = "dim-uncertain", "?", classification if classification != "Unknown" else "Uncertain"
        elif "2D" in classification:
            dim_cls, dim_icon, display_cls = "dim-2d", "▭", classification
        else:
            dim_cls, dim_icon, display_cls = "dim-3d", "⬡", classification

        st.markdown(
            f'<div class="dim-badge {dim_cls}">{dim_icon} {display_cls} {retry_badge2}</div>',
            unsafe_allow_html=True
        )
        render_confidence_bar("Dimension Confidence", l2_conf, threshold)

        if is_uncertain_1b:
            st.markdown(f"""
            <div class="card" style="border-color:rgba(245,158,11,0.3);background:rgba(245,158,11,0.05)">
              <div class="card-title">⚠ UNCERTAIN — STAGE 1B</div>
              <p style="font-size:0.9rem;color:#aaa;">
                Dimension confidence {int(l2_conf*100)}% below threshold. Auto-routing paused.
                Try <strong style="color:#a78bfa">gemini-2.5-pro</strong>.
              </p>
            </div>""", unsafe_allow_html=True)
            with st.expander("Raw JSON — Stage 1A"):
                st.json(l1)
            with st.expander("Raw JSON — Stage 1B"):
                st.json(l2)
            return

        st.markdown('<div class="section-divider"></div>', unsafe_allow_html=True)

        # ══════════════════════════════════════════════════════════════════════
        # STAGE 1C — Discipline + Feature Extraction (CAD)
        # ══════════════════════════════════════════════════════════════════════
        st.markdown("""
        <div class="stage-pill"><span class="stage-dot"></span>STAGE 1C · Q3: Discipline + Feature Extraction</div>
        """, unsafe_allow_html=True)

        ctx3 = build_context_string(stage_results)
        prompt_l3 = PROMPT_LEVEL_3_CAD.replace("{prev_context}", ctx3)

        with st.spinner("Identifying discipline and extracting features…"):
            try:
                l3, raw3, attempts3 = call_openrouter(
                    api_key, model_id, prompt_l3, b64, mime, max_retries=retry_count
                )
            except RuntimeError as e:
                st.error(f"Stage 1C failed after {retry_count} attempts: {e}")
                with st.expander("Raw JSON — Stage 1A"):
                    st.json(l1)
                with st.expander("Raw JSON — Stage 1B"):
                    st.json(l2)
                return

        stage_results["stage3"] = l3

        discipline          = l3.get("discipline", "Unknown")
        disc_conf           = float(l3.get("discipline_confidence", 0.0))
        l3_reason           = l3.get("reason", "—")
        observed_indicators = l3.get("observed_indicators", [])

        if discipline not in VALID_DISCIPLINES:
            discipline = "Unknown"

        is_uncertain_disc = disc_conf < threshold or discipline == "Unknown"

        retry_badge3 = (
            f'<span class="retry-badge">↻ {attempts3} attempt{"s" if attempts3 > 1 else ""}</span>'
            if attempts3 > 1 else ""
        )

        disc_css  = "disc-uncertain" if is_uncertain_disc else discipline_css_class(discipline)
        disc_disp = "Uncertain" if is_uncertain_disc else discipline

        st.markdown(
            f'<div class="disc-badge {disc_css}">◈ {disc_disp} {retry_badge3}</div>',
            unsafe_allow_html=True
        )
        render_confidence_bar("Discipline Confidence", disc_conf, threshold)

        indicators_html = "".join(
            f'<span style="display:inline-block;font-family:\'Space Mono\',monospace;font-size:0.65rem;'
            f'padding:0.2rem 0.6rem;border-radius:99px;margin:0.2rem 0.3rem 0.2rem 0;'
            f'background:rgba(123,92,240,0.08);border:1px solid rgba(123,92,240,0.2);color:#a78bfa;">'
            f'{ind}</span>'
            for ind in observed_indicators
        ) if observed_indicators else ""

        st.markdown(f"""
        <div style="margin-bottom:0.75rem;">{indicators_html}</div>
        <div style="font-size:0.8rem;color:#666;font-style:italic;margin-bottom:1rem;">{l3_reason}</div>
        """, unsafe_allow_html=True)

        st.markdown('<div class="card-title" style="margin-top:0.5rem;">📊 Feature Extraction</div>', unsafe_allow_html=True)
        render_feature_extraction(l3)

        with st.expander("Raw JSON — Stage 1C (Discipline + Features)"):
            st.json(l3)

        st.markdown('<div class="section-divider"></div>', unsafe_allow_html=True)

        # ══════════════════════════════════════════════════════════════════════
        # STAGE 1D — Entity-Relation Extraction
        # ══════════════════════════════════════════════════════════════════════
        l4 = run_stage_1d(api_key, model_id, b64, mime, retry_count, stage_results)
        if l4 is None:
            with st.expander("Raw JSON — Stage 1A"):
                st.json(l1)
            with st.expander("Raw JSON — Stage 1B"):
                st.json(l2)
            with st.expander("Raw JSON — Stage 1C"):
                st.json(l3)
            return

        st.markdown('<div class="section-divider"></div>', unsafe_allow_html=True)

        # ══════════════════════════════════════════════════════════════════════
        # FINAL SUMMARY CARD (CAD)
        # ══════════════════════════════════════════════════════════════════════
        st.markdown(f"""
        <div class="card" style="border-color:rgba(123,92,240,0.3);background:rgba(123,92,240,0.05)">
          <div class="card-title">🏁 FULL CLASSIFICATION SUMMARY</div>
          <div class="summary-grid">
            <div class="summary-cell">
              <div class="summary-cell-label">Q1 · Is it CAD?</div>
              <div class="summary-cell-value">CAD ✅</div>
              <div style="font-size:0.7rem;color:#555;margin-top:0.3rem;font-family:'Space Mono',monospace;">conf {int(l1_conf*100)}%</div>
            </div>
            <div class="summary-cell">
              <div class="summary-cell-label">Q2 · Dimension</div>
              <div class="summary-cell-value">{display_cls}</div>
              <div style="font-size:0.7rem;color:#555;margin-top:0.3rem;font-family:'Space Mono',monospace;">conf {int(l2_conf*100)}%</div>
            </div>
            <div class="summary-cell">
              <div class="summary-cell-label">Q3 · Discipline</div>
              <div class="summary-cell-value">{disc_disp}</div>
              <div style="font-size:0.7rem;color:#555;margin-top:0.3rem;font-family:'Space Mono',monospace;">conf {int(disc_conf*100)}%</div>
            </div>
          </div>
        </div>""", unsafe_allow_html=True)

        # ── Raw JSON expanders ─────────────────────────────────────────────────
        with st.expander("Raw JSON — Stage 1A (Is it CAD?)"):
            st.json(l1)
        with st.expander("Raw JSON — Stage 1B (Dimension)"):
            st.json(l2)
        with st.expander("Raw JSON — Stage 1C (Discipline + Features)"):
            st.json(l3)
        with st.expander("Raw JSON — Stage 1D (Entities & Relations)"):
            st.json(l4)


if __name__ == "__main__":
    main()
