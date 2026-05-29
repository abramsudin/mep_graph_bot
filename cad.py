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

/* ── Stage 1D: Components & Relationships ── */
.comp-table {
    width: 100%;
    border-collapse: collapse;
    font-size: 0.82rem;
    margin-bottom: 1.25rem;
}
.comp-table thead tr {
    border-bottom: 1px solid rgba(123,92,240,0.3);
}
.comp-table thead th {
    font-family: 'Space Mono', monospace;
    font-size: 0.6rem;
    letter-spacing: 0.15em;
    color: #7b5cf0;
    text-transform: uppercase;
    padding: 0.5rem 0.75rem;
    text-align: left;
    font-weight: 700;
}
.comp-table tbody tr {
    border-bottom: 1px solid rgba(255,255,255,0.04);
    transition: background 0.15s;
}
.comp-table tbody tr:hover { background: rgba(123,92,240,0.05); }
.comp-table tbody td {
    padding: 0.55rem 0.75rem;
    color: #ccc;
    vertical-align: top;
}
.comp-table tbody td:first-child {
    font-family: 'Space Mono', monospace;
    color: #e8e8f0;
    font-size: 0.78rem;
}
.comp-type-badge {
    display: inline-block;
    font-family: 'Space Mono', monospace;
    font-size: 0.58rem;
    padding: 0.15rem 0.5rem;
    border-radius: 99px;
    background: rgba(123,92,240,0.12);
    border: 1px solid rgba(123,92,240,0.25);
    color: #a78bfa;
}
.comp-count-badge {
    display: inline-block;
    font-family: 'Space Mono', monospace;
    font-size: 0.65rem;
    font-weight: 700;
    padding: 0.1rem 0.55rem;
    border-radius: 99px;
    background: rgba(59,130,246,0.12);
    border: 1px solid rgba(59,130,246,0.25);
    color: #60a5fa;
}
.rel-table {
    width: 100%;
    border-collapse: collapse;
    font-size: 0.82rem;
    margin-bottom: 1rem;
}
.rel-table thead tr {
    border-bottom: 1px solid rgba(16,185,129,0.3);
}
.rel-table thead th {
    font-family: 'Space Mono', monospace;
    font-size: 0.6rem;
    letter-spacing: 0.15em;
    color: #34d399;
    text-transform: uppercase;
    padding: 0.5rem 0.75rem;
    text-align: left;
    font-weight: 700;
}
.rel-table tbody tr {
    border-bottom: 1px solid rgba(255,255,255,0.04);
    transition: background 0.15s;
}
.rel-table tbody tr:hover { background: rgba(16,185,129,0.04); }
.rel-table tbody td {
    padding: 0.55rem 0.75rem;
    color: #ccc;
    vertical-align: middle;
}
.rel-from { font-family: 'Space Mono', monospace; color: #60a5fa; font-size: 0.75rem; }
.rel-arrow {
    display: inline-block;
    padding: 0.1rem 0.5rem;
    border-radius: 99px;
    font-family: 'Space Mono', monospace;
    font-size: 0.65rem;
    font-weight: 700;
    background: rgba(16,185,129,0.12);
    border: 1px solid rgba(16,185,129,0.25);
    color: #34d399;
    white-space: nowrap;
}
.rel-to { font-family: 'Space Mono', monospace; color: #f472b6; font-size: 0.75rem; }
.extraction-stat {
    display: inline-flex;
    align-items: center;
    gap: 0.4rem;
    font-family: 'Space Mono', monospace;
    font-size: 0.7rem;
    padding: 0.3rem 0.8rem;
    border-radius: 99px;
    margin-right: 0.5rem;
    margin-bottom: 0.75rem;
}
.stat-components { background: rgba(123,92,240,0.1); border: 1px solid rgba(123,92,240,0.25); color: #a78bfa; }
.stat-relationships { background: rgba(16,185,129,0.1); border: 1px solid rgba(16,185,129,0.25); color: #34d399; }
.stat-notes { background: rgba(245,158,11,0.1); border: 1px solid rgba(245,158,11,0.25); color: #fbbf24; }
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

PROMPT_LEVEL_2 = """
You are a MEP CAD dimension classifier. This image is confirmed MEP CAD.
Determine whether it is 2D or 3D CAD.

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

PROMPT_LEVEL_3 = """
This is a confirmed MEP CAD drawing. Identify which MEP discipline it belongs to.

Pick exactly one: Mechanical, Electrical, Plumbing, Piping / P&ID, HVAC,
Fire Protection, Electronics / PCB, Unknown

Discipline confusion pairs to watch for — these are where mistakes happen:
- Duct routing, AHUs, diffusers, fans → HVAC, not Mechanical
- Pipe runs with control valves and instrument tags (FT, PT, LT) → Piping / P&ID, not Plumbing
- Water supply, drainage, sanitary lines, fixture symbols → Plumbing, not Piping / P&ID
- Single-line diagrams, bus bars, breakers, kVA/kV tags → Electrical, not Mechanical
- Ladder logic with relay contacts and coils → Electrical, not Mechanical
- Machined parts with GD&T tolerances and bolted assemblies → Mechanical, not Piping / P&ID
- Sprinkler heads, fire mains, suppression systems → Fire Protection, not Plumbing
- PCB traces and component footprints → Electronics / PCB, not Electrical

Only choose "Unknown" if the drawing truly cannot be classified after full inspection.

Reply with ONLY minified JSON, no markdown:
{"discipline":"Mechanical","discipline_confidence":0.90,"observed_indicators":["indicator1","indicator2","indicator3"],"reason":"brief reason"}
"""

PROMPT_LEVEL_4 = """
You are a CAD drawing analyst. This image is a confirmed {dimension} {discipline} CAD drawing.

Your task: Extract ALL identifiable components and ALL relationships/connections between them.

COMPONENTS — extract every distinct element you can see:
Each component needs:
- "id": short unique identifier (e.g. "C01", "C02" ...)
- "name": component name (e.g. "Centrifugal Pump", "Gate Valve", "AHU-1")
- "type": category (e.g. "Equipment", "Valve", "Fitting", "Instrument", "Line", "Duct", "Cable", "Panel", "Symbol")
- "tag": any visible tag/label on the drawing (e.g. "P-101", "V-12", "FT-201") — use "" if none
- "quantity": how many of this exact component are visible (integer)
- "description": one short sentence describing it
-"location_description":"top right"

RELATIONSHIPS — extract every connection, flow, or association between components:
Each relationship needs:
- "from_id": id of source component
- "to_id": id of target component
- "type": relationship type — pick from: "connected_to", "flows_into", "feeds", "controls", "monitored_by", "branches_from", "returns_to", "mounted_on", "bypasses", "isolates"
- "label": any visible line label, flow direction arrow, or annotation — use "" if none
- "description": one short sentence explaining the relationship

NOTES — any extra observations (title block info, drawing number, revision, scale, overall system description).

Return ONLY minified JSON, no markdown, no explanation:
{"components":[{"id":"C01","name":"...","type":"...","tag":"...","quantity":1,"description":"..."}],"relationships":[{"from_id":"C01","to_id":"C02","type":"connected_to","label":"","description":"..."}],"notes":"brief overall drawing description"}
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
    max_tokens: int = 300,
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
                max_tokens=max_tokens,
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
        {"✅ Above threshold" if value >= threshold else "⚠ Below threshold — flagged as uncertain"}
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


def render_components_table(components: list):
    """Render extracted components as a styled HTML table."""
    if not components:
        st.markdown('<p style="color:#555;font-size:0.85rem;">No components extracted.</p>', unsafe_allow_html=True)
        return

    rows = ""
    for c in components:
        tag_html = (
            f'<span style="font-family:\'Space Mono\',monospace;font-size:0.7rem;'
            f'background:rgba(245,158,11,0.1);border:1px solid rgba(245,158,11,0.25);'
            f'color:#fbbf24;padding:0.1rem 0.45rem;border-radius:99px;">{c.get("tag","")}</span>'
            if c.get("tag") else '<span style="color:#444;">—</span>'
        )
        qty = c.get("quantity", 1)
        qty_html = f'<span class="comp-count-badge">×{qty}</span>'
        rows += f"""
        <tr>
          <td>{c.get("id","")}</td>
          <td>{c.get("name","")}</td>
          <td><span class="comp-type-badge">{c.get("type","")}</span></td>
          <td>{tag_html}</td>
          <td>{qty_html}</td>
          <td style="color:#888;font-size:0.78rem;">{c.get("description","")}</td>
        </tr>"""

    st.markdown(f"""
    <table class="comp-table">
      <thead>
        <tr>
          <th>ID</th><th>Name</th><th>Type</th><th>Tag</th><th>Qty</th><th>Description</th>
        </tr>
      </thead>
      <tbody>{rows}</tbody>
    </table>""", unsafe_allow_html=True)


def render_relationships_table(relationships: list, components: list):
    """Render extracted relationships as a styled HTML table."""
    if not relationships:
        st.markdown('<p style="color:#555;font-size:0.85rem;">No relationships extracted.</p>', unsafe_allow_html=True)
        return

    # Build id→name lookup
    id_to_name = {c.get("id", ""): c.get("name", c.get("id", "?")) for c in components}

    rows = ""
    for r in relationships:
        from_id  = r.get("from_id", "")
        to_id    = r.get("to_id", "")
        from_name = id_to_name.get(from_id, from_id)
        to_name   = id_to_name.get(to_id, to_id)
        rel_type  = r.get("type", "connected_to")
        label     = r.get("label", "")
        label_html = (
            f'<span style="font-family:\'Space Mono\',monospace;font-size:0.65rem;'
            f'color:#888;">{label}</span>'
            if label else '<span style="color:#444;">—</span>'
        )
        rows += f"""
        <tr>
          <td><span class="rel-from">{from_name}</span><br>
              <span style="font-size:0.65rem;color:#444;">{from_id}</span></td>
          <td><span class="rel-arrow">→ {rel_type}</span></td>
          <td><span class="rel-to">{to_name}</span><br>
              <span style="font-size:0.65rem;color:#444;">{to_id}</span></td>
          <td>{label_html}</td>
          <td style="color:#888;font-size:0.78rem;">{r.get("description","")}</td>
        </tr>"""

    st.markdown(f"""
    <table class="rel-table">
      <thead>
        <tr>
          <th>From</th><th>Relationship</th><th>To</th><th>Label</th><th>Description</th>
        </tr>
      </thead>
      <tbody>{rows}</tbody>
    </table>""", unsafe_allow_html=True)


# ─── Main ──────────────────────────────────────────────────────────────────────

def main():
    st.markdown("""
    <div class="app-header">
      <div class="badge">◈ 4-STAGE CLASSIFICATION + EXTRACTION ENGINE</div>
      <h1>CAD <span>Classifier</span></h1>
      <p>Is it CAD? · Dimension · Discipline · Components &amp; Relationships — Powered by OpenRouter</p>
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
            Pipeline answers: Is it CAD? · Dimension (2D/3D) · Discipline · Components &amp; Relationships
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
              4-stage pipeline:<br><br>
              <span style="color:#888">1A. Is it CAD?</span><br>
              <span style="color:#888">1B. What dimension? (2D / 3D)</span><br>
              <span style="color:#888">1C. What discipline?</span><br>
              <span style="color:#888">1D. Components &amp; Relationships</span>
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

        is_cad          = l1.get("is_cad", False)
        l1_conf         = float(l1.get("confidence", 0.0))
        l1_reason       = l1.get("reason", "—")
        is_uncertain_1a = l1_conf < threshold

        if is_uncertain_1a:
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

        # Not CAD → stop
        if not is_cad and not is_uncertain_1a:
            st.markdown("""
            <div class="card" style="border-color:rgba(239,68,68,0.2);background:rgba(239,68,68,0.04)">
              <div class="card-title">⚠ PIPELINE DECISION</div>
              <p style="font-size:0.9rem;color:#aaa;">
                Image does not meet CAD criteria. Routing to
                <strong style="color:#f87171">Generic VLM pipeline</strong>.
                Stages 1B, 1C, 1D skipped.
              </p>
            </div>""", unsafe_allow_html=True)
            with st.expander("Raw JSON — Stage 1A"):
                st.json(l1)
            return

        # Uncertain → stop
        if is_uncertain_1a:
            st.markdown(f"""
            <div class="card" style="border-color:rgba(245,158,11,0.3);background:rgba(245,158,11,0.05)">
              <div class="card-title">⚠ UNCERTAIN — HUMAN REVIEW REQUIRED</div>
              <p style="font-size:0.9rem;color:#aaa;">
                Confidence <strong style="color:#fbbf24">{int(l1_conf*100)}%</strong>
                is below threshold {int(threshold*100)}%.
                Tentative result: <strong style="color:#fbbf24">{"CAD" if is_cad else "Not CAD"}</strong>.
                Try a higher-quality model or review manually.
              </p>
            </div>""", unsafe_allow_html=True)
            with st.expander("Raw JSON — Stage 1A"):
                st.json(l1)
            return

        st.markdown('<div class="section-divider"></div>', unsafe_allow_html=True)

        # ══════════════════════════════════════════════════════════════════════
        # STAGE 1B — What dimension? (2D vs 3D)
        # ══════════════════════════════════════════════════════════════════════
        st.markdown("""
        <div class="stage-pill"><span class="stage-dot"></span>STAGE 1B · Q2: What Dimension?</div>
        """, unsafe_allow_html=True)

        with st.spinner("Classifying drawing dimension (2D vs 3D)…"):
            try:
                l2, raw2, attempts2 = call_openrouter(
                    api_key, model_id, PROMPT_LEVEL_2, b64, mime, max_retries=retry_count
                )
            except RuntimeError as e:
                st.error(f"Stage 1B failed after {retry_count} attempts: {e}")
                with st.expander("Raw JSON — Stage 1A"):
                    st.json(l1)
                return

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
            dim_cls      = "dim-uncertain"
            dim_icon     = "?"
            display_cls  = classification if classification != "Unknown" else "Uncertain"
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
        # STAGE 1C — What discipline?
        # ══════════════════════════════════════════════════════════════════════
        st.markdown("""
        <div class="stage-pill"><span class="stage-dot"></span>STAGE 1C · Q3: Discipline</div>
        """, unsafe_allow_html=True)

        with st.spinner("Identifying discipline…"):
            try:
                l3, raw3, attempts3 = call_openrouter(
                    api_key, model_id, PROMPT_LEVEL_3, b64, mime, max_retries=retry_count
                )
            except RuntimeError as e:
                st.error(f"Stage 1C failed after {retry_count} attempts: {e}")
                with st.expander("Raw JSON — Stage 1A"):
                    st.json(l1)
                with st.expander("Raw JSON — Stage 1B"):
                    st.json(l2)
                return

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

        # ── Discipline badge ──────────────────────────────────────────────────
        disc_css  = "disc-uncertain" if is_uncertain_disc else discipline_css_class(discipline)
        disc_icon = "◈"
        disc_disp = "Uncertain" if is_uncertain_disc else discipline

        st.markdown(
            f'<div class="disc-badge {disc_css}">{disc_icon} {disc_disp} {retry_badge3}</div>',
            unsafe_allow_html=True
        )
        render_confidence_bar("Discipline Confidence", disc_conf, threshold)

        # Observed indicators + reason
        indicators_html = "".join(
            f'<span style="display:inline-block;font-family:\'Space Mono\',monospace;font-size:0.65rem;'
            f'padding:0.2rem 0.6rem;border-radius:99px;margin:0.2rem 0.3rem 0.2rem 0;'
            f'background:rgba(123,92,240,0.08);border:1px solid rgba(123,92,240,0.2);color:#a78bfa;">'
            f'{ind}</span>'
            for ind in observed_indicators
        ) if observed_indicators else ""

        st.markdown(f"""
        <div style="margin-bottom:1rem;">{indicators_html}</div>
        <div style="font-size:0.8rem;color:#666;font-style:italic;margin-bottom:1.5rem;">
        {l3_reason}
        </div>""", unsafe_allow_html=True)

        st.markdown('<div class="section-divider"></div>', unsafe_allow_html=True)

        # ══════════════════════════════════════════════════════════════════════
        # STAGE 1D — Components & Relationships Extraction
        # ══════════════════════════════════════════════════════════════════════
        st.markdown("""
        <div class="stage-pill"><span class="stage-dot"></span>STAGE 1D · Q4: Components &amp; Relationships</div>
        """, unsafe_allow_html=True)

        # Build discipline-aware prompt
        dim_label  = classification   # e.g. "2D CAD" or "3D CAD"
        disc_label = discipline       # e.g. "Mechanical", "HVAC", etc.
        prompt_l4  = PROMPT_LEVEL_4.replace("{dimension}", dim_label).replace("{discipline}", disc_label)

        with st.spinner("Extracting components and relationships…"):
            try:
                l4, raw4, attempts4 = call_openrouter(
                    api_key, model_id, prompt_l4, b64, mime,
                    max_retries=retry_count,
                    max_tokens=2000,   # larger budget for detailed extraction
                )
            except RuntimeError as e:
                st.error(f"Stage 1D failed after {retry_count} attempts: {e}")
                # Still show earlier results
                with st.expander("Raw JSON — Stage 1A"):
                    st.json(l1)
                with st.expander("Raw JSON — Stage 1B"):
                    st.json(l2)
                with st.expander("Raw JSON — Stage 1C"):
                    st.json(l3)
                return

        components    = l4.get("components", [])
        relationships = l4.get("relationships", [])
        extr_notes    = l4.get("notes", "")

        retry_badge4 = (
            f'<span class="retry-badge">↻ {attempts4} attempt{"s" if attempts4 > 1 else ""}</span>'
            if attempts4 > 1 else ""
        )

        # ── Extraction stats ──────────────────────────────────────────────────
        st.markdown(f"""
        <div style="margin-bottom:1rem;">
          <span class="extraction-stat stat-components">◈ {len(components)} Components {retry_badge4}</span>
          <span class="extraction-stat stat-relationships">⇄ {len(relationships)} Relationships</span>
          {"" if not extr_notes else '<span class="extraction-stat stat-notes">📝 Notes</span>'}
        </div>""", unsafe_allow_html=True)

        # ── Drawing notes ─────────────────────────────────────────────────────
        if extr_notes:
            st.markdown(f"""
            <div style="background:rgba(245,158,11,0.05);border:1px solid rgba(245,158,11,0.15);
                        border-radius:12px;padding:1rem 1.25rem;margin-bottom:1.25rem;
                        font-size:0.85rem;color:#aaa;font-style:italic;">
              <span style="font-family:'Space Mono',monospace;font-size:0.6rem;color:#f59e0b;
                           letter-spacing:0.15em;font-style:normal;">📝 DRAWING NOTES</span><br><br>
              {extr_notes}
            </div>""", unsafe_allow_html=True)

        # ── Components table ──────────────────────────────────────────────────
        st.markdown("""
        <div class="card">
          <div class="card-title">◈ Extracted Components</div>
        """, unsafe_allow_html=True)
        render_components_table(components)
        st.markdown('</div>', unsafe_allow_html=True)

        # ── Relationships table ───────────────────────────────────────────────
        st.markdown("""
        <div class="card">
          <div class="card-title">⇄ Extracted Relationships</div>
        """, unsafe_allow_html=True)
        render_relationships_table(relationships, components)
        st.markdown('</div>', unsafe_allow_html=True)

        st.markdown('<div class="section-divider"></div>', unsafe_allow_html=True)

        # ══════════════════════════════════════════════════════════════════════
        # FINAL SUMMARY CARD
        # ══════════════════════════════════════════════════════════════════════
        st.markdown("""
        <div class="card" style="border-color:rgba(123,92,240,0.3);background:rgba(123,92,240,0.05)">
          <div class="card-title">🏁 FULL CLASSIFICATION SUMMARY</div>
        """, unsafe_allow_html=True)

        q1_val  = "CAD ✅"
        q2_val  = display_cls
        q3_val  = disc_disp
        q4_val  = f"{len(components)}C / {len(relationships)}R"
        q1_conf = f"{int(l1_conf*100)}%"
        q2_conf = f"{int(l2_conf*100)}%"
        q3_conf = f"{int(disc_conf*100)}%"

        st.markdown(f"""
        <div class="summary-grid" style="grid-template-columns:1fr 1fr 1fr 1fr;">
          <div class="summary-cell">
            <div class="summary-cell-label">Q1 · Is it CAD?</div>
            <div class="summary-cell-value">{q1_val}</div>
            <div style="font-size:0.7rem;color:#555;margin-top:0.3rem;font-family:'Space Mono',monospace;">conf {q1_conf}</div>
          </div>
          <div class="summary-cell">
            <div class="summary-cell-label">Q2 · Dimension</div>
            <div class="summary-cell-value">{q2_val}</div>
            <div style="font-size:0.7rem;color:#555;margin-top:0.3rem;font-family:'Space Mono',monospace;">conf {q2_conf}</div>
          </div>
          <div class="summary-cell">
            <div class="summary-cell-label">Q3 · Discipline</div>
            <div class="summary-cell-value">{q3_val}</div>
            <div style="font-size:0.7rem;color:#555;margin-top:0.3rem;font-family:'Space Mono',monospace;">conf {q3_conf}</div>
          </div>
          <div class="summary-cell">
            <div class="summary-cell-label">Q4 · Extraction</div>
            <div class="summary-cell-value">{q4_val}</div>
            <div style="font-size:0.7rem;color:#555;margin-top:0.3rem;font-family:'Space Mono',monospace;">components / rels</div>
          </div>
        </div>
        </div>""", unsafe_allow_html=True)

        # ── Raw JSON expanders ─────────────────────────────────────────────────
        with st.expander("Raw JSON — Stage 1A (Is it CAD?)"):
            st.json(l1)
        with st.expander("Raw JSON — Stage 1B (Dimension)"):
            st.json(l2)
        with st.expander("Raw JSON — Stage 1C (Discipline)"):
            st.json(l3)
        with st.expander("Raw JSON — Stage 1D (Components & Relationships)"):
            st.json(l4)


if __name__ == "__main__":
    main()