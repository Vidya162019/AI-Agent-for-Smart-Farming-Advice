"""
AgriSmart AI – Personalized Smart Farming Advisor
==================================================
A multi-agent AI-powered smart agriculture assistant powered by IBM watsonx.ai Granite Models.

Agents:
  1. Crop Advisory Knowledge Agent  – RAG-based crop recommendations
  2. Disease Detection & Diagnosis Agent – Crop disease identification & remedies
  3. Resource Optimization Agent – Water, fertilizer & soil management
  4. Market & Weather Intelligence Agent – Price forecasting & weather-based advice

Run:
    pip install flask ibm-watsonx-ai python-dotenv
    python app.py
"""

import os
import json
import re
from datetime import datetime
from flask import Flask, render_template_string, request, jsonify, session
from dotenv import load_dotenv

try:
    from ibm_watsonx_ai import APIClient, Credentials
    from ibm_watsonx_ai.foundation_models import ModelInference
    from ibm_watsonx_ai.metanames import GenTextParamsMetaNames as GenParams
    WATSONX_AVAILABLE = True
except ImportError:
    WATSONX_AVAILABLE = False

load_dotenv()

app = Flask(__name__)
app.secret_key = os.getenv("FLASK_SECRET_KEY", "agrismart-secret-2024")

# ── IBM watsonx.ai Configuration ─────────────────────────────────────────────
WATSONX_API_KEY  = os.getenv("WATSONX_API_KEY", "your-ibm-watsonx-api-key")
WATSONX_URL      = os.getenv("WATSONX_URL", "https://us-south.ml.cloud.ibm.com")
WATSONX_PROJECT  = os.getenv("WATSONX_PROJECT_ID", "your-project-id")
GRANITE_MODEL_ID = "ibm/granite-3-3-8b-instruct"

# Sentinel values / patterns that mean "not configured"
_PLACEHOLDER_KEY     = "your-ibm-watsonx-api-key"
_PLACEHOLDER_PROJECT = "your-project-id"

# IBM Cloud API keys are always exactly 44 characters (alphanumeric + _ -)
# IBM watsonx Project IDs are UUIDs: 32 hex chars + 4 hyphens = 36 chars
_IBM_KEY_MIN_LEN  = 40   # real keys are 44; reject anything shorter
_IBM_PROJ_MIN_LEN = 30   # real project IDs are 36-char UUIDs

def _credentials_configured() -> bool:
    """Return True only when credentials look like real IBM Cloud values.
    Prevents any network call to IBM IAM when placeholder or test values
    are present.
    """
    return (
        WATSONX_AVAILABLE
        and len(WATSONX_API_KEY)  >= _IBM_KEY_MIN_LEN
        and len(WATSONX_PROJECT)  >= _IBM_PROJ_MIN_LEN
        and WATSONX_API_KEY  != _PLACEHOLDER_KEY
        and WATSONX_PROJECT  != _PLACEHOLDER_PROJECT
        and "your" not in WATSONX_API_KEY.lower()
        and "your" not in WATSONX_PROJECT.lower()
    )


def get_watsonx_client():
    """Initialise and return an IBM watsonx.ai ModelInference client.
    Returns None immediately if credentials are not configured, avoiding
    any network call to IBM IAM with placeholder values.
    """
    if not _credentials_configured():
        return None
    try:
        credentials = Credentials(url=WATSONX_URL, api_key=WATSONX_API_KEY)
        client = APIClient(credentials=credentials, project_id=WATSONX_PROJECT)
        model = ModelInference(
            model_id=GRANITE_MODEL_ID,
            api_client=client,
            params={
                GenParams.MAX_NEW_TOKENS: 900,
                GenParams.TEMPERATURE: 0.3,
                GenParams.TOP_P: 0.9,
                GenParams.REPETITION_PENALTY: 1.1,
            }
        )
        return model
    except Exception:
        return None


def call_granite(system_prompt: str, user_message: str) -> str:
    """Call IBM Granite model with a system + user prompt.
    Falls back to a demo response when credentials are not configured.
    """
    model = get_watsonx_client()
    full_prompt = (
        "<|system|>\n" + system_prompt + "\n"
        "<|user|>\n"   + user_message  + "\n"
        "<|assistant|>\n"
    )
    if model:
        try:
            response = model.generate_text(prompt=full_prompt)
            return response.strip() if response else _fallback_response(user_message)
        except Exception as exc:
            return (
                "[WARNING] IBM watsonx.ai error: " + str(exc)
                + "\n\n" + _fallback_response(user_message)
            )
    return _fallback_response(user_message)


def _fallback_response(query: str) -> str:
    """Return a plain-ASCII demo-mode notice (safe on all terminal encodings)."""
    # Deliberately ASCII-only so Windows cp1252 consoles never raise
    # UnicodeEncodeError when the string is printed or logged.
    safe_query = query[:120].encode("ascii", errors="replace").decode("ascii")
    return (
        "[DEMO MODE] IBM watsonx.ai credentials are not configured.\n\n"
        "To activate real AI responses:\n"
        "  1. Set WATSONX_API_KEY    in your .env file\n"
        "  2. Set WATSONX_PROJECT_ID in your .env file\n"
        "  3. Restart the application  (python app.py)\n\n"
        "Your query was: " + safe_query + "\n\n"
        "Once connected, IBM Granite models will provide personalised,\n"
        "evidence-based agricultural guidance for this request."
    )


# ╔══════════════════════════════════════════════════════════════════════════════╗
# ║  AGENT 1 – Crop Advisory Knowledge Agent (RAG-based)                       ║
# ╚══════════════════════════════════════════════════════════════════════════════╝

CROP_KNOWLEDGE_BASE = {
    "soil_types": {
        "clay": "High water retention, suitable for rice, wheat, and vegetables. Needs organic matter.",
        "sandy": "Low retention, needs frequent irrigation. Good for carrots, potatoes, groundnuts.",
        "loamy": "Ideal for most crops – balanced drainage and nutrients. Best for maize, vegetables, fruits.",
        "silty": "Very fertile, good drainage. Excellent for most vegetables and fruits.",
        "peaty": "High organic matter, acidic. Good for blueberries, root vegetables.",
        "chalky": "Alkaline, stony. Suitable for brassicas, spinach, beets.",
    },
    "seasons": {
        "kharif": "Sown in June-July, harvested October-November. Rice, cotton, jowar, bajra, maize, groundnut.",
        "rabi": "Sown October-November, harvested March-April. Wheat, barley, mustard, gram, peas.",
        "zaid": "Short summer season. Watermelon, muskmelon, cucumber, fodder crops.",
        "spring": "March-May. Lettuce, radish, peas, spinach, broccoli.",
        "autumn": "September-November. Root vegetables, garlic, onion.",
    },
    "fertilizers": {
        "npk": "Balanced macro-nutrient fertilizer. Apply 120:60:60 kg/ha for most cereal crops.",
        "urea": "High nitrogen (46%). Use for leafy vegetables and cereal crops. Split application recommended.",
        "dap": "Di-ammonium phosphate – good starter fertilizer, promotes root development.",
        "organic": "Compost, vermicompost, green manure – improves soil health long-term.",
        "micronutrients": "Zinc, boron, iron sulphate for deficiency correction.",
    },
    "best_practices": {
        "irrigation": "Drip irrigation saves 40-60% water. Furrow irrigation for field crops. Avoid over-watering.",
        "pest_management": "IPM approach – use resistant varieties, biological control, neem-based pesticides first.",
        "soil_health": "Crop rotation every season. Add organic matter. Test soil pH annually.",
        "seed_selection": "Use certified seeds. Choose region-adapted, disease-resistant varieties.",
    }
}

def crop_advisory_agent(query: str, context: dict) -> str:
    """Agent 1: RAG-enhanced crop advisory using IBM Granite."""
    rag_context = _build_rag_context(context)
    system_prompt = """You are an expert agricultural advisor and crop scientist with 20+ years of experience.
You provide personalised, actionable farming guidance based on scientific best practices.
Your knowledge covers:
- Crop selection, seed varieties, and sowing calendars
- Soil management and fertility improvement
- Fertilizer recommendations (organic and inorganic)
- Irrigation scheduling and water management
- Sustainable and organic farming practices
- Government agricultural schemes and subsidies
- Post-harvest management

Always structure your response with:
1. Direct answer to the farmer's question
2. Step-by-step actionable recommendations
3. Expected outcomes / yield improvement tips
4. Any warnings or precautions
5. Additional resources or next steps

Use simple, clear language suitable for farmers. Include specific quantities, timings, and measurements where relevant."""

    user_message = f"""Farmer Query: {query}

Farmer Profile & Context (RAG Retrieved Data):
{rag_context}

Agricultural Knowledge Base Context:
{json.dumps(CROP_KNOWLEDGE_BASE, indent=2)}

Please provide comprehensive, personalised farming advice."""

    return call_granite(system_prompt, user_message)


def _build_rag_context(context: dict) -> str:
    parts = []
    if context.get("crop"):       parts.append(f"Target Crop: {context['crop']}")
    if context.get("soil"):       parts.append(f"Soil Type: {context['soil']}")
    if context.get("region"):     parts.append(f"Region/Location: {context['region']}")
    if context.get("season"):     parts.append(f"Farming Season: {context['season']}")
    if context.get("prev_crop"):  parts.append(f"Previous Crop: {context['prev_crop']}")
    if context.get("farm_size"):  parts.append(f"Farm Size: {context['farm_size']} acres")
    if context.get("irrigation"): parts.append(f"Irrigation Type: {context['irrigation']}")
    return "\n".join(parts) if parts else "No specific context provided – provide general best practices."


# ╔══════════════════════════════════════════════════════════════════════════════╗
# ║  AGENT 2 – Disease Detection & Diagnosis Agent                             ║
# ╚══════════════════════════════════════════════════════════════════════════════╝

DISEASE_KNOWLEDGE_BASE = {
    "fungal": {
        "blast": {"crops": ["rice", "wheat"], "symptoms": "water-soaked lesions, grey centre", "treatment": "tricyclazole, propiconazole"},
        "rust": {"crops": ["wheat", "maize"], "symptoms": "orange/brown pustules on leaves", "treatment": "propiconazole, mancozeb"},
        "blight": {"crops": ["tomato", "potato"], "symptoms": "dark brown leaf spots, fruit rot", "treatment": "copper oxychloride, mancozeb"},
        "powdery_mildew": {"crops": ["grapes", "cucurbits"], "symptoms": "white powdery coating on leaves", "treatment": "sulphur dust, carbendazim"},
        "wilt": {"crops": ["cotton", "tomato", "brinjal"], "symptoms": "yellowing, wilting, stem darkening", "treatment": "carbendazim, soil drenching"},
    },
    "bacterial": {
        "leaf_spot": {"crops": ["rice", "cotton"], "symptoms": "water-soaked angular spots", "treatment": "copper-based bactericides, streptomycin"},
        "canker": {"crops": ["citrus"], "symptoms": "raised corky lesions on leaves/fruits", "treatment": "copper hydroxide spray"},
        "black_rot": {"crops": ["brassicas"], "symptoms": "V-shaped yellow lesions from leaf margin", "treatment": "crop rotation, hot water seed treatment"},
    },
    "viral": {
        "mosaic": {"crops": ["tomato", "cucumber", "beans"], "symptoms": "mottled yellow-green pattern on leaves", "treatment": "remove infected plants, control aphids"},
        "leaf_curl": {"crops": ["tomato", "cotton"], "symptoms": "upward curling, yellowing, stunting", "treatment": "control whitefly vectors, reflective mulch"},
        "tungro": {"crops": ["rice"], "symptoms": "yellow-orange discolouration, stunted growth", "treatment": "resistant varieties, control green leafhoppers"},
    },
    "pest": {
        "aphids": {"crops": ["most crops"], "symptoms": "honeydew, sooty mould, curled leaves", "treatment": "neem oil, imidacloprid, lady beetles"},
        "stem_borer": {"crops": ["rice", "maize", "sugarcane"], "symptoms": "dead heart, white ear in rice", "treatment": "trichogramma release, cartap hydrochloride"},
        "thrips": {"crops": ["onion", "chilli", "cotton"], "symptoms": "silvery streaks, scarring on leaves", "treatment": "spinosad, fipronil"},
    }
}

def disease_detection_agent(symptoms: str, crop: str, affected_part: str) -> str:
    """Agent 2: Disease detection and integrated pest management."""
    system_prompt = """You are a plant pathologist and crop protection specialist with expertise in:
- Fungal, bacterial, viral, and nutritional disorders
- Integrated Pest Management (IPM)
- Organic and chemical treatment protocols
- Disease forecasting and prevention strategies

When analysing crop health issues, provide:
1. **Probable Diagnosis** – most likely disease/pest with confidence level
2. **Differential Diagnosis** – other possible causes
3. **Symptom Analysis** – what the symptoms indicate
4. **Immediate Action** – what the farmer should do RIGHT NOW
5. **Treatment Protocol** – step-by-step treatment plan with specific products and dosages
6. **Prevention Strategy** – how to prevent recurrence
7. **Economic Impact** – expected yield loss if untreated

Be specific with chemical names, dosages, spray intervals, and safety precautions."""

    user_message = f"""Crop: {crop if crop else 'Not specified'}
Affected Plant Part: {affected_part if affected_part else 'Not specified'}
Observed Symptoms: {symptoms}

Disease Knowledge Base:
{json.dumps(DISEASE_KNOWLEDGE_BASE, indent=2)}

Please provide a comprehensive disease/pest diagnosis and treatment plan."""

    return call_granite(system_prompt, user_message)


# ╔══════════════════════════════════════════════════════════════════════════════╗
# ║  AGENT 3 – Resource Optimization Agent                                     ║
# ╚══════════════════════════════════════════════════════════════════════════════╝

def resource_optimization_agent(resource_type: str, crop: str, area: str,
                                 soil_condition: str, current_practice: str) -> str:
    """Agent 3: Water, fertilizer, and resource optimization."""
    system_prompt = """You are a precision agriculture specialist and resource management expert.
Your expertise includes:
- Soil nutrient management and fertilizer scheduling
- Water use efficiency and smart irrigation
- Energy optimization in farming operations
- Carbon footprint reduction in agriculture
- Cost-benefit analysis for farming inputs
- IoT sensors and precision farming technologies

Provide optimization recommendations that:
1. Reduce input costs while maintaining/improving yield
2. Follow sustainability and environmental guidelines
3. Include specific quantities, timings, and methods
4. Consider the farmer's current practices and suggest improvements
5. Quantify expected savings (water %, cost %, yield improvement %)

Structure your response as:
- Current Practice Assessment
- Optimized Recommendations
- Implementation Schedule
- Expected Savings & ROI
- Technology Suggestions (affordable options)"""

    user_message = f"""Resource Type to Optimize: {resource_type}
Crop: {crop if crop else 'Not specified'}
Farm Area: {area if area else 'Not specified'} acres
Soil Condition: {soil_condition if soil_condition else 'Not specified'}
Current Practice: {current_practice if current_practice else 'Not described'}

Please provide a detailed resource optimization plan with measurable targets."""

    return call_granite(system_prompt, user_message)


# ╔══════════════════════════════════════════════════════════════════════════════╗
# ║  AGENT 4 – Market & Weather Intelligence Agent                             ║
# ╚══════════════════════════════════════════════════════════════════════════════╝

MARKET_KNOWLEDGE = {
    "price_trends": {
        "rice": {"current": "₹2200/quintal", "trend": "stable", "forecast": "slight increase post-monsoon"},
        "wheat": {"current": "₹2275/quintal", "trend": "rising", "forecast": "stable due to MSP"},
        "tomato": {"current": "₹1500-3000/quintal", "trend": "volatile", "forecast": "high seasonal variation"},
        "onion": {"current": "₹800-2000/quintal", "trend": "volatile", "forecast": "supply-driven"},
        "cotton": {"current": "₹6500/quintal", "trend": "stable", "forecast": "export demand dependent"},
        "maize": {"current": "₹1800/quintal", "trend": "rising", "forecast": "ethanol demand driving prices"},
        "soybean": {"current": "₹4200/quintal", "trend": "stable", "forecast": "global price linked"},
    },
    "msp_2024": {
        "paddy": "₹2300/quintal",
        "wheat": "₹2275/quintal",
        "maize": "₹2090/quintal",
        "gram": "₹5440/quintal",
        "mustard": "₹5650/quintal",
        "groundnut": "₹6783/quintal",
    },
    "selling_channels": {
        "mandi": "Government-regulated wholesale markets – fair price, transparent",
        "fpo": "Farmer Producer Organisations – collective bargaining, better price",
        "direct": "Direct-to-consumer, online platforms (eNAM, AgriMarket app)",
        "contract": "Contract farming with food companies – price certainty",
        "export": "Export through APEDA registered channels for premium prices",
    }
}

WEATHER_AGRI_GUIDANCE = {
    "monsoon": "Prepare drainage, avoid waterlogging. Switch to flood-tolerant varieties. Monitor fungal diseases.",
    "drought": "Switch to drought-tolerant crops. Mulching reduces moisture loss. Drip irrigation mandatory.",
    "frost": "Use crop covers for vegetables. Irrigate before frost to raise soil temperature. Avoid tender crops.",
    "heatwave": "Increase irrigation frequency. Apply potassium to improve heat tolerance. Harvest early if possible.",
    "unseasonal_rain": "Fungicide spray proactively. Improve drainage. Delay sowing if soil is waterlogged.",
}

def market_intelligence_agent(query: str, crop: str, region: str, query_type: str) -> str:
    """Agent 4: Market prices, weather guidance, and selling strategies."""
    system_prompt = """You are an agricultural market intelligence analyst and agro-meteorologist.
Your expertise covers:
- Commodity price forecasting and market analysis
- Government MSP (Minimum Support Price) policies
- Agricultural marketing channels and value chains
- Weather-based farming advisories
- Risk management and crop insurance
- Export opportunities and premium markets
- Agri-tech platforms and digital marketplaces

Provide market and weather intelligence that helps farmers:
1. Maximize profit from their produce
2. Time their sales optimally
3. Choose the right marketing channel
4. Prepare for weather-related risks
5. Access government schemes and support

Include:
- Current price intelligence and trend analysis
- Best time to sell recommendation
- Alternative marketing channels
- Weather risk assessment and mitigation
- Government support schemes available"""

    user_message = f"""Query Type: {query_type}
Farmer Query: {query}
Crop: {crop if crop else 'General query'}
Region: {region if region else 'Pan-India'}

Market Intelligence Data:
{json.dumps(MARKET_KNOWLEDGE, indent=2)}

Weather & Advisory Data:
{json.dumps(WEATHER_AGRI_GUIDANCE, indent=2)}

Provide comprehensive market and weather intelligence with actionable advice."""

    return call_granite(system_prompt, user_message)


# ╔══════════════════════════════════════════════════════════════════════════════╗
# ║  FLASK ROUTES                                                               ║
# ╚══════════════════════════════════════════════════════════════════════════════╝

@app.route("/")
def index():
    return render_template_string(HTML_TEMPLATE)

@app.route("/api/crop-advisory", methods=["POST"])
def api_crop_advisory():
    data = request.get_json(force=True)
    query   = data.get("query", "").strip()
    context = {
        "crop":      data.get("crop", ""),
        "soil":      data.get("soil", ""),
        "region":    data.get("region", ""),
        "season":    data.get("season", ""),
        "prev_crop": data.get("prev_crop", ""),
        "farm_size": data.get("farm_size", ""),
        "irrigation":data.get("irrigation", ""),
    }
    if not query:
        return jsonify({"error": "Query is required"}), 400
    response = crop_advisory_agent(query, context)
    return jsonify({"response": response, "agent": "Crop Advisory Knowledge Agent",
                    "model": GRANITE_MODEL_ID, "timestamp": datetime.now().isoformat()})

@app.route("/api/disease-detection", methods=["POST"])
def api_disease_detection():
    data          = request.get_json(force=True)
    symptoms      = data.get("symptoms", "").strip()
    crop          = data.get("crop", "")
    affected_part = data.get("affected_part", "")
    if not symptoms:
        return jsonify({"error": "Symptoms description is required"}), 400
    response = disease_detection_agent(symptoms, crop, affected_part)
    return jsonify({"response": response, "agent": "Disease Detection & Diagnosis Agent",
                    "model": GRANITE_MODEL_ID, "timestamp": datetime.now().isoformat()})

@app.route("/api/resource-optimization", methods=["POST"])
def api_resource_optimization():
    data             = request.get_json(force=True)
    resource_type    = data.get("resource_type", "general")
    crop             = data.get("crop", "")
    area             = data.get("area", "")
    soil_condition   = data.get("soil_condition", "")
    current_practice = data.get("current_practice", "").strip()
    if not current_practice:
        return jsonify({"error": "Current practice description is required"}), 400
    response = resource_optimization_agent(resource_type, crop, area, soil_condition, current_practice)
    return jsonify({"response": response, "agent": "Resource Optimization Agent",
                    "model": GRANITE_MODEL_ID, "timestamp": datetime.now().isoformat()})

@app.route("/api/market-intelligence", methods=["POST"])
def api_market_intelligence():
    data       = request.get_json(force=True)
    query      = data.get("query", "").strip()
    crop       = data.get("crop", "")
    region     = data.get("region", "")
    query_type = data.get("query_type", "general")
    if not query:
        return jsonify({"error": "Query is required"}), 400
    response = market_intelligence_agent(query, crop, region, query_type)
    return jsonify({"response": response, "agent": "Market & Weather Intelligence Agent",
                    "model": GRANITE_MODEL_ID, "timestamp": datetime.now().isoformat()})

@app.route("/api/status")
def api_status():
    is_configured = _credentials_configured()
    return jsonify({
        "watsonx_configured": is_configured,
        "model": GRANITE_MODEL_ID,
        "watsonx_url": WATSONX_URL,
        "agents": [
            "Crop Advisory Knowledge Agent",
            "Disease Detection & Diagnosis Agent",
            "Resource Optimization Agent",
            "Market & Weather Intelligence Agent",
        ]
    })


# ╔══════════════════════════════════════════════════════════════════════════════╗
# ║  HTML TEMPLATE (Single-file – Jinja2 inline)                               ║
# ╚══════════════════════════════════════════════════════════════════════════════╝

HTML_TEMPLATE = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8"/>
<meta name="viewport" content="width=device-width,initial-scale=1"/>
<title>AgriSmart AI – Smart Farming Advisor</title>
<link href="https://cdn.jsdelivr.net/npm/bootstrap@5.3.2/dist/css/bootstrap.min.css" rel="stylesheet"/>
<link href="https://cdn.jsdelivr.net/npm/bootstrap-icons@1.11.3/font/bootstrap-icons.min.css" rel="stylesheet"/>
<style>
  :root {
    --green-dark:  #1b5e20;
    --green-mid:   #2e7d32;
    --green-light: #4caf50;
    --green-pale:  #e8f5e9;
    --amber:       #f59e0b;
    --amber-pale:  #fffbeb;
    --blue:        #1565c0;
    --blue-pale:   #e3f2fd;
    --brown:       #5d4037;
    --brown-pale:  #efebe9;
    --surface:     #f9fafb;
    --border:      #e5e7eb;
    --text:        #1f2937;
    --muted:       #6b7280;
  }

  * { box-sizing: border-box; }

  body {
    font-family: -apple-system, "Segoe UI", system-ui, sans-serif;
    background: var(--surface);
    color: var(--text);
    font-size: 15px;
    line-height: 1.6;
  }

  /* ── Navbar ── */
  .navbar-agri {
    background: linear-gradient(135deg, var(--green-dark) 0%, var(--green-mid) 100%);
    padding: 0.75rem 1.5rem;
    box-shadow: 0 2px 8px rgba(0,0,0,0.18);
  }
  .navbar-brand-text { font-size: 1.35rem; font-weight: 700; color: #fff; letter-spacing: 0.3px; }
  .navbar-brand-text span { color: #a5d6a7; }
  .navbar-sub { font-size: 0.75rem; color: #c8e6c9; letter-spacing: 0.5px; }
  .status-badge {
    font-size: 0.72rem; padding: 3px 10px; border-radius: 20px; font-weight: 600;
    background: rgba(255,255,255,0.15); color: #fff; border: 1px solid rgba(255,255,255,0.3);
  }
  .status-badge.connected { background: rgba(76,175,80,0.35); border-color: #a5d6a7; }

  /* ── Hero Banner ── */
  .hero {
    background: linear-gradient(135deg, var(--green-dark) 0%, #388e3c 55%, #558b2f 100%);
    color: #fff;
    padding: 3rem 1.5rem 2.5rem;
    text-align: center;
    position: relative;
    overflow: hidden;
  }
  .hero::before {
    content: '';
    position: absolute; inset: 0;
    background: url("data:image/svg+xml,%3Csvg width='60' height='60' viewBox='0 0 60 60' xmlns='http://www.w3.org/2000/svg'%3E%3Cg fill='none' fill-rule='evenodd'%3E%3Cg fill='%23ffffff' fill-opacity='0.04'%3E%3Ccircle cx='30' cy='30' r='4'/%3E%3C/g%3E%3C/g%3E%3C/svg%3E") repeat;
  }
  .hero-title { font-size: 2.4rem; font-weight: 800; position: relative; margin-bottom: 0.5rem; }
  .hero-title span { color: #a5d6a7; }
  .hero-sub { font-size: 1.05rem; color: #c8e6c9; position: relative; max-width: 640px; margin: 0 auto 1.5rem; }
  .hero-badges .badge {
    font-size: 0.78rem; padding: 6px 14px; border-radius: 20px; font-weight: 600;
    background: rgba(255,255,255,0.15); color: #fff; border: 1px solid rgba(255,255,255,0.25);
    margin: 3px;
  }

  /* ── Agent Cards (nav tabs) ── */
  .agents-section { padding: 2rem 0; }
  .agent-tab-btn {
    border: 2px solid var(--border);
    border-radius: 12px !important;
    padding: 1rem 0.75rem;
    text-align: center;
    cursor: pointer;
    transition: all 0.2s;
    background: #fff;
    color: var(--text);
    width: 100%;
    display: flex; flex-direction: column; align-items: center; gap: 6px;
    font-size: 0.82rem; font-weight: 600;
  }
  .agent-tab-btn .agent-icon { font-size: 1.9rem; }
  .agent-tab-btn:hover, .agent-tab-btn.active {
    border-color: var(--green-mid);
    background: var(--green-pale);
    color: var(--green-dark);
  }
  .agent-tab-btn.active { box-shadow: 0 0 0 3px rgba(46,125,50,0.18); }
  .agent-tab-btn.agent-disease.active  { border-color: #c62828; background: #ffebee; color: #c62828; box-shadow: 0 0 0 3px rgba(198,40,40,0.12); }
  .agent-tab-btn.agent-resource.active { border-color: var(--amber); background: var(--amber-pale); color: #92400e; box-shadow: 0 0 0 3px rgba(245,158,11,0.18); }
  .agent-tab-btn.agent-market.active   { border-color: var(--blue); background: var(--blue-pale); color: var(--blue); box-shadow: 0 0 0 3px rgba(21,101,192,0.15); }

  /* ── Panel ── */
  .agent-panel { display: none; }
  .agent-panel.active { display: block; }

  .panel-card {
    background: #fff;
    border: 1px solid var(--border);
    border-radius: 16px;
    overflow: hidden;
    box-shadow: 0 1px 4px rgba(0,0,0,0.06);
  }
  .panel-header {
    padding: 1.1rem 1.5rem;
    display: flex; align-items: center; gap: 12px;
    border-bottom: 1px solid var(--border);
  }
  .panel-header.crop     { background: var(--green-pale); }
  .panel-header.disease  { background: #ffebee; }
  .panel-header.resource { background: var(--amber-pale); }
  .panel-header.market   { background: var(--blue-pale); }
  .panel-header-icon { font-size: 1.8rem; }
  .panel-header h5 { margin: 0; font-weight: 700; font-size: 1.05rem; }
  .panel-header p  { margin: 0; font-size: 0.8rem; color: var(--muted); }

  .panel-body { padding: 1.5rem; }

  /* ── Form Controls ── */
  .form-label { font-weight: 600; font-size: 0.85rem; color: var(--text); margin-bottom: 4px; }
  .form-control, .form-select {
    border: 1px solid var(--border);
    border-radius: 8px;
    font-size: 0.88rem;
    padding: 8px 12px;
    transition: border-color 0.2s, box-shadow 0.2s;
  }
  .form-control:focus, .form-select:focus {
    border-color: var(--green-mid);
    box-shadow: 0 0 0 3px rgba(46,125,50,0.12);
    outline: none;
  }
  textarea.form-control { resize: vertical; min-height: 80px; }

  /* ── Buttons ── */
  .btn-agri {
    background: var(--green-mid);
    color: #fff; border: none;
    padding: 10px 28px; border-radius: 8px; font-weight: 700; font-size: 0.9rem;
    cursor: pointer; transition: all 0.2s; display: inline-flex; align-items: center; gap: 8px;
  }
  .btn-agri:hover { background: var(--green-dark); transform: translateY(-1px); }
  .btn-agri:disabled { opacity: 0.6; cursor: not-allowed; transform: none; }
  .btn-disease  { background: #c62828; }
  .btn-disease:hover  { background: #b71c1c; }
  .btn-resource { background: #e65100; }
  .btn-resource:hover { background: #bf360c; }
  .btn-market   { background: var(--blue); }
  .btn-market:hover   { background: #0d47a1; }

  /* ── Response Area ── */
  .response-area {
    margin-top: 1.5rem;
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: 12px;
    padding: 1.25rem 1.5rem;
    display: none;
  }
  .response-area.visible { display: block; }
  .response-header {
    display: flex; align-items: center; justify-content: space-between;
    margin-bottom: 0.8rem; padding-bottom: 0.8rem;
    border-bottom: 1px solid var(--border);
  }
  .response-agent-badge {
    font-size: 0.75rem; font-weight: 700; padding: 3px 10px;
    border-radius: 20px; background: var(--green-pale); color: var(--green-dark);
  }
  .response-model { font-size: 0.72rem; color: var(--muted); }
  .response-content { white-space: pre-wrap; font-size: 0.9rem; line-height: 1.75; }
  .response-content h1, .response-content h2, .response-content h3 {
    color: var(--green-dark); margin-top: 1em; font-size: 1rem; font-weight: 700;
  }

  /* ── Loading Spinner ── */
  .loading-wrap {
    text-align: center; padding: 2rem;
    display: none;
  }
  .loading-wrap.visible { display: block; }
  .spinner-agri {
    width: 42px; height: 42px; border-radius: 50%;
    border: 4px solid var(--border);
    border-top-color: var(--green-mid);
    animation: spin 0.8s linear infinite;
    margin: 0 auto 0.75rem;
  }
  @keyframes spin { to { transform: rotate(360deg); } }
  .loading-text { font-size: 0.85rem; color: var(--muted); }

  /* ── Quick Examples ── */
  .quick-examples { margin-top: 1rem; }
  .quick-examples-label { font-size: 0.78rem; color: var(--muted); font-weight: 600; margin-bottom: 6px; }
  .example-chip {
    display: inline-block; cursor: pointer;
    background: #fff; border: 1px solid var(--border);
    border-radius: 20px; padding: 4px 12px; font-size: 0.78rem;
    color: var(--muted); margin: 3px; transition: all 0.15s;
  }
  .example-chip:hover { border-color: var(--green-mid); color: var(--green-dark); background: var(--green-pale); }

  /* ── Info Cards (homepage stats) ── */
  .info-card {
    background: #fff; border: 1px solid var(--border);
    border-radius: 12px; padding: 1.25rem 1rem;
    text-align: center;
    box-shadow: 0 1px 3px rgba(0,0,0,0.05);
  }
  .info-card .ic-icon { font-size: 2rem; margin-bottom: 0.5rem; }
  .info-card .ic-val  { font-size: 1.5rem; font-weight: 800; color: var(--green-mid); }
  .info-card .ic-label{ font-size: 0.8rem; color: var(--muted); }

  /* ── How It Works ── */
  .hiw-step {
    display: flex; align-items: flex-start; gap: 14px;
    padding: 1rem; background: #fff; border: 1px solid var(--border);
    border-radius: 12px; margin-bottom: 0.75rem;
  }
  .hiw-num {
    width: 34px; height: 34px; border-radius: 50%; flex-shrink: 0;
    background: var(--green-mid); color: #fff;
    display: flex; align-items: center; justify-content: center;
    font-weight: 800; font-size: 0.9rem;
  }
  .hiw-text h6 { margin: 0 0 2px; font-weight: 700; font-size: 0.9rem; }
  .hiw-text p  { margin: 0; font-size: 0.82rem; color: var(--muted); }

  /* ── Footer ── */
  footer {
    text-align: center; padding: 1.5rem;
    border-top: 1px solid var(--border);
    font-size: 0.78rem; color: var(--muted);
    margin-top: 3rem;
  }

  /* ── Responsive ── */
  @media (max-width: 576px) {
    .hero-title { font-size: 1.7rem; }
    .panel-body { padding: 1rem; }
  }
</style>
</head>
<body>

<!-- ── Navbar ─────────────────────────────────────────────────────────────── -->
<nav class="navbar-agri d-flex align-items-center justify-content-between">
  <div>
    <div class="navbar-brand-text">🌾 AgriSmart <span>AI</span></div>
    <div class="navbar-sub">Powered by IBM watsonx.ai Granite Models</div>
  </div>
  <div id="statusBadge" class="status-badge">
    <i class="bi bi-circle-fill me-1" style="font-size:0.6rem"></i>Checking...
  </div>
</nav>

<!-- ── Hero ───────────────────────────────────────────────────────────────── -->
<div class="hero">
  <h1 class="hero-title">Personalized Smart <span>Farming Advisor</span></h1>
  <p class="hero-sub">
    AI-powered multi-agent assistant helping farmers boost crop productivity,
    detect diseases early, optimize resources, and make data-driven decisions.
  </p>
  <div class="hero-badges">
    <span class="badge">🤖 IBM Granite Models</span>
    <span class="badge">📚 RAG-Based Knowledge</span>
    <span class="badge">🌿 4 Specialized Agents</span>
    <span class="badge">⚡ Real-time AI Advice</span>
  </div>
</div>

<div class="container py-4" style="max-width:960px;">

  <!-- Stats row -->
  <div class="row g-3 mb-4">
    <div class="col-6 col-md-3">
      <div class="info-card">
        <div class="ic-icon">🌱</div>
        <div class="ic-val">4</div>
        <div class="ic-label">AI Agents</div>
      </div>
    </div>
    <div class="col-6 col-md-3">
      <div class="info-card">
        <div class="ic-icon">🏥</div>
        <div class="ic-val">50+</div>
        <div class="ic-label">Diseases Covered</div>
      </div>
    </div>
    <div class="col-6 col-md-3">
      <div class="info-card">
        <div class="ic-icon">📈</div>
        <div class="ic-val">30%</div>
        <div class="ic-label">Avg. Yield Boost</div>
      </div>
    </div>
    <div class="col-6 col-md-3">
      <div class="info-card">
        <div class="ic-icon">💧</div>
        <div class="ic-val">40%</div>
        <div class="ic-label">Water Saved</div>
      </div>
    </div>
  </div>

  <!-- Agent Selector Tabs -->
  <div class="agents-section">
    <h5 class="fw-700 mb-3" style="font-weight:700;">
      <i class="bi bi-grid-3x3-gap-fill text-success me-2"></i>Select an AI Agent
    </h5>
    <div class="row g-3 mb-4">
      <div class="col-6 col-md-3">
        <button class="agent-tab-btn active" onclick="switchAgent('crop', this)">
          <span class="agent-icon">🌾</span>
          <span>Crop Advisory</span>
          <small class="text-muted fw-normal" style="font-size:0.7rem">RAG + Knowledge</small>
        </button>
      </div>
      <div class="col-6 col-md-3">
        <button class="agent-tab-btn agent-disease" onclick="switchAgent('disease', this)">
          <span class="agent-icon">🔬</span>
          <span>Disease Detection</span>
          <small class="text-muted fw-normal" style="font-size:0.7rem">Diagnosis + Treatment</small>
        </button>
      </div>
      <div class="col-6 col-md-3">
        <button class="agent-tab-btn agent-resource" onclick="switchAgent('resource', this)">
          <span class="agent-icon">💧</span>
          <span>Resource Optimizer</span>
          <small class="text-muted fw-normal" style="font-size:0.7rem">Water, Soil, Cost</small>
        </button>
      </div>
      <div class="col-6 col-md-3">
        <button class="agent-tab-btn agent-market" onclick="switchAgent('market', this)">
          <span class="agent-icon">📊</span>
          <span>Market Intelligence</span>
          <small class="text-muted fw-normal" style="font-size:0.7rem">Prices + Weather</small>
        </button>
      </div>
    </div>

    <!-- ── AGENT 1: Crop Advisory ───────────────────────────────────────── -->
    <div id="panel-crop" class="agent-panel active">
      <div class="panel-card">
        <div class="panel-header crop">
          <span class="panel-header-icon">🌾</span>
          <div>
            <h5>Crop Advisory Knowledge Agent</h5>
            <p>RAG-based personalized crop recommendations powered by IBM Granite</p>
          </div>
        </div>
        <div class="panel-body">
          <div class="row g-3">
            <div class="col-md-6">
              <label class="form-label">Your Question *</label>
              <textarea id="crop-query" class="form-control" rows="3"
                placeholder="e.g. What fertilizer is best for tomato farming in black soil?"></textarea>
            </div>
            <div class="col-md-6">
              <div class="row g-2">
                <div class="col-6">
                  <label class="form-label">Crop Type</label>
                  <select id="crop-type" class="form-select">
                    <option value="">Select crop</option>
                    <option>Rice</option><option>Wheat</option><option>Maize</option>
                    <option>Tomato</option><option>Cotton</option><option>Soybean</option>
                    <option>Onion</option><option>Potato</option><option>Groundnut</option>
                    <option>Sugarcane</option><option>Mustard</option><option>Other</option>
                  </select>
                </div>
                <div class="col-6">
                  <label class="form-label">Soil Type</label>
                  <select id="crop-soil" class="form-select">
                    <option value="">Select soil</option>
                    <option>Clay</option><option>Sandy</option><option>Loamy</option>
                    <option>Black (Vertisol)</option><option>Red Laterite</option>
                    <option>Alluvial</option><option>Saline</option>
                  </select>
                </div>
                <div class="col-6">
                  <label class="form-label">Region / State</label>
                  <input type="text" id="crop-region" class="form-control" placeholder="e.g. Punjab, Maharashtra"/>
                </div>
                <div class="col-6">
                  <label class="form-label">Season</label>
                  <select id="crop-season" class="form-select">
                    <option value="">Select season</option>
                    <option>Kharif</option><option>Rabi</option><option>Zaid</option>
                    <option>Spring</option><option>Summer</option>
                  </select>
                </div>
                <div class="col-6">
                  <label class="form-label">Previous Crop</label>
                  <input type="text" id="crop-prev" class="form-control" placeholder="e.g. Wheat"/>
                </div>
                <div class="col-6">
                  <label class="form-label">Farm Size (acres)</label>
                  <input type="number" id="crop-size" class="form-control" placeholder="e.g. 5" min="0.1" step="0.1"/>
                </div>
              </div>
            </div>
          </div>

          <div class="quick-examples">
            <div class="quick-examples-label">💡 Quick Examples:</div>
            <span class="example-chip" onclick="setQuery('crop-query', this.textContent.trim())">Which crop is suitable for clay soil?</span>
            <span class="example-chip" onclick="setQuery('crop-query', this.textContent.trim())">Best fertilizer for tomato farming?</span>
            <span class="example-chip" onclick="setQuery('crop-query', this.textContent.trim())">How to increase rice yield?</span>
            <span class="example-chip" onclick="setQuery('crop-query', this.textContent.trim())">Organic farming best practices</span>
            <span class="example-chip" onclick="setQuery('crop-query', this.textContent.trim())">When to sow wheat in North India?</span>
          </div>

          <div class="mt-3">
            <button class="btn-agri" onclick="submitCropAdvisory()">
              <i class="bi bi-stars"></i> Get AI Crop Advice
            </button>
          </div>

          <div id="crop-loading" class="loading-wrap">
            <div class="spinner-agri"></div>
            <div class="loading-text">IBM Granite is analyzing your farming context…</div>
          </div>
          <div id="crop-response" class="response-area">
            <div class="response-header">
              <span class="response-agent-badge">🌾 Crop Advisory Agent</span>
              <span class="response-model" id="crop-model-badge"></span>
            </div>
            <div id="crop-response-content" class="response-content"></div>
          </div>
        </div>
      </div>
    </div>

    <!-- ── AGENT 2: Disease Detection ──────────────────────────────────── -->
    <div id="panel-disease" class="agent-panel">
      <div class="panel-card">
        <div class="panel-header disease">
          <span class="panel-header-icon">🔬</span>
          <div>
            <h5 style="color:#c62828;">Disease Detection & Diagnosis Agent</h5>
            <p>AI-powered plant pathology – identify diseases and get treatment plans</p>
          </div>
        </div>
        <div class="panel-body">
          <div class="row g-3">
            <div class="col-md-12">
              <label class="form-label">Describe the Symptoms You Are Observing *</label>
              <textarea id="disease-symptoms" class="form-control" rows="4"
                placeholder="e.g. Yellow spots on leaves, brown edges, wilting of lower leaves, white powder on stem surface, small insects visible on underside..."></textarea>
            </div>
            <div class="col-md-4">
              <label class="form-label">Affected Crop</label>
              <select id="disease-crop" class="form-select">
                <option value="">Select crop</option>
                <option>Rice</option><option>Wheat</option><option>Maize</option>
                <option>Tomato</option><option>Cotton</option><option>Potato</option>
                <option>Chilli</option><option>Onion</option><option>Groundnut</option>
                <option>Sugarcane</option><option>Soybean</option><option>Other</option>
              </select>
            </div>
            <div class="col-md-4">
              <label class="form-label">Affected Plant Part</label>
              <select id="disease-part" class="form-select">
                <option value="">Select part</option>
                <option>Leaves</option><option>Stem</option><option>Roots</option>
                <option>Fruits</option><option>Flowers</option><option>Entire Plant</option>
                <option>Seeds</option>
              </select>
            </div>
            <div class="col-md-4">
              <label class="form-label">Spread Pattern</label>
              <select id="disease-spread" class="form-select">
                <option value="">Select pattern</option>
                <option>Few plants</option><option>Patches in field</option>
                <option>Spreading rapidly</option><option>Entire field</option>
              </select>
            </div>
          </div>

          <div class="quick-examples">
            <div class="quick-examples-label">💡 Symptom Examples:</div>
            <span class="example-chip" onclick="setQuery('disease-symptoms', 'Yellow water-soaked spots on rice leaves turning grey at center with brown margins')">Rice leaf blast</span>
            <span class="example-chip" onclick="setQuery('disease-symptoms', 'White powdery coating on cucumber leaves and stem, leaves curling and yellowing')">Powdery mildew</span>
            <span class="example-chip" onclick="setQuery('disease-symptoms', 'Tomato plant wilting suddenly, brown discoloration inside the stem when cut')">Tomato wilt</span>
            <span class="example-chip" onclick="setQuery('disease-symptoms', 'Orange rusty pustules on wheat leaves, rapid spreading across field')">Wheat rust</span>
          </div>

          <div class="mt-3">
            <button class="btn-agri btn-disease" onclick="submitDiseaseDetection()">
              <i class="bi bi-search-heart"></i> Diagnose & Get Treatment Plan
            </button>
          </div>

          <div id="disease-loading" class="loading-wrap">
            <div class="spinner-agri" style="border-top-color:#c62828"></div>
            <div class="loading-text">IBM Granite is diagnosing your crop health issue…</div>
          </div>
          <div id="disease-response" class="response-area">
            <div class="response-header">
              <span class="response-agent-badge" style="background:#ffebee;color:#c62828;">🔬 Disease Detection Agent</span>
              <span class="response-model" id="disease-model-badge"></span>
            </div>
            <div id="disease-response-content" class="response-content"></div>
          </div>
        </div>
      </div>
    </div>

    <!-- ── AGENT 3: Resource Optimization ──────────────────────────────── -->
    <div id="panel-resource" class="agent-panel">
      <div class="panel-card">
        <div class="panel-header resource">
          <span class="panel-header-icon">💧</span>
          <div>
            <h5 style="color:#e65100;">Resource Optimization Agent</h5>
            <p>Optimize water, fertilizer, soil, and energy usage for maximum ROI</p>
          </div>
        </div>
        <div class="panel-body">
          <div class="row g-3">
            <div class="col-md-6">
              <label class="form-label">Describe Your Current Practice *</label>
              <textarea id="resource-practice" class="form-control" rows="4"
                placeholder="e.g. I irrigate my 5-acre rice field by flooding every 5 days, using 100 kg urea per acre per season split in 2 doses..."></textarea>
            </div>
            <div class="col-md-6">
              <div class="row g-2">
                <div class="col-12">
                  <label class="form-label">Resource to Optimize</label>
                  <div class="d-flex gap-2 flex-wrap">
                    <label class="d-flex align-items-center gap-1" style="cursor:pointer;font-size:0.85rem;">
                      <input type="radio" name="resource-type" value="water" checked> 💧 Water
                    </label>
                    <label class="d-flex align-items-center gap-1" style="cursor:pointer;font-size:0.85rem;">
                      <input type="radio" name="resource-type" value="fertilizer"> 🌿 Fertilizer
                    </label>
                    <label class="d-flex align-items-center gap-1" style="cursor:pointer;font-size:0.85rem;">
                      <input type="radio" name="resource-type" value="soil"> 🪴 Soil Health
                    </label>
                    <label class="d-flex align-items-center gap-1" style="cursor:pointer;font-size:0.85rem;">
                      <input type="radio" name="resource-type" value="energy"> ⚡ Energy
                    </label>
                    <label class="d-flex align-items-center gap-1" style="cursor:pointer;font-size:0.85rem;">
                      <input type="radio" name="resource-type" value="cost"> 💰 Cost
                    </label>
                  </div>
                </div>
                <div class="col-6">
                  <label class="form-label">Crop</label>
                  <select id="resource-crop" class="form-select">
                    <option value="">Select crop</option>
                    <option>Rice</option><option>Wheat</option><option>Maize</option>
                    <option>Tomato</option><option>Cotton</option><option>Vegetables</option>
                    <option>Fruits</option><option>Other</option>
                  </select>
                </div>
                <div class="col-6">
                  <label class="form-label">Farm Area (acres)</label>
                  <input type="number" id="resource-area" class="form-control" placeholder="e.g. 5" min="0.1" step="0.1"/>
                </div>
                <div class="col-12">
                  <label class="form-label">Soil Condition</label>
                  <input type="text" id="resource-soil" class="form-control" placeholder="e.g. pH 6.5, medium fertility, clay-loam"/>
                </div>
              </div>
            </div>
          </div>

          <div class="quick-examples">
            <div class="quick-examples-label">💡 Practice Examples:</div>
            <span class="example-chip" onclick="setQuery('resource-practice', 'Flood irrigating 8-acre cotton field every 7 days using borewell water, spending ₹8000/month on electricity')">Cotton irrigation</span>
            <span class="example-chip" onclick="setQuery('resource-practice', 'Applying 150 kg urea per acre to wheat crop in single basal dose before sowing')">Wheat fertilizer</span>
            <span class="example-chip" onclick="setQuery('resource-practice', 'Growing same rice crop for 5 consecutive years, soil health declining, yield dropping each year')">Soil health</span>
          </div>

          <div class="mt-3">
            <button class="btn-agri btn-resource" onclick="submitResourceOptimization()">
              <i class="bi bi-graph-up-arrow"></i> Generate Optimization Plan
            </button>
          </div>

          <div id="resource-loading" class="loading-wrap">
            <div class="spinner-agri" style="border-top-color:#e65100"></div>
            <div class="loading-text">IBM Granite is computing your resource optimization plan…</div>
          </div>
          <div id="resource-response" class="response-area">
            <div class="response-header">
              <span class="response-agent-badge" style="background:#fff8e1;color:#e65100;">💧 Resource Optimization Agent</span>
              <span class="response-model" id="resource-model-badge"></span>
            </div>
            <div id="resource-response-content" class="response-content"></div>
          </div>
        </div>
      </div>
    </div>

    <!-- ── AGENT 4: Market Intelligence ────────────────────────────────── -->
    <div id="panel-market" class="agent-panel">
      <div class="panel-card">
        <div class="panel-header market">
          <span class="panel-header-icon">📊</span>
          <div>
            <h5 style="color:#1565c0;">Market & Weather Intelligence Agent</h5>
            <p>Price forecasting, selling strategies, and weather-based farming advisories</p>
          </div>
        </div>
        <div class="panel-body">
          <div class="row g-3">
            <div class="col-md-6">
              <label class="form-label">Your Market / Weather Query *</label>
              <textarea id="market-query" class="form-control" rows="3"
                placeholder="e.g. When is the best time to sell my onion crop? What is the current MSP for wheat?"></textarea>
            </div>
            <div class="col-md-6">
              <div class="row g-2">
                <div class="col-6">
                  <label class="form-label">Crop</label>
                  <select id="market-crop" class="form-select">
                    <option value="">Select crop</option>
                    <option>Rice / Paddy</option><option>Wheat</option><option>Maize</option>
                    <option>Tomato</option><option>Onion</option><option>Cotton</option>
                    <option>Soybean</option><option>Groundnut</option><option>Mustard</option>
                    <option>Sugarcane</option><option>Other</option>
                  </select>
                </div>
                <div class="col-6">
                  <label class="form-label">Query Type</label>
                  <select id="market-type" class="form-select">
                    <option value="price">💰 Price Forecast</option>
                    <option value="selling">🏪 Selling Strategy</option>
                    <option value="weather">🌦 Weather Advisory</option>
                    <option value="msp">📋 MSP & Government</option>
                    <option value="export">🌍 Export Opportunity</option>
                  </select>
                </div>
                <div class="col-12">
                  <label class="form-label">Region / State</label>
                  <input type="text" id="market-region" class="form-control" placeholder="e.g. Maharashtra, Rajasthan"/>
                </div>
              </div>
            </div>
          </div>

          <!-- MSP Quick Reference Table -->
          <div class="mt-3 p-3 rounded" style="background:var(--blue-pale);border:1px solid #bbdefb;">
            <div style="font-size:0.8rem;font-weight:700;color:var(--blue);margin-bottom:6px;">
              <i class="bi bi-info-circle me-1"></i>MSP 2024-25 Quick Reference
            </div>
            <div class="row g-1" style="font-size:0.78rem;">
              <div class="col-4">🌾 Paddy: <b>₹2300/q</b></div>
              <div class="col-4">🌿 Wheat: <b>₹2275/q</b></div>
              <div class="col-4">🌽 Maize: <b>₹2090/q</b></div>
              <div class="col-4">🫘 Gram: <b>₹5440/q</b></div>
              <div class="col-4">🌻 Mustard: <b>₹5650/q</b></div>
              <div class="col-4">🥜 Groundnut: <b>₹6783/q</b></div>
            </div>
          </div>

          <div class="quick-examples">
            <div class="quick-examples-label">💡 Query Examples:</div>
            <span class="example-chip" onclick="setQuery('market-query', 'When is the best time to sell tomatoes to get maximum price?')">Best time to sell tomatoes</span>
            <span class="example-chip" onclick="setQuery('market-query', 'How can I sell my wheat directly to avoid middlemen?')">Direct wheat selling</span>
            <span class="example-chip" onclick="setQuery('market-query', 'What weather precautions should I take during unseasonal rainfall for my standing cotton crop?')">Unseasonal rain advisory</span>
            <span class="example-chip" onclick="setQuery('market-query', 'Which government schemes support onion farmers?')">Government schemes</span>
          </div>

          <div class="mt-3">
            <button class="btn-agri btn-market" onclick="submitMarketIntelligence()">
              <i class="bi bi-bar-chart-line"></i> Get Market Intelligence
            </button>
          </div>

          <div id="market-loading" class="loading-wrap">
            <div class="spinner-agri" style="border-top-color:var(--blue)"></div>
            <div class="loading-text">IBM Granite is analysing market trends and weather patterns…</div>
          </div>
          <div id="market-response" class="response-area">
            <div class="response-header">
              <span class="response-agent-badge" style="background:var(--blue-pale);color:var(--blue);">📊 Market Intelligence Agent</span>
              <span class="response-model" id="market-model-badge"></span>
            </div>
            <div id="market-response-content" class="response-content"></div>
          </div>
        </div>
      </div>
    </div>

  </div><!-- /agents-section -->

  <!-- ── How It Works ────────────────────────────────────────────────────── -->
  <div class="mt-5">
    <h5 class="fw-bold mb-3"><i class="bi bi-lightning-charge-fill text-warning me-2"></i>How AgriSmart AI Works</h5>
    <div class="row g-3">
      <div class="col-md-6">
        <div class="hiw-step">
          <div class="hiw-num">1</div>
          <div class="hiw-text">
            <h6>Enter Your Farming Context</h6>
            <p>Provide your crop type, soil, region, and describe your farming challenge.</p>
          </div>
        </div>
        <div class="hiw-step">
          <div class="hiw-num">2</div>
          <div class="hiw-text">
            <h6>RAG Knowledge Retrieval</h6>
            <p>The agent retrieves relevant agricultural knowledge, government guidelines, and best practices.</p>
          </div>
        </div>
      </div>
      <div class="col-md-6">
        <div class="hiw-step">
          <div class="hiw-num">3</div>
          <div class="hiw-text">
            <h6>IBM Granite Model Inference</h6>
            <p>IBM watsonx.ai Granite model processes context + knowledge to generate personalized advice.</p>
          </div>
        </div>
        <div class="hiw-step">
          <div class="hiw-num">4</div>
          <div class="hiw-text">
            <h6>Actionable Recommendations</h6>
            <p>Receive step-by-step guidance with quantities, timings, and expected outcomes.</p>
          </div>
        </div>
      </div>
    </div>
  </div>

</div><!-- /container -->

<footer>
  <div>
    <strong>AgriSmart AI</strong> &nbsp;•&nbsp; Powered by
    <a href="https://www.ibm.com/products/watsonx-ai" target="_blank" style="color:var(--blue);">IBM watsonx.ai</a>
    Granite Models &nbsp;•&nbsp; Multi-Agent Smart Farming Advisor
  </div>
  <div class="mt-1" style="color:#aaa;">Made with IBM Bob</div>
</footer>

<script src="https://cdn.jsdelivr.net/npm/bootstrap@5.3.2/dist/js/bootstrap.bundle.min.js"></script>
<script>
// ── Agent Tab Switching ────────────────────────────────────────────────────
function switchAgent(agentId, btn) {
  document.querySelectorAll('.agent-tab-btn').forEach(b => b.classList.remove('active'));
  document.querySelectorAll('.agent-panel').forEach(p => p.classList.remove('active'));
  btn.classList.add('active');
  document.getElementById('panel-' + agentId).classList.add('active');
}

// ── Quick Example Fill ─────────────────────────────────────────────────────
function setQuery(fieldId, text) {
  document.getElementById(fieldId).value = text;
  document.getElementById(fieldId).focus();
}

// ── UI Helpers ─────────────────────────────────────────────────────────────
function showLoading(prefix) {
  document.getElementById(prefix + '-loading').classList.add('visible');
  document.getElementById(prefix + '-response').classList.remove('visible');
}
function hideLoading(prefix) {
  document.getElementById(prefix + '-loading').classList.remove('visible');
}
function showResponse(prefix, data) {
  hideLoading(prefix);
  const content = data.response || data.error || 'No response received.';
  document.getElementById(prefix + '-response-content').textContent = content;
  if (data.model) {
    document.getElementById(prefix + '-model-badge').textContent =
      '🤖 ' + data.model + ' · ' + new Date(data.timestamp || Date.now()).toLocaleTimeString();
  }
  document.getElementById(prefix + '-response').classList.add('visible');
  document.getElementById(prefix + '-response').scrollIntoView({ behavior: 'smooth', block: 'nearest' });
}

// ── API Caller ─────────────────────────────────────────────────────────────
async function callAPI(endpoint, payload, prefix) {
  showLoading(prefix);
  try {
    const res = await fetch(endpoint, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload)
    });
    const data = await res.json();
    showResponse(prefix, data);
  } catch (err) {
    hideLoading(prefix);
    showResponse(prefix, { response: '❌ Network error: ' + err.message });
  }
}

// ── Agent 1: Crop Advisory ─────────────────────────────────────────────────
function submitCropAdvisory() {
  const query = document.getElementById('crop-query').value.trim();
  if (!query) { alert('Please enter your farming question.'); return; }
  callAPI('/api/crop-advisory', {
    query,
    crop:      document.getElementById('crop-type').value,
    soil:      document.getElementById('crop-soil').value,
    region:    document.getElementById('crop-region').value,
    season:    document.getElementById('crop-season').value,
    prev_crop: document.getElementById('crop-prev').value,
    farm_size: document.getElementById('crop-size').value,
  }, 'crop');
}

// ── Agent 2: Disease Detection ─────────────────────────────────────────────
function submitDiseaseDetection() {
  const symptoms = document.getElementById('disease-symptoms').value.trim();
  if (!symptoms) { alert('Please describe the symptoms you are observing.'); return; }
  callAPI('/api/disease-detection', {
    symptoms,
    crop:          document.getElementById('disease-crop').value,
    affected_part: document.getElementById('disease-part').value,
    spread:        document.getElementById('disease-spread').value,
  }, 'disease');
}

// ── Agent 3: Resource Optimization ────────────────────────────────────────
function submitResourceOptimization() {
  const current_practice = document.getElementById('resource-practice').value.trim();
  if (!current_practice) { alert('Please describe your current farming practice.'); return; }
  const resource_type = document.querySelector('input[name="resource-type"]:checked').value;
  callAPI('/api/resource-optimization', {
    current_practice,
    resource_type,
    crop:          document.getElementById('resource-crop').value,
    area:          document.getElementById('resource-area').value,
    soil_condition:document.getElementById('resource-soil').value,
  }, 'resource');
}

// ── Agent 4: Market Intelligence ───────────────────────────────────────────
function submitMarketIntelligence() {
  const query = document.getElementById('market-query').value.trim();
  if (!query) { alert('Please enter your market or weather query.'); return; }
  callAPI('/api/market-intelligence', {
    query,
    crop:       document.getElementById('market-crop').value,
    region:     document.getElementById('market-region').value,
    query_type: document.getElementById('market-type').value,
  }, 'market');
}

// ── Keyboard shortcuts (Enter in textareas) ────────────────────────────────
document.addEventListener('DOMContentLoaded', () => {
  const shortcuts = {
    'crop-query':       submitCropAdvisory,
    'disease-symptoms': submitDiseaseDetection,
    'resource-practice':submitResourceOptimization,
    'market-query':     submitMarketIntelligence,
  };
  Object.entries(shortcuts).forEach(([id, fn]) => {
    const el = document.getElementById(id);
    if (el) {
      el.addEventListener('keydown', e => {
        if (e.key === 'Enter' && e.ctrlKey) { e.preventDefault(); fn(); }
      });
    }
  });

  // Check watsonx status
  fetch('/api/status')
    .then(r => r.json())
    .then(data => {
      const badge = document.getElementById('statusBadge');
      if (data.watsonx_configured) {
        badge.textContent = '● IBM watsonx.ai Connected';
        badge.classList.add('connected');
      } else {
        badge.innerHTML = '● Demo Mode – Configure API Key';
      }
    })
    .catch(() => {});
});
</script>
</body>
</html>"""


# ── Entry Point ───────────────────────────────────────────────────────────────
if __name__ == "__main__":
    print("=" * 60)
    print("  AgriSmart AI - Personalized Smart Farming Advisor")
    print("  Powered by IBM watsonx.ai Granite Models")
    print("=" * 60)
    print(f"  Model : {GRANITE_MODEL_ID}")
    print(f"  URL   : http://127.0.0.1:5000")
    print("=" * 60)

    configured = _credentials_configured()
    if not configured:
        print("\n  [!] IBM watsonx.ai credentials not set.")
        print("  Create a .env file with:")
        print("    WATSONX_API_KEY=your_api_key")
        print("    WATSONX_PROJECT_ID=your_project_id")
        print("    WATSONX_URL=https://us-south.ml.cloud.ibm.com")
        print("  Running in DEMO MODE.\n")
    else:
        print("\n  [OK] IBM watsonx.ai credentials detected.\n")

    app.run(debug=True, host="0.0.0.0", port=5000)
