import requests
import json
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config


def build_prompt(summary: dict) -> str:
    products = "\n".join([
        f"  - {name}: ${data['revenue']:,.0f} revenue, {data['units']:,.0f} units"
        for name, data in summary["product_breakdown"].items()
    ])
    
    regions = "\n".join([
        f"  - {name}: ${data['revenue']:,.0f} revenue, {data['units']:,.0f} units"
        for name, data in summary["regional_breakdown"].items()
    ])
    
    reps = "\n".join([
        f"  - {name}: ${data['revenue']:,.0f} revenue, {data['transactions']} transactions"
        for name, data in summary["rep_performance"].items()
    ])
    
    monthly = "\n".join([
        f"  - {month}: ${data['revenue']:,.0f} revenue"
        for month, data in summary["monthly_trend"].items()
    ])
    
    prompt = f"""You are a senior business analyst. Analyse the following sales data and write a concise executive summary.

SALES DATA SUMMARY
Period: {summary['date_range']}
Total Revenue: ${summary['total_revenue']:,.2f}
Total Cost: ${summary['total_cost']:,.2f}
Total Profit: ${summary['total_profit']:,.2f}
Profit Margin: {summary['profit_margin_pct']}%
Units Sold: {summary['total_units_sold']}
Return Rate: {summary['return_rate_pct']}%

PRODUCT PERFORMANCE:
{products}

REGIONAL PERFORMANCE:
{regions}

SALES REP PERFORMANCE:
{reps}

MONTHLY TREND:
{monthly}

Write a structured analysis with these FOUR sections. Use plain text — no markdown, no bullet points, no asterisks.

EXECUTIVE SUMMARY
Write 2-3 sentences summarising overall business performance.

KEY FINDINGS
Write 3-4 sentences highlighting the most important insights from product, regional, and rep performance data.

TRENDS AND PATTERNS
Write 2-3 sentences describing any notable trends in the monthly data and what they might indicate.

RECOMMENDATIONS
Write 3 specific, actionable recommendations based on the data. Number them 1, 2, 3.

Keep the entire response under 400 words. Be specific — use the actual numbers from the data."""
    
    return prompt


def call_ollama(prompt: str) -> str:
    url = f"{config.OLLAMA_BASE_URL}/api/generate"
    
    payload = {
        "model": config.MODEL_NAME,
        "prompt": prompt,
        "stream": False,
        "options": {
            "temperature": config.TEMPERATURE,
            "num_predict": config.MAX_TOKENS,
        }
    }
    
    try:
        print(f"  Calling {config.MODEL_NAME} via Ollama...")
        response = requests.post(url, json=payload, timeout=120)
        response.raise_for_status()
        
        result = response.json()
        return result["response"].strip()
    
    except requests.exceptions.ConnectionError:
        raise RuntimeError(
            "Cannot connect to Ollama. Is it running?\n"
            "Start it with: ollama serve\n"
            "Then verify with: ollama list"
        )
    
    except requests.exceptions.HTTPError as e:
        if response.status_code == 404:
            raise RuntimeError(
                f"Model '{config.MODEL_NAME}' not found.\n"
                f"Pull it with: ollama pull {config.MODEL_NAME}"
            )
        raise RuntimeError(f"Ollama API error: {e}")
    
    except requests.exceptions.Timeout:
        raise RuntimeError(
            "Ollama timed out after 120 seconds.\n"
            "Try a smaller model (llama3.2:1b) or reduce MAX_TOKENS in config.py"
        )


def generate_insights(summary: dict) -> str:
    prompt = build_prompt(summary)
    return call_ollama(prompt)


def parse_sections(raw_text: str) -> dict:
    sections = {
        "executive_summary": "",
        "key_findings": "",
        "trends_and_patterns": "",
        "recommendations": "",
    }
    
    section_markers = {
        "EXECUTIVE SUMMARY": "executive_summary",
        "KEY FINDINGS": "key_findings",
        "TRENDS AND PATTERNS": "trends_and_patterns",
        "RECOMMENDATIONS": "recommendations",
    }
    
    current_section = None
    lines = raw_text.split("\n")
    
    for line in lines:
        line_upper = line.strip().upper()
        
        matched = False
        for marker, key in section_markers.items():
            if marker in line_upper:
                current_section = key
                matched = True
                break
        
        if not matched and current_section and line.strip():
            sections[current_section] += line.strip() + " "
    
    for key in sections:
        sections[key] = sections[key].strip()
    
    if not any(sections.values()):
        sections["executive_summary"] = raw_text.strip()
    
    return sections

def build_screening_prompt(screening_data: dict) -> str:   #الداتا تستقبل بيانات فحص على شكل ديكشنري  وترجع نص من نوع سترينق 
    data = json.dumps(screening_data, indent=2)   #  يحول البيانات من ديكشنري الى json مرتب حتى نضعها داخل تعليمات المرسله الى  Llama 
    shap_details = prepare_shap_explanation(screening_data)
    prompt = f""".                                          
You are an AI assistant for autism screening.

Analyze the following screening data:

{data}
PREPARED SHAP EXPLANATION:
{shap_details}

Include every provided feature and its SHAP value.
Use the prepared contribution directions.
Do not claim that a provided value is missing.
Do not invent additional explanations.

Explain why the screening model produced
its prediction (ASD or TD).

Use the observed movements (if any), the measured
features in shap_explanation and their feature_types.

Do not invent information or change
the screening result.

If the evidence is insufficient, state that.
Do not assume the direction of SHAP values
if the target class is not specified.

This is a screening result, not a medical diagnosis.
 Write the report using these four sections:

SCREENING RESULT
Report the prediction and model confidence.

OBSERVED BEHAVIORS
If "movements" is empty, write: No counted behaviours were observed; the model used measured features.
Otherwise describe the observed movements and their counts.

PREDICTION EXPLANATION
Explain the model prediction using the available
SHAP evidence. Do not invent missing explanations.

LIMITATIONS
Explain the limitations of the screening result.

Use plain text with these exact section headings.
Keep the report under 300 words.
 STRICT RULES:

1. Never change the original prediction.
2. Never invent movements or numerical values.
3. Do not interpret model confidence as a
   clinical probability or error rate.
4. Explain SHAP contributions only when the
   target class and output scale are provided.
5. If the evidence is insufficient, clearly
   state that the prediction cannot be fully explained.
6. Do not provide a medical diagnosis.

SHAP INTERPRETATION RULES:

If shap_target_class and shap_output_scale
are provided, explain the SHAP contributions.

Positive SHAP values increase the model output
for the specified target class.

Negative SHAP values decrease the model output
for the specified target class.

If either field is missing, state that the
available SHAP information is insufficient.

FEATURE TYPE RULES (use "feature_types" in the data):
- recording_context and detection_quality describe how the video was
  recorded or how well body parts were detected. Never describe them as
  something the child did.
- movement and scene_geometry describe the whole scene (child, examiner,
  caregivers), not the child alone.
- After the feature list, add one sentence stating how many of the listed
  features are recording_context or detection_quality.
Do not infer reasons from movement counts alone.
Do not treat SHAP values as clinical evidence.
MANDATORY OUTPUT FORMAT:

In SCREENING RESULT, use this sentence format:
The screening model predicted [prediction] with a confidence score of [confidence].

In OBSERVED BEHAVIORS, when movements are provided, use this format:
- [movement name]: [count]

In PREDICTION EXPLANATION, when SHAP metadata is available, use this format:
- [feature name] (SHAP value: [value]) [contribution direction] [feature type].
Keep the feature name exactly as written in shap_explanation,
with underscores replaced by spaces.

Replace all placeholders with the actual input data.
Use digits instead of spelling out numbers.
Never describe the screening prediction as a diagnosis.

If the SHAP target class and output scale are provided,
do not claim that they are missing.
"""
    return prompt

def generate_screening_insights(screening_data: dict) -> str: #تعريف الداله تستقبل البيانات الفحص وترجع التفسير على شكل نص 
    prompt = build_screening_prompt(screening_data) # يحهز البيانات  والتعلسمات باستخدام الداله الي اختبرناها
    return call_ollama(prompt)  # يرسل التعليمات الى. اللاما 

def parse_screening_sections(raw_text: str) -> dict:
    sections = {
        "screening_result": "",
        "observed_behaviors": "",
        "prediction_explanation": "",
        "limitations": "",
    }

    section_markers = {
        "SCREENING RESULT": "screening_result",
        "OBSERVED BEHAVIORS": "observed_behaviors",
        "PREDICTION EXPLANATION": "prediction_explanation",
        "LIMITATIONS": "limitations",
    }

    current_section = None

    for line in raw_text.split("\n"):
        line_upper = line.strip().strip("*# ").rstrip(":").upper()

        if line_upper in section_markers:
            current_section = section_markers[line_upper]

        elif current_section and line.strip():
            sections[current_section] += line.strip() + "\n"
    for key in sections:
        sections[key] = sections[key].strip()

    return sections
def has_shap_information(screening_data: dict) -> bool:  #وظيفه الداله التحسقق من وجود المعلومات اللازمه للتفسير راح يرجع قميه true or false
    return bool(
        screening_data.get("shap_target_class")
        and screening_data.get("shap_output_scale")
        and screening_data.get("shap_explanation")
    )
def prepare_shap_explanation(screening_data: dict) -> str:
    if not has_shap_information(screening_data):
        return "Insufficient SHAP information."

    target = screening_data["shap_target_class"]
    lines = []

    for feature, value in screening_data["shap_explanation"].items():
        name = feature.replace("_", " ")

        if value > 0:
            direction = "increases"
        elif value < 0:
            direction = "decreases"
        else:
            direction = "does not change"

        lines.append(
            f"{name}: SHAP value {value}, "
            f"{direction} the model output for {target}."
        )

    return "\n".join(lines)