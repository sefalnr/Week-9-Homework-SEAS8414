import os, json
import google.generativeai as genai # type: ignore

def _prompt_from(summary: dict) -> str:
    return f"""
Act as a senior SOC analyst. Based on this DGA decision and explanation,
return ONLY a JSON object with keys:
  "summary", "risk_level", "recommended_actions", "communication_draft".

Input:
{json.dumps(summary, indent=2)}
"""

def generate_prescriptive_plan(summary: dict) -> dict:
    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        return {"error": "GEMINI_API_KEY not set"}
    genai.configure(api_key=api_key)
    model = genai.GenerativeModel("gemini-1.5-flash")
    text = model.generate_content(_prompt_from(summary)).text.strip()
    text = text.lstrip("```json").lstrip("```").rstrip("```").strip()
    return json.loads(text)
