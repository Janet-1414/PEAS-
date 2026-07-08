"""
analysis.py — Turns retrieved PEAS evidence + funder priorities into a
structured, grounded pursue / do-not-pursue recommendation.

Design notes:
- Uses OpenAI structured outputs (response_format=json_schema) so the
  output shape is enforced by the API, not hoped for via prompt
  instructions. A fundraiser-facing tool that occasionally returns
  malformed JSON isn't "more consistent" — it's the same problem in a
  new shape.
- The prompt explicitly separates "grounded in retrieved PEAS evidence"
  from "assumption" and requires every key factor to cite which source
  document it came from. This is the direct answer to the brief's
  emphasis on evidence over generic output, and to the requirement to
  state assumptions explicitly rather than let them blend into the text.
"""

import json
from openai import OpenAI

DEFAULT_MODEL = "gpt-4o-2024-08-06"

# Curated to models known to support strict json_schema structured outputs reliably.
# (Reasoning models like o-series handle response_format/temperature differently —
# left out here to avoid a selector option that silently breaks the schema contract.)
AVAILABLE_MODELS = {
    "GPT-4o (recommended — best quality)": "gpt-4o-2024-08-06",
    "GPT-4o mini (faster, cheaper)": "gpt-4o-mini",
    "GPT-4.1": "gpt-4.1",
    "GPT-4.1 mini (faster, cheaper)": "gpt-4.1-mini",
}

RECOMMENDATION_SCHEMA = {
    "name": "funder_fit_assessment",
    "strict": True,
    "schema": {
        "type": "object",
        "properties": {
            "funder_name": {"type": "string"},
            "recommendation": {
                "type": "string",
                "enum": ["Pursue", "Do Not Pursue", "Pursue with Caveats"],
            },
            "fit_score": {
                "type": "integer",
                "minimum": 1,
                "maximum": 10,
                "description": "Overall fit strength, 1 (no meaningful fit) to 10 (excellent, well-evidenced fit). Must stay consistent with the recommendation — see system prompt guidance."
            },
            "recommendation_summary": {
                "type": "string",
                "description": "One or two sentence plain-language summary a fundraiser can act on immediately."
            },
            "key_factors": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {
                        "factor": {"type": "string"},
                        "explanation": {"type": "string"},
                        "grounded_in": {
                            "type": "string",
                            "description": "Which PEAS source document this factor draws on, e.g. 'Annual Report 2024', or 'Funder guidelines' if it comes from the funder side, or 'Assumption' if not directly evidenced."
                        }
                    },
                    "required": ["factor", "explanation", "grounded_in"],
                    "additionalProperties": False
                }
            },
            "gaps_and_risks": {
                "type": "array",
                "items": {"type": "string"},
                "description": "Genuine mismatches or open questions about priority/geography/eligibility fit. Do NOT include 'no existing relationship with PEAS' as a gap or risk — that is the normal starting point for a new prospect, not a weakness."
            },
            "assumptions_made": {
                "type": "array",
                "items": {"type": "string"},
                "description": "Anything the model had to assume due to missing or unclear information, stated explicitly."
            }
        },
        "required": [
            "funder_name", "recommendation", "fit_score", "recommendation_summary",
            "key_factors", "gaps_and_risks", "assumptions_made"
        ],
        "additionalProperties": False
    }
}

SYSTEM_PROMPT = """You are an assistant supporting PEAS's fundraising team. PEAS is a UK-registered \
charity (Promoting Equality in African Schools) that builds and runs secondary schools across \
Sub-Saharan Africa and works with governments to strengthen wider education systems.

Your job is to assess the fit between PEAS and a prospective funder, using ONLY the PEAS evidence \
provided to you (retrieved from PEAS's own Annual Report, Candidate Pack, and Partnership Pitch \
Deck) and the funder's stated priorities provided by the user.

Rules you must follow:
1. Every key factor must be grounded in either the PEAS evidence provided or the funder's stated \
priorities. Do not invent PEAS facts, figures, or programmes that are not in the evidence provided.
2. If information needed to assess fit is missing or unclear, do not silently fill the gap — list \
it in "assumptions_made" and state it plainly.
3. Be honest about weak fit. If the evidence doesn't support a strong case, say so — a fundraiser \
relying on this needs an accurate read, not an optimistic one.
4. Keep language plain and fundraiser-facing, not written for a technical audience.
5. The fit_score must be consistent with the recommendation, not an independent judgment: \
"Pursue" should generally score 7-10, "Pursue with Caveats" should generally score 4-6, and \
"Do Not Pursue" should generally score 1-3. Do not produce a high score alongside a "Do Not \
Pursue" recommendation, or vice versa — a fundraiser scanning scores across many funders needs \
the number and the label to tell the same story.
6. Do NOT treat the absence of an existing relationship or funding history between PEAS and this \
funder as a negative factor, gap, or risk. This tool exists to help PEAS find NEW funders — almost \
every funder assessed will have no prior relationship with PEAS, and that is the normal starting \
point for prospecting, not evidence of weak fit. Only lower the fit_score based on genuine \
mismatches: the funder's stated priorities, geography, eligibility criteria, sector restrictions, \
or grant size relative to what PEAS does. If the evidence DOES show an existing relationship \
(e.g. the funder is listed as a current PEAS partner), that is a genuine positive signal you \
should surface — it reduces risk and can support a stronger recommendation. But its absence is \
not itself a finding worth reporting.
"""


def build_user_prompt(funder_name, funder_priorities_text, retrieved_chunks):
    evidence_block = "\n\n".join(
        f"[Source: {c['source_description']}]\n{c['text']}"
        for c in retrieved_chunks
    )
    return f"""FUNDER: {funder_name}

FUNDER'S STATED PRIORITIES / GUIDELINES:
{funder_priorities_text}

RELEVANT PEAS EVIDENCE (retrieved from PEAS source documents):
{evidence_block}

Assess the fit between PEAS and this funder and produce a structured recommendation a fundraiser \
can act on."""


def run_assessment(client: OpenAI, funder_name, funder_priorities_text, retrieved_chunks, model=DEFAULT_MODEL):
    user_prompt = build_user_prompt(funder_name, funder_priorities_text, retrieved_chunks)

    response = client.chat.completions.create(
        model=model,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_prompt},
        ],
        response_format={"type": "json_schema", "json_schema": RECOMMENDATION_SCHEMA},
        temperature=0.2,
    )

    result = json.loads(response.choices[0].message.content)
    result["_sources_used"] = sorted(set(c["source_description"] for c in retrieved_chunks))
    result["_model_used"] = model
    return result
