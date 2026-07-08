"""
outreach.py — Drafts an initial outreach email to a funder, grounded in the
same fit assessment and PEAS evidence used for the recommendation.

This closes the loop the brief asks for: not just "should we pursue this",
but something a fundraiser can act on immediately. Uses the same structured-
output pattern as analysis.py so the subject/body split is reliable, not
scraped out of free text.
"""

import json
from openai import OpenAI
from analysis import DEFAULT_MODEL

OUTREACH_SCHEMA = {
    "name": "funder_outreach_draft",
    "strict": True,
    "schema": {
        "type": "object",
        "properties": {
            "subject_line": {"type": "string"},
            "email_body": {
                "type": "string",
                "description": "Full email body, professional tone, ready to be lightly edited and sent. Plain text with paragraph breaks (\\n\\n between paragraphs), no markdown formatting."
            }
        },
        "required": ["subject_line", "email_body"],
        "additionalProperties": False
    }
}

SYSTEM_PROMPT = """You are drafting an initial outreach email from PEAS (a UK-registered charity, \
Promoting Equality in African Schools) to a prospective funder, on behalf of PEAS's fundraising team.

You are given: the fit assessment already produced for this funder (recommendation, key factors, \
evidence), and the funder's stated priorities.

Write a concise, professional, warm-but-not-fawning outreach email that:
1. Opens by referencing the funder's specific stated priorities (not generically praising them)
2. Draws a clear, specific line between those priorities and PEAS's actual work, using the key \
factors already identified in the assessment
3. Proposes a concrete next step (e.g. a short call, or an invitation to review a fuller proposal)
4. Is no longer than 200-250 words in the body
5. Does NOT overstate the case — if the assessment noted gaps or caveats, the email should still \
be honest, not oversell fit that isn't solidly evidenced
6. Signs off generically as "The PEAS Partnerships Team" (no fabricated individual name)

Do not invent PEAS facts or figures not present in the assessment provided to you."""


def build_user_prompt(assessment_result: dict, funder_priorities_text: str) -> str:
    factors_text = "\n".join(
        f"- {f['factor']}: {f['explanation']} (grounded in: {f['grounded_in']})"
        for f in assessment_result.get("key_factors", [])
    )
    gaps_text = "\n".join(f"- {g}" for g in assessment_result.get("gaps_and_risks", []))

    return f"""FUNDER: {assessment_result.get('funder_name', 'N/A')}

FUNDER'S STATED PRIORITIES:
{funder_priorities_text}

FIT ASSESSMENT ALREADY PRODUCED:
Recommendation: {assessment_result.get('recommendation', 'N/A')}
Summary: {assessment_result.get('recommendation_summary', '')}

Key factors:
{factors_text or '(none)'}

Gaps and risks noted:
{gaps_text or '(none)'}

Draft the outreach email now."""


def generate_outreach(client: OpenAI, assessment_result: dict, funder_priorities_text: str, model=DEFAULT_MODEL):
    user_prompt = build_user_prompt(assessment_result, funder_priorities_text)

    response = client.chat.completions.create(
        model=model,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_prompt},
        ],
        response_format={"type": "json_schema", "json_schema": OUTREACH_SCHEMA},
        temperature=0.4,
    )

    return json.loads(response.choices[0].message.content)
