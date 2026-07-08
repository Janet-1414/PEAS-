"""
pdf_report.py — Renders a structured assessment result into a clean,
downloadable PDF a fundraiser could actually hand off or file.
"""

import io
from datetime import date
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import cm
from reportlab.lib import colors
from reportlab.platypus import (
    SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, ListFlowable, ListItem
)

# PEAS brand palette — pulled from PEAS's own partnership pitch deck
# (deep olive/forest green primary, warm amber secondary) rather than
# generic red/amber/green traffic-light colors.
PEAS_FOREST = colors.HexColor("#2F4B1E")     # deep olive-forest green — primary brand color
PEAS_OLIVE = colors.HexColor("#5C7A29")      # lighter olive accent
PEAS_AMBER = colors.HexColor("#C67D12")      # warm amber — caveats / secondary accent
PEAS_TERRACOTTA = colors.HexColor("#A8461E")  # warm terracotta — do-not-pursue, softer than pure red
PEAS_CREAM = colors.HexColor("#F6F4EC")      # warm off-white for subtle fills
PEAS_DARK = colors.HexColor("#2A2A26")       # warm near-black for body text

REC_COLORS = {
    "Pursue": PEAS_FOREST,
    "Pursue with Caveats": PEAS_AMBER,
    "Do Not Pursue": PEAS_TERRACOTTA,
}


def _styles():
    styles = getSampleStyleSheet()
    styles.add(ParagraphStyle(
        name="PeasTitle", fontSize=20, leading=24, textColor=PEAS_FOREST,
        spaceAfter=4, fontName="Helvetica-Bold"
    ))
    styles.add(ParagraphStyle(
        name="PeasSubtitle", fontSize=11, leading=14, textColor=colors.grey,
        spaceAfter=16
    ))
    styles.add(ParagraphStyle(
        name="SectionHeading", fontSize=13, leading=16, textColor=PEAS_FOREST,
        spaceBefore=14, spaceAfter=6, fontName="Helvetica-Bold"
    ))
    styles.add(ParagraphStyle(
        name="BodyText2", fontSize=10, leading=14, textColor=PEAS_DARK
    ))
    styles.add(ParagraphStyle(
        name="FactorLabel", fontSize=10.5, leading=13, textColor=PEAS_DARK,
        fontName="Helvetica-Bold"
    ))
    styles.add(ParagraphStyle(
        name="SourceTag", fontSize=8.5, leading=11, textColor=colors.grey,
        fontName="Helvetica-Oblique"
    ))
    return styles


def generate_pdf(result: dict) -> bytes:
    """Takes the structured assessment dict and returns PDF bytes."""
    buf = io.BytesIO()
    doc = SimpleDocTemplate(
        buf, pagesize=A4,
        topMargin=2 * cm, bottomMargin=2 * cm,
        leftMargin=2 * cm, rightMargin=2 * cm,
    )
    styles = _styles()
    story = []

    # Header
    story.append(Paragraph("PEAS Funder Fit Assessment", styles["PeasTitle"]))
    story.append(Paragraph(
        f"Funder: {result.get('funder_name', 'N/A')} &nbsp;|&nbsp; Generated {date.today().strftime('%d %B %Y')}",
        styles["PeasSubtitle"]
    ))
    rule = Table([[""]], colWidths=[17 * cm], rowHeights=[1.5])
    rule.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, -1), PEAS_OLIVE)]))
    story.append(rule)
    story.append(Spacer(1, 14))

    # Recommendation banner (with fit score, top of document)
    rec = result.get("recommendation", "N/A")
    score = result.get("fit_score")
    rec_color = REC_COLORS.get(rec, PEAS_DARK)
    banner_text = f"<b>Recommendation: {rec}</b>"
    if score is not None:
        banner_text += f"&nbsp;&nbsp;&nbsp;<b>Fit Score: {score}/10</b>"
    rec_table = Table(
        [[Paragraph(banner_text, ParagraphStyle(
            name="RecText", fontSize=13, textColor=colors.white, fontName="Helvetica-Bold"
        ))]],
        colWidths=[17 * cm]
    )
    rec_table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, -1), rec_color),
        ("TOPPADDING", (0, 0), (-1, -1), 10),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 10),
        ("LEFTPADDING", (0, 0), (-1, -1), 12),
    ]))
    story.append(rec_table)
    story.append(Spacer(1, 10))
    story.append(Paragraph(result.get("recommendation_summary", ""), styles["BodyText2"]))

    # Key factors — cream card with olive accent bar, not just plain paragraphs
    story.append(Paragraph("Key Factors", styles["SectionHeading"]))
    for f in result.get("key_factors", []):
        factor_content = [
            Paragraph(f.get("factor", ""), styles["FactorLabel"]),
            Paragraph(f.get("explanation", ""), styles["BodyText2"]),
            Paragraph(f"Grounded in: {f.get('grounded_in', '')}", styles["SourceTag"]),
        ]
        card = Table(
            [["", factor_content]],
            colWidths=[0.15 * cm, 16.6 * cm],
        )
        card.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (0, 0), PEAS_OLIVE),
            ("BACKGROUND", (1, 0), (1, 0), PEAS_CREAM),
            ("TOPPADDING", (1, 0), (1, 0), 8),
            ("BOTTOMPADDING", (1, 0), (1, 0), 8),
            ("LEFTPADDING", (1, 0), (1, 0), 10),
            ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ]))
        story.append(card)
        story.append(Spacer(1, 8))

    # Gaps and risks
    gaps = result.get("gaps_and_risks", [])
    if gaps:
        story.append(Paragraph("Gaps &amp; Risks", styles["SectionHeading"]))
        story.append(ListFlowable(
            [ListItem(Paragraph(g, styles["BodyText2"])) for g in gaps],
            bulletType="bullet"
        ))

    # Assumptions
    assumptions = result.get("assumptions_made", [])
    if assumptions:
        story.append(Paragraph("Assumptions Made", styles["SectionHeading"]))
        story.append(ListFlowable(
            [ListItem(Paragraph(a, styles["BodyText2"])) for a in assumptions],
            bulletType="bullet"
        ))

    # Sources
    sources = result.get("_sources_used", [])
    if sources:
        story.append(Paragraph("PEAS Sources Referenced", styles["SectionHeading"]))
        story.append(ListFlowable(
            [ListItem(Paragraph(s, styles["BodyText2"])) for s in sources],
            bulletType="bullet"
        ))

    story.append(Spacer(1, 16))
    story.append(Paragraph(
        "Generated by the PEAS Funder Fit Assessment prototype. Assumptions and gaps above should "
        "be reviewed by a fundraiser before this recommendation is acted on.",
        styles["SourceTag"]
    ))

    doc.build(story)
    buf.seek(0)
    return buf.read()


def generate_outreach_pdf(subject_line: str, email_body: str, funder_name: str) -> bytes:
    """Renders a drafted outreach email into a clean, letterhead-style PDF."""
    buf = io.BytesIO()
    doc = SimpleDocTemplate(
        buf, pagesize=A4,
        topMargin=2.5 * cm, bottomMargin=2.5 * cm,
        leftMargin=2.5 * cm, rightMargin=2.5 * cm,
    )
    styles = _styles()
    story = []

    story.append(Paragraph("PEAS", ParagraphStyle(
        name="Letterhead", fontSize=22, leading=26, textColor=PEAS_FOREST,
        fontName="Helvetica-Bold", spaceAfter=2
    )))
    story.append(Paragraph("Promoting Equality in African Schools", ParagraphStyle(
        name="LetterheadSub", fontSize=9, leading=12, textColor=PEAS_OLIVE,
        fontName="Helvetica-Oblique", spaceAfter=6
    )))
    rule = Table([[""]], colWidths=[16 * cm], rowHeights=[1.5])
    rule.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, -1), PEAS_OLIVE)]))
    story.append(rule)
    story.append(Spacer(1, 16))

    story.append(Paragraph(
        f"Outreach draft — {funder_name} &nbsp;|&nbsp; {date.today().strftime('%d %B %Y')}",
        styles["PeasSubtitle"]
    ))

    story.append(Paragraph("Subject", ParagraphStyle(
        name="SubjLabel", fontSize=9, textColor=colors.grey, fontName="Helvetica-Bold", spaceAfter=2
    )))
    story.append(Paragraph(subject_line, ParagraphStyle(
        name="SubjText", fontSize=12, leading=15, textColor=PEAS_DARK,
        fontName="Helvetica-Bold", spaceAfter=14
    )))

    for paragraph in email_body.split("\n\n"):
        if paragraph.strip():
            story.append(Paragraph(paragraph.strip().replace("\n", "<br/>"), styles["BodyText2"]))
            story.append(Spacer(1, 10))

    story.append(Spacer(1, 10))
    story.append(Paragraph(
        "Draft generated by the PEAS Funder Fit Assessment prototype — review and personalise "
        "before sending.",
        styles["SourceTag"]
    ))

    doc.build(story)
    buf.seek(0)
    return buf.read()
