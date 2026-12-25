
from reportlab.lib.pagesizes import A4
from reportlab.platypus import (
    SimpleDocTemplate,
    Paragraph,
    Spacer,
    Image as PDFImage
)
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib import colors
from reportlab.lib.units import inch
from io import BytesIO
from datetime import datetime


def create_prediction_pdf(disease, confidence, image_name, info):
    buffer = BytesIO()

    document = SimpleDocTemplate(
        buffer,
        pagesize=A4,
        rightMargin=50,
        leftMargin=50,
        topMargin=50,
        bottomMargin=50
    )

    styles = getSampleStyleSheet()

    title_style = ParagraphStyle(
        "CustomTitle",
        parent=styles["Title"],
        textColor=colors.darkgreen,
        fontSize=22,
        spaceAfter=20
    )

    story = []

    story.append(
        Paragraph("Mango Disease Classification Report", title_style)
    )

    story.append(Spacer(1, 12))

    story.append(Paragraph(
        f"<b>Date:</b> {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
        styles["Normal"]
    ))

    story.append(Paragraph(
        f"<b>Image:</b> {image_name}",
        styles["Normal"]
    ))

    story.append(Spacer(1, 15))

    story.append(Paragraph(
        f"<b>Predicted Disease:</b> {disease}",
        styles["Heading2"]
    ))

    story.append(Paragraph(
        f"<b>Model Confidence:</b> {float(confidence):.2f}%",
        styles["Normal"]
    ))

    story.append(Spacer(1, 15))

    story.append(Paragraph("Disease Information", styles["Heading2"]))
    story.append(Paragraph(info["description"], styles["Normal"]))

    story.append(Spacer(1, 12))

    story.append(Paragraph("Symptoms", styles["Heading2"]))

    for symptom in info["symptoms"]:
        story.append(Paragraph(f"- {symptom}", styles["Normal"]))

    story.append(Spacer(1, 12))

    story.append(Paragraph("Prevention", styles["Heading2"]))

    for prevention in info["prevention"]:
        story.append(Paragraph(f"- {prevention}", styles["Normal"]))

    story.append(Spacer(1, 20))

    story.append(Paragraph(
        "Disclaimer: This is an AI-generated prediction, not a confirmed diagnosis. "
        "Consult an agricultural expert for verification.",
        styles["Italic"]
    ))

    document.build(story)

    buffer.seek(0)

    return buffer.getvalue()
