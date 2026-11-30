from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer
from reportlab.lib.units import inch
from reportlab.pdfgen import canvas
import os

pdf_path = "/home/user/Downloads/CS344_AI_Project_Proposal_OnePage.pdf"
doc = SimpleDocTemplate(
    pdf_path,
    pagesize=letter,
    leftMargin=1.0*inch,
    rightMargin=1.0*inch,
    topMargin=1.0*inch,
    bottomMargin=1.0*inch
)

styles = getSampleStyleSheet()

style_header = ParagraphStyle(
    'CourseHeader',
    parent=styles['Normal'],
    fontName='Times-Bold',
    fontSize=11,
    leading=14,
    spaceAfter=8
)

style_title = ParagraphStyle(
    'ProjectTitle',
    parent=styles['Normal'],
    fontName='Times-Bold',
    fontSize=14,
    leading=17,
    spaceAfter=2
)

style_subtitle = ParagraphStyle(
    'ProjectSubtitle',
    parent=styles['Normal'],
    fontName='Times-Italic',
    fontSize=11,
    leading=14,
    spaceAfter=8
)

style_section = ParagraphStyle(
    'SectionContent',
    parent=styles['Normal'],
    fontName='Times-Roman',
    fontSize=10.5,
    leading=13.5,
    spaceAfter=7
)

story = []

# Header
story.append(Paragraph("<b>CS-344 Artificial Intelligence Registration IDs: 222888, 222889, 222890</b>", style_header))

# Title & Subtitle
story.append(Paragraph("ScholarLens AI", style_title))
story.append(Paragraph("Self-reflective hybrid retrieval and provenance tracking for academic literature", style_subtitle))

# Commercial software
story.append(Paragraph(
    "<b>Commercial software Elicit Pro</b><br/>"
    "Research teams pay for automated literature synthesis and paper cross-referencing. Elicit charges from USD 12 per month to extract experimental claims, find methodology details and trace citations across papers. ScholarLens AI brings this workflow to a local offline research environment.",
    style_section
))

# Problem and objective
story.append(Paragraph(
    "<b>Problem and objective</b><br/>"
    "A researcher reviewing several papers wants to compare methodology details, verify mathematical formulas and locate specific source passages without manual page scanning. Standard language models hallucinate missing facts, struggle with technical acronyms and fail to provide exact page-level provenance across multiple documents. We propose a local assistant that indexes academic literature, unifies semantic vector search with exact keyword retrieval, and enforces a deterministic guardrail against ungrounded answers.",
    style_section
))

# Prototype
story.append(Paragraph(
    "<b>Prototype</b><br/>"
    "We will ingest multi-format technical papers (PDF, DOCX, TXT) into page-indexed passage chunks. A dual-retriever pipeline will merge dense vector embeddings with a content-filtered BM25 index using Reciprocal Rank Fusion. A contrastive training script will fine-tune the dense embedding projection on academic passage pairs using AdamW. A self-reflective gatekeeper will evaluate semantic cosine similarity and lexical overlap before synthesizing an answer with document and page citations.",
    style_section
))

# Week 17 deliverable
story.append(Paragraph(
    "<b>Week 17 deliverable</b><br/>"
    "We will release the Streamlit application, contrastive training pipeline, automated benchmark suite and test dataset under the MIT license, with a local setup guide. We will hold out technical evaluation queries and compare Hybrid RRF Precision@1 and Context Recall against pure dense and pure sparse baselines, reporting measured latency and faithfulness metrics.",
    style_section
))

# Presentation demonstration
story.append(Paragraph(
    "<b>Presentation demonstration</b><br/>"
    "Ingest an academic paper and submit an exact formulaic query to show the hybrid pipeline retrieving the correct passage and citing its exact page number. Submit an out-of-domain question to demonstrate the guardrail intercepting the query and preventing hallucination. Display the ablation chart comparing dense, sparse and hybrid precision, and show the measured training loss convergence curve.",
    style_section
))

# Product reference
story.append(Paragraph("<b>Product reference</b> <i>Elicit, Research Assistant plans and pricing.</i>", style_section))

doc.build(story)
print(f"✅ Generated single-page PDF at: {pdf_path}")
