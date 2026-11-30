import docx
from docx.shared import Inches, Pt, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH
import os

doc = docx.Document()

# 1. Page Margins - strictly 1 inch to ensure 1-page fit
for section in doc.sections:
    section.top_margin = Inches(1.0)
    section.bottom_margin = Inches(1.0)
    section.left_margin = Inches(1.0)
    section.right_margin = Inches(1.0)
    section.page_width = Inches(8.5)
    section.page_height = Inches(11.0)

# Base Normal Style
style = doc.styles['Normal']
font = style.font
font.name = 'Times New Roman'
font.size = Pt(11)
font.color.rgb = RGBColor(0x11, 0x18, 0x27)
style.paragraph_format.line_spacing = 1.15
style.paragraph_format.space_after = Pt(4)
style.paragraph_format.space_before = Pt(0)

def add_entry(doc, header, text, header_bold=True, is_title=False, is_sub=False):
    p = doc.add_paragraph()
    p.paragraph_format.line_spacing = 1.15
    p.paragraph_format.space_before = Pt(4) if not is_title else Pt(0)
    p.paragraph_format.space_after = Pt(4)
    
    if header:
        run_h = p.add_run(header)
        run_h.font.name = 'Times New Roman'
        run_h.font.bold = header_bold
        if is_title:
            run_h.font.size = Pt(14)
            p.paragraph_format.space_after = Pt(1)
        elif is_sub:
            run_h.font.size = Pt(11)
            run_h.font.italic = True
            p.paragraph_format.space_after = Pt(6)
        else:
            run_h.font.size = Pt(11)
            
    if text:
        if header and not (is_title or is_sub):
            run_h.text += "\n" if "\n" not in header else ""
        run_t = p.add_run(text)
        run_t.font.name = 'Times New Roman'
        run_t.font.size = Pt(11)

# Header (Registration IDs)
p_head = doc.add_paragraph()
p_head.paragraph_format.space_after = Pt(8)
r_h = p_head.add_run("CS-344 Artificial Intelligence Registration IDs: 222888, 222889, 222890")
r_h.font.bold = True
r_h.font.size = Pt(11)

# Title & Subtitle
add_entry(doc, "ScholarLens AI", "", header_bold=True, is_title=True)
add_entry(doc, "Self-reflective hybrid retrieval and provenance tracking for academic literature", "", header_bold=False, is_sub=True)

# Commercial software
p_comm = doc.add_paragraph()
p_comm.paragraph_format.line_spacing = 1.15
p_comm.paragraph_format.space_after = Pt(5)
r1 = p_comm.add_run("Commercial software ")
r1.font.bold = True
r2 = p_comm.add_run("Elicit Pro\n")
r2.font.bold = True
r3 = p_comm.add_run(
    "Research teams pay for automated literature synthesis and paper cross-referencing. "
    "Elicit charges from USD 12 per month to extract experimental claims, find methodology details "
    "and trace citations across papers. ScholarLens AI brings this workflow to a local offline research environment."
)

# Problem and objective
add_entry(
    doc,
    "Problem and objective",
    "A researcher reviewing several papers wants to compare methodology details, verify mathematical formulas "
    "and locate specific source passages without manual page scanning. Standard language models hallucinate missing facts, "
    "struggle with technical acronyms and fail to provide exact page-level provenance across multiple documents. "
    "We propose a local assistant that indexes academic literature, unifies semantic vector search with exact keyword retrieval, "
    "and enforces a deterministic guardrail against ungrounded answers."
)

# Prototype
add_entry(
    doc,
    "Prototype",
    "We will ingest multi-format technical papers (PDF, DOCX, TXT) into page-indexed passage chunks. "
    "A dual-retriever pipeline will merge dense vector embeddings with a content-filtered BM25 index using Reciprocal Rank Fusion. "
    "A contrastive training script will fine-tune the dense embedding projection on academic passage pairs using AdamW. "
    "A self-reflective gatekeeper will evaluate semantic cosine similarity and lexical overlap before synthesizing an answer with document and page citations."
)

# Week 17 deliverable
add_entry(
    doc,
    "Week 17 deliverable",
    "We will release the Streamlit application, contrastive training pipeline, automated benchmark suite and test dataset "
    "under the MIT license, with a local setup guide. We will hold out technical evaluation queries and compare Hybrid RRF Precision@1 "
    "and Context Recall against pure dense and pure sparse baselines, reporting measured latency and faithfulness metrics."
)

# Presentation demonstration
add_entry(
    doc,
    "Presentation demonstration",
    "Ingest an academic paper and submit an exact formulaic query to show the hybrid pipeline retrieving the correct passage "
    "and citing its exact page number. Submit an out-of-domain question to demonstrate the guardrail intercepting the query and preventing hallucination. "
    "Display the ablation chart comparing dense, sparse and hybrid precision, and show the measured training loss convergence curve."
)

# Product reference
p_ref = doc.add_paragraph()
p_ref.paragraph_format.line_spacing = 1.15
p_ref.paragraph_format.space_before = Pt(4)
p_ref.paragraph_format.space_after = Pt(0)
r_ref1 = p_ref.add_run("Product reference ")
r_ref1.font.bold = True
r_ref2 = p_ref.add_run("Elicit, Research Assistant plans and pricing.")
r_ref2.font.italic = True

dest_paths = [
    "/home/user/Downloads/CS344_AI_Project_Proposal_OnePage.docx",
    "/home/user/.gemini/antigravity/scratch/scholarlens-ai/CS344_AI_Project_Proposal_OnePage.docx"
]

for p in dest_paths:
    os.makedirs(os.path.dirname(p), exist_ok=True)
    doc.save(p)
    print(f"✅ Generated single-page Word document at: {p}")
