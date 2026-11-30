import docx
from docx.shared import Inches, Pt, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH
import os

doc = docx.Document()

# Page Margins (1 inch)
for section in doc.sections:
    section.top_margin = Inches(1.0)
    section.bottom_margin = Inches(1.0)
    section.left_margin = Inches(1.0)
    section.right_margin = Inches(1.0)

# Set base styles
normal_style = doc.styles['Normal']
normal_style.font.name = 'Times New Roman'
normal_style.font.size = Pt(11)
normal_style.font.color.rgb = RGBColor(0x22, 0x22, 0x22)
normal_style.paragraph_format.line_spacing = 1.15
normal_style.paragraph_format.space_after = Pt(6)

# 1. Header Line
p_head = doc.add_paragraph()
r_head = p_head.add_run("CS-344 Artificial Intelligence Registration IDs: [Insert Registration IDs]")
r_head.font.bold = True
r_head.font.size = Pt(11)
p_head.paragraph_format.space_after = Pt(12)

# 2. Project Title
p_title = doc.add_paragraph()
r_title = p_title.add_run("ScholarLens AI")
r_title.font.bold = True
r_title.font.size = Pt(16)
p_title.paragraph_format.space_after = Pt(2)

# 3. Subtitle
p_sub = doc.add_paragraph()
r_sub = p_sub.add_run("Self-reflective hybrid retrieval and provenance tracking for academic literature")
r_sub.font.italic = True
r_sub.font.size = Pt(12)
p_sub.paragraph_format.space_after = Pt(12)

# 4. Commercial software
p_comm = doc.add_paragraph()
r_comm_lbl = p_comm.add_run("Commercial software ")
r_comm_lbl.font.bold = True
r_comm_val = p_comm.add_run("Elicit Pro\n")
r_comm_val.font.bold = True
r_comm_desc = p_comm.add_run(
    "Research teams pay for automated literature synthesis and paper cross-referencing. "
    "Elicit charges from USD 12 per month to extract experimental claims, find methodology details "
    "and trace citations across papers. ScholarLens AI brings this workflow to a local offline research environment."
)
p_comm.paragraph_format.space_after = Pt(10)

# 5. Problem and objective
p_prob = doc.add_paragraph()
r_prob_h = p_prob.add_run("Problem and objective\n")
r_prob_h.font.bold = True
r_prob_desc = p_prob.add_run(
    "A researcher reviewing several papers wants to compare methodology details, verify mathematical formulas "
    "and locate specific source passages without manual page scanning. Standard language models hallucinate missing facts, "
    "struggle with technical acronyms and fail to provide exact page-level provenance across multiple documents. "
    "We propose a local assistant that indexes academic literature, unifies semantic vector search with exact keyword retrieval, "
    "and enforces a deterministic guardrail against ungrounded answers."
)
p_prob.paragraph_format.space_after = Pt(10)

# 6. Prototype
p_proto = doc.add_paragraph()
r_proto_h = p_proto.add_run("Prototype\n")
r_proto_h.font.bold = True
r_proto_desc = p_proto.add_run(
    "We will ingest multi-format technical papers (PDF, DOCX, TXT) into page-indexed passage chunks. "
    "A dual-retriever pipeline will merge dense vector embeddings with a content-filtered BM25 index using Reciprocal Rank Fusion. "
    "A contrastive training script will fine-tune the dense embedding projection on academic passage pairs using AdamW. "
    "A self-reflective gatekeeper will evaluate semantic cosine similarity and lexical overlap before synthesizing an answer with document and page citations."
)
p_proto.paragraph_format.space_after = Pt(10)

# 7. Week 17 deliverable
p_w17 = doc.add_paragraph()
r_w17_h = p_w17.add_run("Week 17 deliverable\n")
r_w17_h.font.bold = True
r_w17_desc = p_w17.add_run(
    "We will release the Streamlit application, contrastive training pipeline, automated benchmark suite and test dataset "
    "under the MIT license, with a local setup guide. We will hold out technical evaluation queries and compare Hybrid RRF Precision@1 "
    "and Context Recall against pure dense and pure sparse baselines, reporting measured latency and faithfulness metrics."
)
p_w17.paragraph_format.space_after = Pt(10)

# 8. Presentation demonstration
p_demo = doc.add_paragraph()
r_demo_h = p_demo.add_run("Presentation demonstration\n")
r_demo_h.font.bold = True
r_demo_desc = p_demo.add_run(
    "Ingest an academic paper and submit an exact formulaic query to show the hybrid pipeline retrieving the correct passage "
    "and citing its exact page number. Submit an out-of-domain question to demonstrate the guardrail intercepting the query and preventing hallucination. "
    "Display the ablation chart comparing dense, sparse and hybrid precision, and show the measured training loss convergence curve."
)
p_demo.paragraph_format.space_after = Pt(12)

# 9. Product reference
p_ref = doc.add_paragraph()
r_ref_lbl = p_ref.add_run("Product reference ")
r_ref_lbl.font.bold = True
r_ref_val = p_ref.add_run("Elicit, Research Assistant plans and pricing.")
r_ref_val.font.italic = True
p_ref.paragraph_format.space_after = Pt(6)

out_paths = [
    "/home/user/Downloads/CS344_AI_Project_Proposal_ScholarLens.docx",
    "/home/user/.gemini/antigravity/scratch/scholarlens-ai/CS344_AI_Project_Proposal_ScholarLens.docx"
]

for op in out_paths:
    os.makedirs(os.path.dirname(op), exist_ok=True)
    doc.save(op)
    print(f"[+] Saved document to: {op}")

