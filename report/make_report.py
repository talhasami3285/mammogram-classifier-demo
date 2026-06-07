"""Build the technical PDF report (reportlab) from the real artifacts + figures.

Run:  py report/make_report.py   (after report/make_figures.py)
Output: report/technical_report.pdf
"""

import json
from pathlib import Path

from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_JUSTIFY
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import cm
from reportlab.platypus import (Image, PageBreak, Paragraph, SimpleDocTemplate,
                                Spacer, Table, TableStyle)

ROOT = Path(__file__).resolve().parent.parent
ART = ROOT / "artifacts"
FIG = Path(__file__).resolve().parent / "figures"
OUT = Path(__file__).resolve().parent / "technical_report.pdf"

AUTHOR = "Talha Sami — talhasami.3285@gmail.com"
DATE = "7 June 2026"

metrics = json.loads((ART / "metrics.json").read_text())
deploy = json.loads((ART / "deployment.json").read_text())
patch = metrics["cross_validation"]
wi = deploy["whole_image_metrics"]

# ---- styles ----
styles = getSampleStyleSheet()
styles.add(ParagraphStyle("Body2", parent=styles["BodyText"], alignment=TA_JUSTIFY,
                          spaceAfter=8, leading=14))
styles.add(ParagraphStyle("H1b", parent=styles["Heading1"], textColor=colors.HexColor("#1f3a52"),
                          spaceBefore=10))
styles.add(ParagraphStyle("H2b", parent=styles["Heading2"], textColor=colors.HexColor("#2c6e9b")))
styles.add(ParagraphStyle("TitleBig", parent=styles["Title"], fontSize=24, leading=28))
styles.add(ParagraphStyle("Caption", parent=styles["BodyText"], fontSize=8,
                          textColor=colors.HexColor("#555"), alignment=TA_CENTER, spaceAfter=12))
styles.add(ParagraphStyle("Center", parent=styles["BodyText"], alignment=TA_CENTER))

story = []


def P(text, style="Body2"):
    story.append(Paragraph(text, styles[style]))


def H(text, lvl=1):
    story.append(Paragraph(text, styles["H1b" if lvl == 1 else "H2b"]))


def fig(name, caption, width=15.5):
    p = FIG / name
    if not p.exists():
        return
    img = Image(str(p))
    ratio = img.imageHeight / img.imageWidth
    img.drawWidth = width * cm
    img.drawHeight = width * cm * ratio
    img.hAlign = "CENTER"
    story.append(img)
    story.append(Paragraph(caption, styles["Caption"]))


def table(data, col_widths=None):
    t = Table(data, colWidths=col_widths, hAlign="CENTER")
    t.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#2c6e9b")),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
        ("FONTSIZE", (0, 0), (-1, -1), 9),
        ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#cccccc")),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#f2f6f9")]),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("LEFTPADDING", (0, 0), (-1, -1), 6), ("RIGHTPADDING", (0, 0), (-1, -1), 6),
        ("TOPPADDING", (0, 0), (-1, -1), 4), ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
    ]))
    story.append(t)
    story.append(Spacer(1, 10))


def pct(x):
    return f"{x*100:.1f}%"


# ============================ TITLE PAGE ============================
story.append(Spacer(1, 4.5 * cm))
P("Mammogram Malignancy Classifier", "TitleBig")
story.append(Spacer(1, 0.3 * cm))
P("Technical Report", "Center")
story.append(Spacer(1, 0.2 * cm))
P("<b>Research &amp; screening-aid demonstration — not a medical device, "
  "not for clinical diagnosis.</b>", "Center")
story.append(Spacer(1, 1.2 * cm))
P(f"Author: {AUTHOR}", "Center")
P(f"Date: {DATE}", "Center")
P("Live demo: https://talhasa3285-mammogram-screening-aid.hf.space", "Center")
story.append(PageBreak())

# ============================ EXECUTIVE SUMMARY ============================
H("Executive Summary")
P("This report documents an end-to-end binary mammogram classifier (Malignant vs "
  "Benign/Normal) built under a one-night constraint: a fine-tuned ResNet18 model, a "
  "FastAPI backend, a React frontend, and a live containerised deployment on Hugging "
  "Face Spaces.")
P("<b>Honest headline:</b> the <b>deployed whole-image model is near-chance</b> "
  f"(ROC AUC &asymp; {wi['roc_auc_cv_mean']:.3f}) with <b>very low sensitivity "
  f"({wi['sensitivity_recall']:.3f})</b> — it catches only "
  f"{wi['confusion_matrix']['true_positive']} of "
  f"{wi['confusion_matrix']['true_positive'] + wi['confusion_matrix']['false_negative']} "
  "malignant cases and is therefore <b>not clinically usable as a screening tool</b>. "
  "A stronger signal exists at the component level: the patch-level classifier (on "
  f"lesion-centred crops) reaches CV ROC AUC <b>{patch['mean']['roc_auc']:.3f}</b>. "
  "That patch figure does <b>not</b> represent deployment performance.")
P("<b>Why the gap exists:</b> a malignant lesion is a small region inside a large "
  "1024&times;1024 image. Cropped to the lesion, ResNet18 features carry useful signal "
  "(AUC 0.68). But a clinician uploads a whole mammogram with no lesion location, so the "
  "backend must scan the whole breast. Aggregating many tile scores (max-pooling) "
  "saturates — almost every breast contains some suspicious-looking tile — collapsing "
  "discrimination to chance. A gated attention-MIL head (the deployed model) recovers "
  "the degenerate behaviour (varied, sometimes-correct outputs) but only lifts AUC to "
  f"{wi['roc_auc_cv_mean']:.3f}. The bottleneck is the tiny mini-MIAS dataset and frozen "
  "ImageNet features; the report's final section explains what would close the gap.")
story.append(PageBreak())

# ============================ 1. ARCHITECTURE ============================
H("1. Architecture Overview")
P("The system is a single deployable unit. A React (Vite, TypeScript) single-page app is "
  "built to static files and served by the FastAPI backend at the same origin (no CORS). "
  "The backend handles upload, preprocessing, inference and the JSON response. Everything "
  "is packaged in one multi-stage Docker image and deployed on Hugging Face Spaces (Docker "
  "SDK); the same image is portable to GCP Cloud Run via a <font face='Courier'>${PORT}</font> "
  "binding.")
fig("architecture.png", "Figure 1. End-to-end architecture (one container: frontend + API + model).")
H("Frontend", 2)
P("React + Vite + TypeScript. Drag-and-drop / file-picker upload (PNG, JPEG, DICOM), an "
  "image preview with the attention-derived most-suspicious-region overlay, a calm, "
  "non-alarmist confidence display, loading/error states, and a persistent "
  "research-only disclaimer. Permissive client validation (DICOM files often lack a "
  "reliable extension/MIME type) defers to backend validation.")
H("Backend", 2)
P("FastAPI + uvicorn. Endpoints: <font face='Courier'>/health</font>, "
  "<font face='Courier'>/predict</font> (multipart upload), and "
  "<font face='Courier'>/docs</font> (OpenAPI/Swagger). Uploads are decoded in memory, "
  "DICOM is de-identified, the breast region is tiled, and tiles are scored by the model. "
  "A 25&nbsp;MB upload limit protects the free-tier instance.")
H("Model", 2)
P("ResNet18 pretrained on ImageNet provides 512-d features per image tile; a gated "
  "attention-MIL head (Ilse et al., 2018) weighs all tiles of an image and produces a "
  "single whole-image malignancy probability. The most-attended tile is reported as the "
  "suspicious region. The model file is self-contained (weights baked in) so the runtime "
  "needs no network access.")
H("Cloud infrastructure", 2)
P("Hugging Face Spaces (Docker SDK) builds the image remotely and serves it over HTTPS. "
  "The multi-stage Dockerfile builds the frontend in a Node stage and runs a lean "
  "CPU-only PyTorch Python stage. The container listens on port 7860 (Spaces default) or "
  "<font face='Courier'>$PORT</font> when injected (Cloud Run).")
story.append(PageBreak())

# ============================ 2. ML METHODOLOGY ============================
H("2. ML Methodology and Honest Metrics")
H("2.1 Dataset choice and rationale", 2)
P("We use <b>mini-MIAS</b> (322 grayscale mammograms, 1024&times;1024). It was chosen "
  "deliberately for a one-night build: it is tiny and downloads/ trains in minutes, "
  "enabling rapid end-to-end iteration. The cost is statistical: with only "
  f"<b>{wi['n_malignant']} malignant</b> of {wi['n_images']} "
  "images (~16% positive), every metric is noisy and the ceiling is low. Labels come from "
  "the dataset's <font face='Courier'>Info.txt</font> severity field: malignant = "
  "positive; benign and normal = negative. Images with multiple abnormalities are "
  "de-duplicated and labelled malignant if any lesion is malignant.")
P("To avoid optimistic leakage, all splits are <b>patient-grouped</b> (mini-MIAS stores "
  "left/right images of one patient consecutively) and stratified, with a fixed seed, "
  "evaluated by 5-fold cross-validation.")

H("2.2 Modeling progression (the honest story)", 2)
P("We tried four families of approach; the AUC of each is shown in Figure 2.")
fig("auc_progression.png", "Figure 2. ROC AUC by approach. Blue = patch-level (component, "
    "not deployment). Orange = the deployed whole-image model. Dashed line = chance (0.50).")
P("<b>(1) Whole-image fine-tune</b> — full ResNet18 fine-tuning on whole images overfit "
  "badly (train AUC ~0.99, test AUC 0.55) and predicted everything negative: "
  "<b>sensitivity 0.0</b>. <b>(2) Whole-image frozen + CV</b> confirmed near-chance "
  "(AUC 0.46). <b>(3) ROI patches</b> — training on lesion-centred crops gave the only "
  f"real signal: CV AUC <b>{patch['mean']['roc_auc']:.3f} &plusmn; "
  f"{patch['std']['roc_auc']:.3f}</b>. <b>(4) Deployment aggregation</b> — applying the "
  "patch model to whole images by max-pooling tile scores collapsed to AUC 0.535 (every "
  "breast has a suspicious-looking tile); a sweep of mean / top-k / percentile poolings "
  "all gave 0.52–0.55. A gated <b>attention-MIL</b> head trained on image labels is the "
  f"deployed model: AUC <b>{wi['roc_auc_cv_mean']:.3f}</b> — better-behaved but still "
  "near-chance.")

H("2.3 Metrics", 2)
P("<b>Patch-level (5-fold CV)</b> — the component classifier on lesion crops. This is "
  "<b>not</b> deployment performance:")
table([
    ["Metric", "CV mean ± std", "Pooled out-of-fold"],
    ["ROC AUC", f"{patch['mean']['roc_auc']:.3f} ± {patch['std']['roc_auc']:.3f}",
     f"{patch['pooled_out_of_fold']['roc_auc']:.3f}"],
    ["Sensitivity (recall)", f"{patch['mean']['sensitivity_recall']:.3f} ± {patch['std']['sensitivity_recall']:.3f}",
     f"{patch['pooled_out_of_fold']['sensitivity_recall']:.3f}"],
    ["Specificity", f"{patch['mean']['specificity']:.3f} ± {patch['std']['specificity']:.3f}",
     f"{patch['pooled_out_of_fold']['specificity']:.3f}"],
    ["Accuracy", f"{patch['mean']['accuracy']:.3f} ± {patch['std']['accuracy']:.3f}",
     f"{patch['pooled_out_of_fold']['accuracy']:.3f}"],
], [6 * cm, 5 * cm, 4.5 * cm])
fig("patch_roc_curve.png", "Figure 3. <b>Patch-level</b> ROC curve (pooled out-of-fold). "
    "This is the component classifier on lesion crops, NOT the deployed whole-image performance.", 11)

P("<b>Whole-image (deployed attention-MIL, 5-fold CV)</b> — this <b>is</b> deployment "
  "performance:")
table([
    ["Metric", "Value"],
    ["ROC AUC (CV mean)", f"{wi['roc_auc_cv_mean']:.3f}"],
    ["ROC AUC (pooled OOF)", f"{wi['roc_auc_pooled_oof']:.3f}"],
    ["Sensitivity (recall)", f"{wi['sensitivity_recall']:.3f}"],
    ["Specificity", f"{wi['specificity']:.3f}"],
    ["Accuracy", f"{wi['accuracy']:.3f}"],
], [9 * cm, 4 * cm])
fig("whole_image_cm.png", "Figure 4. Whole-image (deployed) confusion matrix: "
    f"{wi['confusion_matrix']['true_positive']} true positives, "
    f"{wi['confusion_matrix']['false_negative']} false negatives (missed cancers).", 10)

H("2.4 Class imbalance and why accuracy is misleading", 2)
P("With ~80% of images negative, a model that simply predicts \"Benign/Normal\" for "
  "<i>everything</i> scores ~80% accuracy while being clinically worthless. We hit this "
  "exact <b>accuracy trap</b> on the very first model: whole-image fine-tuning produced "
  "<b>78.3% accuracy, 97.3% specificity, and 0.0% sensitivity</b> — it caught <b>0 of 9</b> "
  "malignant cases in the test set. High accuracy, zero cancers found.")
P("This is why accuracy alone must never be the headline for a screening task. The "
  "decision-relevant metrics are <b>sensitivity</b> (fraction of cancers caught) and "
  "<b>specificity</b>, summarised threshold-independently by <b>ROC AUC</b>. We address "
  "imbalance with class-weighted loss and report sensitivity/specificity at a threshold "
  "chosen on validation (Youden's J), not the arbitrary 0.5.")
P("<b>Stated plainly: the deployed model's sensitivity of "
  f"{wi['sensitivity_recall']:.3f} means it misses roughly 87% of cancers. It is not "
  "clinically usable as a screening tool.</b> A screening model must prioritise "
  "sensitivity above almost everything else: a false negative (a missed cancer) can be "
  "fatal, whereas a false positive leads to follow-up imaging. A usable screening tool "
  "would target sensitivity well above 0.9, accepting lower specificity; this model is "
  "nowhere near that and is presented strictly as an engineering demonstration.")
story.append(PageBreak())

# ============================ 3. PRIVACY ============================
H("3. Data Privacy and Security Framework")
P("The architecture is privacy-by-design and aligned with the Saudi Personal Data "
  "Protection Law (PDPL).")
H("3.1 Security in transit", 2)
P("All traffic is served over <b>HTTPS/TLS</b> (terminated by Hugging Face Spaces), so "
  "uploaded images and results are encrypted in transit.")
H("3.2 Security at rest", 2)
P("Uploads are read into an in-memory buffer (<font face='Courier'>BytesIO</font>) and "
  "processed in RAM. <b>Nothing is written to disk and nothing is persisted</b> — no "
  "database, no file storage, no caching of images. Image content and patient identifiers "
  "are never logged. Because no personal data is stored, the at-rest attack surface is "
  "effectively eliminated.")
H("3.3 De-identification", 2)
P("On ingest, DICOM patient-identifying tags are stripped before any processing: patient "
  "name, ID, birth date/time, sex, age, address, phone, other patient IDs, referring/"
  "performing physician names, institution name/address, station name, accession number, "
  "study ID and device serial number; all private tags are removed. Only pixel data is "
  "used for inference.")
H("3.4 Alignment with the Saudi PDPL", 2)
P("<b>Lawful basis &amp; purpose limitation:</b> data is used only to return a single "
  "classification for the uploaded image; no secondary use. <b>Data minimisation:</b> "
  "only pixels are processed; identifiers are discarded on ingest. <b>Storage "
  "limitation:</b> in-memory only, discarded immediately after the response. "
  "<b>Security safeguards:</b> encryption in transit, no persistence, de-identification, "
  "upload-size limits, a non-root container. <b>Accuracy &amp; transparency:</b> the UI "
  "and this report state plainly that the tool is not a medical device and may be wrong. "
  "<b>Cross-border transfer:</b> a production deployment for Saudi patient data would need "
  "to consider the hosting region (the current demo runs on Hugging Face infrastructure) "
  "and, where required, data-residency and explicit consent. <b>Data-subject rights:</b> "
  "because nothing is stored, there is no retained personal data to access, rectify or "
  "erase; a production system handling identifiable data would add consent capture and "
  "rights-handling workflows.")
story.append(PageBreak())

# ============================ 4. TRADE-OFFS ============================
H("4. Trade-offs and Future Work")
H("4.1 Deliberate trade-offs under the one-night constraint", 2)
P("Several choices were made consciously to ship a complete, honest system in the time "
  "available, accepting known costs:")
P("&bull; <b>mini-MIAS for speed</b> — chosen so the full pipeline (download, train, "
  "evaluate) runs in minutes; the cost is a tiny dataset, low ceiling and noisy metrics.<br/>"
  "&bull; <b>Single-container deployment</b> — frontend and backend served as one unit for "
  "simplicity and a guaranteed live URL; the cost is that the two cannot scale "
  "independently.<br/>"
  "&bull; <b>Removed the compressed-DICOM codec</b> — <font face='Courier'>pylibjpeg-libjpeg</font> "
  "pins numpy&lt;2, conflicting with the numpy 2.x that torch 2.6 needs; rather than risk a "
  "fragile build on the deadline we dropped it, so JPEG-compressed DICOM is unsupported "
  "(PNG, JPEG and uncompressed DICOM work).<br/>"
  "&bull; <b>Locking the model rather than tuning further</b> — having established that "
  "frozen-feature methods plateau near AUC 0.56, we stopped tuning and shipped the honest "
  "result instead of spending the remaining time chasing marginal gains.")
H("4.2 What we would do with more time", 2)
P("&bull; <b>A larger dataset (e.g. CBIS-DDSM)</b> with far more malignant cases for "
  "statistically robust metrics and a higher ceiling.<br/>"
  "&bull; <b>A trained image-level attention head on richer data</b>, with end-to-end "
  "GPU fine-tuning so the backbone learns mammography-specific features (the single "
  "biggest lever — frozen ImageNet features are the core bottleneck).<br/>"
  "&bull; <b>Compressed-DICOM support</b> via a numpy-2-compatible decoder or a pinned "
  "environment.<br/>"
  "&bull; <b>Separate, independently scalable frontend and backend services</b> (e.g. a "
  "CDN-served SPA and an autoscaling GPU inference service) for production load.<br/>"
  "&bull; Model monitoring, calibration, and a clinician-in-the-loop review workflow.")
story.append(PageBreak())

# ============================ 5. CONCLUSION + REFS ============================
H("5. Conclusion")
P("We delivered a complete, honestly-evaluated, live mammogram classification system: a "
  "reproducible training pipeline, a documented FastAPI backend, a clean React frontend, "
  "and a containerised public deployment, together with a privacy framework aligned to "
  "the Saudi PDPL. The engineering is sound and transparent; the deployed model is "
  "explicitly <b>not</b> clinically usable (near-chance whole-image AUC, low sensitivity). "
  "The methodology, metrics and trade-offs above show exactly why, and what a credible "
  "next iteration would require.")
H("References")
P("1. J. Suckling et al., <i>The Mammographic Image Analysis Society Digital Mammogram "
  "Database</i> (mini-MIAS), 1994.<br/>"
  "2. K. He et al., <i>Deep Residual Learning for Image Recognition</i> (ResNet), CVPR 2016.<br/>"
  "3. M. Ilse, J. Tomczak, M. Welling, <i>Attention-based Deep Multiple Instance "
  "Learning</i>, ICML 2018.<br/>"
  "4. Saudi Data &amp; AI Authority (SDAIA), <i>Personal Data Protection Law (PDPL)</i>.")


def _footer(canvas, doc):
    canvas.saveState()
    canvas.setFont("Helvetica", 7)
    canvas.setFillColor(colors.HexColor("#999"))
    canvas.drawString(2 * cm, 1.0 * cm,
                      "Mammogram Screening Aid — research demonstration, not a medical device.")
    canvas.drawRightString(A4[0] - 2 * cm, 1.0 * cm, f"Page {doc.page}")
    canvas.restoreState()


def build():
    doc = SimpleDocTemplate(str(OUT), pagesize=A4, title="Mammogram Classifier — Technical Report",
                            author=AUTHOR, leftMargin=2 * cm, rightMargin=2 * cm,
                            topMargin=2 * cm, bottomMargin=1.8 * cm)
    doc.build(story, onFirstPage=_footer, onLaterPages=_footer)
    print("Wrote", OUT)


if __name__ == "__main__":
    build()
