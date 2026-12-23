# vlm-hallucination-guardrail
Automated evaluation and guardrail pipeline for detecting object hallucinations in Vision-Language Models (VLMs) using visual grounding and FAISS error analysis.

### Design Decision: PMI-Based Adversarial Question Generation
To evaluate object hallucination without relying on fragile external benchmark links, we dynamically generate POPE-style adversarial questions directly from the **MS COCO (`val2017`)** ground-truth annotations.

* **The Problem with Raw Co-occurrence:** Naive co-occurrence counting suffers from severe **frequency bias**—ubiquitous classes like `person` and `chair` dominate almost every adversarial query regardless of the scene context (e.g., asking *"Is there a chair?"* in a beach kite-flying image).
* **Our Solution (PPMI + Top-K Sampling):** We compute **Positive Pointwise Mutual Information (PPMI)** across all 5,000 validation images with a minimum co-occurrence filter ($c \ge 5$) to suppress rare-pair noise:
  $$\text{PMI}(x, y) = \log_2 \frac{P(x, y)}{P(x) \cdot P(y)}$$
  By normalizing against marginal class frequencies, PPMI surfaces genuinely **context-specific distractors** (e.g., `fork` for a dining scene or `stop sign` for a street scene). We then apply deterministic **Top-3 sampling** (`seed=42`) to maximize object diversity across the evaluation set.
