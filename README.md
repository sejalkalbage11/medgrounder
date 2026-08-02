# 🩺 MedGrounder

**Detecting hallucinations in AI-generated clinical summaries — sentence by sentence, with evidence.**

## The Problem

AI medical scribes are being adopted rapidly — the generative AI clinical documentation market is projected to grow from ~$0.8B in 2025 to over $10B by 2034. But research has shown AI-generated clinical notes are actually *more* prone to hallucination than physician-written ones. A single fabricated detail can enter a patient's permanent medical record and be treated as fact from then on.

MedGrounder is a lightweight, from-scratch system that catches these hallucinations automatically — verifying every sentence of an AI-generated summary against the original source conversation before a human ever has to eyeball it.

## How It Works
Each sentence in the AI-generated summary is independently checked against the source conversation using a natural language inference (NLI) model, which scores how well the original text supports that specific claim. Sentences below a 0.5 confidence threshold are flagged as potential hallucinations.

## Evaluation Results

Built and tested against a hand-labeled evaluation set of **40 sentences** (20 true, 20 fabricated) drawn from **10 real, de-identified clinical conversations** (via the public [AGBonnet/augmented-clinical-notes](https://huggingface.co/datasets/AGBonnet/augmented-clinical-notes) dataset).

| Metric | Score |
|---|---|
| Accuracy | 85.0% |
| Precision | 79.2% |
| Recall | 95.0% |
| F1 Score | 86.4% |

**Key finding:** Analysis of the 6 misclassified sentences revealed a systematic weakness — **67% of false positives occurred when the source conversation used negated phrasing** (e.g., "no family history," "without evidence of avascular necrosis," "within normal limits") that a fabricated sentence contradicted. The entailment model appears to weight keyword/topic overlap more heavily than correctly parsing negation — a known limitation category in NLI research, and a concrete direction for future improvement (e.g., negation-aware preprocessing or a fine-tuned clinical NLI model).

## Features

- **Automated pipeline**: summary generation → sentence splitting → grounding check, fully scriptable
- **Hand-labeled eval harness**: reproducible accuracy/precision/recall/F1 scoring against known ground truth
- **Persistent result tracking**: every eval run is logged to CSV for tracking improvements over time
- **Interactive dashboard**: live metrics, full sentence-level transparency, and a "try it yourself" mode to test any conversation in real time

## Tech Stack

- **LLM**: DeepSeek-V3 (via Hugging Face Inference Providers) for summary generation
- **NLI/Entailment**: `facebook/bart-large-mnli` for grounding verification
- **Data**: Hugging Face `datasets` library, AGBonnet/augmented-clinical-notes
- **Dashboard**: Streamlit
- **Language**: Python

## Running It Locally

```bash
# Clone the repo
git clone https://github.com/sejalkalbage11/medgrounder.git
cd medgrounder

# Set up environment
python -m venv venv
venv\Scripts\activate        # Windows
# source venv/bin/activate   # Mac/Linux

pip install -r requirements.txt

# Add your Hugging Face token to a .env file
echo HF_TOKEN=your_token_here > .env

# Run the dashboard
streamlit run dashboard.py
```

## Limitations & Future Work

- Evaluation set (40 sentences) is a proof of concept; a larger labeled set would strengthen statistical confidence in the metrics
- The negation-handling weakness suggests a fine-tuned clinical NLI model could meaningfully improve precision
- Currently uses general-purpose models; a domain-specific medical entailment model is a natural next step