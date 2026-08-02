import os
from dotenv import load_dotenv
from huggingface_hub import InferenceClient
import re

load_dotenv()
HF_TOKEN = os.getenv("HF_TOKEN")
client = InferenceClient(token=HF_TOKEN)

conversation = """
Doctor: What brings you in today?
Patient: I've had a sore throat and mild fever for the past two days.
Doctor: Any cough or trouble breathing?
Patient: A little dry cough, no trouble breathing.
Doctor: Any known allergies or medications you're currently taking?
Patient: No allergies. I take a daily multivitamin, that's it.
Doctor: Okay, this sounds like a common viral throat infection. I recommend rest, fluids, and over-the-counter pain relief. Come back if fever goes above 102°F or lasts more than 5 days.
"""

# Paste the summary you got earlier (we'll automate this connection later)
summary = "The patient presented with a sore throat, mild fever, and a dry cough over the past two days, with no breathing difficulties or allergies. The doctor diagnosed it as a common viral throat infection, advising rest, fluids, and over-the-counter pain relief, and instructed the patient to return if symptoms worsen or persist."
# Split summary into individual sentences (simple approach: split on ". ")
sentences = re.split(r'(?<=[.!?]) +', summary.strip())

print(f"Found {len(sentences)} sentences:\n")
for i, s in enumerate(sentences, 1):
    print(f"{i}. {s}")
    # --- Fact-checking each sentence against the source conversation ---

print("\n--- Checking grounding ---\n")

THRESHOLD = 0.5

flagged_count = 0
total_score = 0

for i, sentence in enumerate(sentences, 1):
    result = client.zero_shot_classification(
        text=conversation,
        candidate_labels=[sentence],
        model="facebook/bart-large-mnli"
    )

    score = result[0]["score"]
    total_score += score

    is_grounded = score >= THRESHOLD
    status = "✅ GROUNDED" if is_grounded else "🚩 FLAGGED (possible hallucination)"

    if not is_grounded:
        flagged_count += 1

    print(f"Sentence {i}: {sentence}")
    print(f"  Score: {score:.2f} → {status}\n")

# Overall summary-level score
average_score = total_score / len(sentences)
print("--- Overall Summary Report ---")
print(f"Total sentences: {len(sentences)}")
print(f"Flagged as unsupported: {flagged_count}")
print(f"Average grounding score: {average_score:.2f}")