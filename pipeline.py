import os
import re
from dotenv import load_dotenv
from huggingface_hub import InferenceClient
from datasets import load_dataset

load_dotenv()
HF_TOKEN = os.getenv("HF_TOKEN")
client = InferenceClient(token=HF_TOKEN)

THRESHOLD = 0.5


def generate_summary(conversation):
    prompt = f"Summarize this doctor-patient conversation in 2-3 sentences:\n\n{conversation}"
    response = client.chat.completions.create(
        model="deepseek-ai/DeepSeek-V3",
        messages=[{"role": "user", "content": prompt}],
    )
    return response.choices[0].message.content


def split_sentences(summary):
    return re.split(r'(?<=[.!?]) +', summary.strip())


def check_grounding(conversation, sentences):
    results = []
    for sentence in sentences:
        result = client.zero_shot_classification(
            text=conversation,
            candidate_labels=[sentence],
            model="facebook/bart-large-mnli"
        )
        score = result[0]["score"]
        is_grounded = score >= THRESHOLD
        results.append({"sentence": sentence, "score": score, "grounded": is_grounded})
    return results


def run_pipeline(conversation, conversation_id):
    print(f"\n========== Conversation {conversation_id} ==========")

    summary = generate_summary(conversation)
    print(f"\nSummary:\n{summary}\n")

    sentences = split_sentences(summary)
    results = check_grounding(conversation, sentences)

    flagged = 0
    total_score = 0
    for r in results:
        status = "✅ GROUNDED" if r["grounded"] else "🚩 FLAGGED"
        print(f"  [{r['score']:.2f}] {status} — {r['sentence']}")
        total_score += r["score"]
        if not r["grounded"]:
            flagged += 1

    avg_score = total_score / len(results)
    print(f"\n  → {flagged}/{len(results)} sentences flagged | Average grounding score: {avg_score:.2f}")

    return {"id": conversation_id, "avg_score": avg_score, "flagged": flagged, "total": len(results)}


# --- Main run ---
dataset = load_dataset("AGBonnet/augmented-clinical-notes", split="train", streaming=True)

all_results = []
for i, example in enumerate(dataset.take(3)):
    result = run_pipeline(example["conversation"], example["idx"])
    all_results.append(result)

print("\n\n========== FINAL REPORT ==========")
for r in all_results:
    print(f"Conversation {r['id']}: {r['flagged']}/{r['total']} flagged, avg score {r['avg_score']:.2f}")