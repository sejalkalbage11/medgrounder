import os
from dotenv import load_dotenv
from huggingface_hub import InferenceClient
from datasets import load_dataset

load_dotenv()
HF_TOKEN = os.getenv("HF_TOKEN")
client = InferenceClient(token=HF_TOKEN)

THRESHOLD = 0.5

# --- Our hand-labeled answer key ---
# expected: True means "this SHOULD be marked grounded/true"
#           False means "this SHOULD be marked NOT grounded/false"

labeled_data = [
    {"conv_id": "155216", "sentence": "The patient reported discomfort in the neck and lower back and difficulty maintaining an erect posture.", "expected": True},
    {"conv_id": "155216", "sentence": "The sustained contraction of the patient's neck muscles pulls their head toward the right and upward.", "expected": True},
    {"conv_id": "155216", "sentence": "The patient reported chest pain and shortness of breath.", "expected": False},
    {"conv_id": "155216", "sentence": "The patient's neck muscle damage was confirmed by an MRI scan.", "expected": False},

    {"conv_id": "77465", "sentence": "The CT scan revealed a tumor of the thoracic wall that had involved and destroyed the 9th rib.", "expected": True},
    {"conv_id": "77465", "sentence": "The patient had a thoracic trauma at work one year prior, resulting in a fracture of the 9th rib.", "expected": True},
    {"conv_id": "77465", "sentence": "The patient was diagnosed with a malignant tumor requiring chemotherapy.", "expected": False},
    {"conv_id": "77465", "sentence": "The patient experienced a severe panic attack during the hospital visit.", "expected": False},

    {"conv_id": "133948", "sentence": "The patient experienced left hip joint pain for two months, leading to gait disturbance.", "expected": True},
    {"conv_id": "133948", "sentence": "The patient was diagnosed with idiopathic osteonecrosis of the femoral head.", "expected": True},
    {"conv_id": "133948", "sentence": "The doctor recommended physiotherapy to manage the patient's hip pain.", "expected": False},
    {"conv_id": "133948", "sentence": "The patient had a history of a neurological disorder diagnosed four years earlier.", "expected": False},
]

# --- Load the actual conversations so we can check against them ---
dataset = load_dataset("AGBonnet/augmented-clinical-notes", split="train", streaming=True)
conversations = {}
for example in dataset.take(3):
    conversations[example["idx"]] = example["conversation"]

# --- Run each labeled sentence through our checker ---
correct = 0
results_log = []

for item in labeled_data:
    conversation = conversations[item["conv_id"]]
    result = client.zero_shot_classification(
        text=conversation,
        candidate_labels=[item["sentence"]],
        model="facebook/bart-large-mnli"
    )
    score = result[0]["score"]
    predicted = score >= THRESHOLD  # True = model thinks it's grounded

    is_correct = predicted == item["expected"]
    if is_correct:
        correct += 1

    results_log.append({
        "conv_id": item["conv_id"],
        "sentence": item["sentence"],
        "expected": item["expected"],
        "predicted": predicted,
        "score": score,
        "correct": is_correct
    })

    match = "✅" if is_correct else "❌"
    print(f"{match} [{score:.2f}] expected={item['expected']} predicted={predicted} — {item['sentence'][:70]}...")

accuracy = correct / len(labeled_data)
print(f"\n=== FINAL ACCURACY: {correct}/{len(labeled_data)} = {accuracy:.1%} ===")