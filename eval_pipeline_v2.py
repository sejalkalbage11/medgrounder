import os
from dotenv import load_dotenv
from huggingface_hub import InferenceClient
from datasets import load_dataset
import csv
from datetime import datetime

load_dotenv()
HF_TOKEN = os.getenv("HF_TOKEN")
client = InferenceClient(token=HF_TOKEN)

THRESHOLD = 0.5

# --- Our hand-labeled answer key ---
# conv_index refers to position in the dataset (0 = first conversation, 1 = second, etc.)

labeled_data = [
    # Conversation 0 (155216 - neck/back)
    {"conv_index": 0, "sentence": "The patient reported discomfort in the neck and lower back and difficulty maintaining an erect posture.", "expected": True},
    {"conv_index": 0, "sentence": "The sustained contraction of the patient's neck muscles pulls their head toward the right and upward.", "expected": True},
    {"conv_index": 0, "sentence": "The patient reported chest pain and shortness of breath.", "expected": False},
    {"conv_index": 0, "sentence": "The patient's neck muscle damage was confirmed by an MRI scan.", "expected": False},

    # Conversation 1 (77465 - thoracic tumor)
    {"conv_index": 1, "sentence": "The CT scan revealed a tumor of the thoracic wall that had involved and destroyed the 9th rib.", "expected": True},
    {"conv_index": 1, "sentence": "The patient had a thoracic trauma at work one year prior, resulting in a fracture of the 9th rib.", "expected": True},
    {"conv_index": 1, "sentence": "The patient was diagnosed with a malignant tumor requiring chemotherapy.", "expected": False},
    {"conv_index": 1, "sentence": "The patient experienced a severe panic attack during the hospital visit.", "expected": False},

    # Conversation 2 (133948 - hip)
    {"conv_index": 2, "sentence": "The patient experienced left hip joint pain for two months, leading to gait disturbance.", "expected": True},
    {"conv_index": 2, "sentence": "The patient was diagnosed with idiopathic osteonecrosis of the femoral head.", "expected": True},
    {"conv_index": 2, "sentence": "The doctor recommended physiotherapy to manage the patient's hip pain.", "expected": False},
    {"conv_index": 2, "sentence": "The patient had a history of a neurological disorder diagnosed four years earlier.", "expected": False},

    # Conversation 3 (elbow/ulna)
    {"conv_index": 3, "sentence": "The patient fell and injured his left arm three months prior, resulting in worsening pain and reduced range of motion.", "expected": True},
    {"conv_index": 3, "sentence": "Radiographs showed a minimally displaced proximal ulnar shaft fracture along with a previous elbow arthrodesis.", "expected": True},
    {"conv_index": 3, "sentence": "The patient underwent emergency surgery immediately after the fall.", "expected": False},
    {"conv_index": 3, "sentence": "The patient reported numbness and abnormal sensation in his hand during the exam.", "expected": False},

    # Conversation 4 (knee)
    {"conv_index": 4, "sentence": "The patient reported over a year of recurrent knee pain, starting with severe pain in the left knee that made walking difficult.", "expected": True},
    {"conv_index": 4, "sentence": "MRI findings showed bone marrow edema shifting between different locations in both knees over time, without any history of trauma.", "expected": True},
    {"conv_index": 4, "sentence": "The patient underwent knee surgery to address the bone marrow edema.", "expected": False},
    {"conv_index": 4, "sentence": "The doctor noted redness and warmth in the patient's knee during examination.", "expected": False},

    # Conversation 5 (osteomalacia)
    {"conv_index": 5, "sentence": "The patient has a long-standing history of osteomalacia and has been unable to walk for the past four years due to severe bone pain and weakness.", "expected": True},
    {"conv_index": 5, "sentence": "The patient developed a pubic rami fracture during vaginal delivery after being unable to have a planned cesarean section.", "expected": True},
    {"conv_index": 5, "sentence": "A nerve conduction study revealed significant neurological damage.", "expected": False},
    {"conv_index": 5, "sentence": "The patient has a strong family history of osteomalacia.", "expected": False},

    # Conversation 6 (infant diaphragmatic hernia)
    {"conv_index": 6, "sentence": "The 24-day-old infant presented with difficulty breathing and fever, with imaging revealing a left-sided diaphragmatic defect and an intrathoracic kidney.", "expected": True},
    {"conv_index": 6, "sentence": "The infant underwent surgical repair of the diaphragmatic defect, with the herniated bowel and kidney successfully reduced back into the abdominal cavity.", "expected": True},
    {"conv_index": 6, "sentence": "The infant required resuscitation immediately after birth due to breathing difficulties.", "expected": False},
    {"conv_index": 6, "sentence": "Follow-up imaging three years later showed signs of hydronephrosis and recurrence of the defect.", "expected": False},

    # Conversation 7 (fibrous dysplasia)
    {"conv_index": 7, "sentence": "The patient became unable to walk on both lower limbs over three months, starting with groin pain and progressing to bilateral inability to bear weight.", "expected": True},
    {"conv_index": 7, "sentence": "Imaging revealed bilateral polyostotic fibrous dysplasia with Shepherd's crook deformity and non-union fractures of the femur neck on both sides.", "expected": True},
    {"conv_index": 7, "sentence": "Blood tests revealed elevated calcium and abnormal hormonal levels.", "expected": False},
    {"conv_index": 7, "sentence": "MRI findings showed evidence of avascular necrosis of the femur head.", "expected": False},

    # Conversation 8 (illness anxiety disorder)
    {"conv_index": 8, "sentence": "The patient presented with persistent fear of having cancer, along with fatigue, weakness, and weight loss, despite negative test results.", "expected": True},
    {"conv_index": 8, "sentence": "The patient was referred to psychiatry and was evaluated to meet the criteria for illness anxiety disorder.", "expected": True},
    {"conv_index": 8, "sentence": "Imaging and lab tests confirmed a diagnosis of early-stage cancer.", "expected": False},
    {"conv_index": 8, "sentence": "The patient was prescribed chemotherapy following the diagnosis.", "expected": False},

    # Conversation 9 (scalp AVM)
    {"conv_index": 9, "sentence": "The patient had two prior surgeries to remove a scalp swelling, both complicated by severe bleeding, before being referred for further evaluation.", "expected": True},
    {"conv_index": 9, "sentence": "Cerebral angiography revealed an arteriovenous malformation (AVM) in the left parietal region, which was later surgically removed.", "expected": True},
    {"conv_index": 9, "sentence": "The neurological examination revealed significant abnormalities.", "expected": False},
    {"conv_index": 9, "sentence": "The AVM had direct drainage into the dural sinuses, requiring a more complex surgical approach.", "expected": False},
]

# --- Load the actual conversations (first 10, matching our labeling order) ---
dataset = load_dataset("AGBonnet/augmented-clinical-notes", split="train", streaming=True)
conversations = []
for example in dataset.take(10):
    conversations.append(example["conversation"])

# --- Run each labeled sentence through our checker ---
correct = 0
true_positive = 0   # predicted True, expected True
false_positive = 0  # predicted True, expected False
true_negative = 0   # predicted False, expected False
false_negative = 0  # predicted False, expected True

for item in labeled_data:
    conversation = conversations[item["conv_index"]]
    result = client.zero_shot_classification(
        text=conversation,
        candidate_labels=[item["sentence"]],
        model="facebook/bart-large-mnli"
    )
    score = result[0]["score"]
    predicted = score >= THRESHOLD

    is_correct = predicted == item["expected"]
    if is_correct:
        correct += 1

    if predicted and item["expected"]:
        true_positive += 1
    elif predicted and not item["expected"]:
        false_positive += 1
    elif not predicted and not item["expected"]:
        true_negative += 1
    elif not predicted and item["expected"]:
        false_negative += 1

    match = "✅" if is_correct else "❌"
    print(f"{match} [{score:.2f}] expected={item['expected']} predicted={predicted} — {item['sentence'][:60]}...")

    item["predicted"] = predicted
    item["score"] = score
    item["correct"] = is_correct
accuracy = correct / len(labeled_data)

# Precision: of everything we said was TRUE, how much really was true?
precision = true_positive / (true_positive + false_positive) if (true_positive + false_positive) > 0 else 0

# Recall: of everything that really was TRUE, how much did we catch?
recall = true_positive / (true_positive + false_negative) if (true_positive + false_negative) > 0 else 0

f1 = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0

print(f"\n=== RESULTS ===")
print(f"Accuracy:  {accuracy:.1%} ({correct}/{len(labeled_data)})")
print(f"Precision: {precision:.1%}")
print(f"Recall:    {recall:.1%}")
print(f"F1 Score:  {f1:.1%}")
print(f"\nConfusion Matrix:")
print(f"  True Positives:  {true_positive}")
print(f"  False Positives: {false_positive}")
print(f"  True Negatives:  {true_negative}")
print(f"  False Negatives: {false_negative}")
# --- Save results to a CSV file, one row per run ---
timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
filename = f"eval_results_{timestamp}.csv"

with open(filename, "w", newline="", encoding="utf-8") as f:
    writer = csv.DictWriter(f, fieldnames=["conv_index", "sentence", "expected", "predicted", "score", "correct"])
    writer.writeheader()
    for item in labeled_data:
        writer.writerow(item)

print(f"\nSaved detailed results to {filename}")

# --- Also save a summary log (one line per run, so we can track progress over time) ---
summary_file = "eval_summary_log.csv"
file_exists = os.path.isfile(summary_file)

with open(summary_file, "a", newline="", encoding="utf-8") as f:
    writer = csv.writer(f)
    if not file_exists:
        writer.writerow(["timestamp", "accuracy", "precision", "recall", "f1", "true_positive", "false_positive", "true_negative", "false_negative"])
    writer.writerow([timestamp, f"{accuracy:.3f}", f"{precision:.3f}", f"{recall:.3f}", f"{f1:.3f}", true_positive, false_positive, true_negative, false_negative])

print(f"Appended run summary to {summary_file}")