from datasets import load_dataset

dataset = load_dataset("AGBonnet/augmented-clinical-notes", split="train", streaming=True)

with open("sample_conversations.txt", "w", encoding="utf-8") as f:
    for i, example in enumerate(dataset.take(3)):
        f.write(f"===== CONVERSATION ID: {example['idx']} =====\n\n")
        f.write(example["conversation"])
        f.write("\n\n\n")

print("Saved to sample_conversations.txt")