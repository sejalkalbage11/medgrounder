from datasets import load_dataset

dataset = load_dataset("AGBonnet/augmented-clinical-notes", split="train", streaming=True)

with open("more_conversations.txt", "w", encoding="utf-8") as f:
    for i, example in enumerate(dataset.skip(3).take(7)):  # skip the first 3 we already used
        f.write(f"===== CONVERSATION ID: {example['idx']} =====\n\n")
        f.write(example["conversation"])
        f.write("\n\n\n")

print("Saved 7 more conversations to more_conversations.txt")
