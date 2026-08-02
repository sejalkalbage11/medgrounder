from datasets import load_dataset

# Load just a small streaming sample, not the whole 167K dataset
dataset = load_dataset("AGBonnet/augmented-clinical-notes", split="train", streaming=True)

# Grab the first 3 examples to inspect
for i, example in enumerate(dataset.take(3)):
    print(f"--- Example {i+1} ---")
    print("Keys available:", example.keys())
    print(example)
    print("\n")