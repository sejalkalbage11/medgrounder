import os
import re
from dotenv import load_dotenv
from huggingface_hub import InferenceClient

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