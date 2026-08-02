import os
from dotenv import load_dotenv
from huggingface_hub import InferenceClient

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

prompt = f"Summarize this doctor-patient conversation in 2-3 sentences:\n\n{conversation}"

response = client.chat.completions.create(
    model="deepseek-ai/DeepSeek-V3",
    messages=[{"role": "user", "content": prompt}],
)

print(response.choices[0].message.content)