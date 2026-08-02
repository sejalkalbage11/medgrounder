import streamlit as st
import pandas as pd
from medgrounder_core import generate_summary, split_sentences, check_grounding

st.set_page_config(page_title="MedGrounder", page_icon="🩺", layout="wide")

# --- Custom styling ---
st.markdown("""
<style>
    .stApp {
        background-color: #0e1117;
    }
    div[data-testid="stMetric"] {
        background-color: #1a1d29;
        border: 1px solid #2d3142;
        border-radius: 12px;
        padding: 20px 15px;
    }
    div[data-testid="stMetricLabel"] {
        color: #8b93a7;
    }
    div[data-testid="stMetricValue"] {
        color: #ffffff;
        font-size: 28px;
    }
    .header-banner {
        background: linear-gradient(135deg, #1e3a5f 0%, #2d1b4e 100%);
        padding: 30px;
        border-radius: 16px;
        margin-bottom: 25px;
    }
    .header-banner h1 {
        color: white;
        margin: 0;
        font-size: 36px;
    }
    .header-banner p {
        color: #c3c9d9;
        margin-top: 5px;
        font-size: 16px;
    }
    div[data-testid="stDataFrame"] {
        border-radius: 12px;
        overflow: hidden;
    }
</style>
""", unsafe_allow_html=True)

# --- Header banner ---
st.markdown("""
<div class="header-banner">
    <h1>🩺 MedGrounder</h1>
    <p>Detecting hallucinations in AI-generated clinical summaries — sentence by sentence, with evidence.</p>
</div>
""", unsafe_allow_html=True)

# --- Load our summary log ---
summary_df = pd.read_csv("eval_summary_log.csv")
latest = summary_df.iloc[-1]  # most recent run

# --- Top metric cards ---
col1, col2, col3, col4 = st.columns(4)
col1.metric("Accuracy", f"{float(latest['accuracy'])*100:.1f}%")
col2.metric("Precision", f"{float(latest['precision'])*100:.1f}%")
col3.metric("Recall", f"{float(latest['recall'])*100:.1f}%")
col4.metric("F1 Score", f"{float(latest['f1'])*100:.1f}%")

st.divider()

# --- Trend chart, if we have multiple runs ---
st.subheader("Accuracy Over Time")
chart_data = summary_df.set_index("timestamp")[["accuracy", "precision", "recall", "f1"]]
st.line_chart(chart_data, color=["#4a9eff", "#ff6b9d", "#ffa94d", "#69db7c"])
st.subheader("Sentence-Level Results")

details_df = pd.read_csv("eval_results_2026-08-01_18-00-16.csv")

details_df["status"] = details_df["correct"].apply(lambda x: "✅ Correct" if x else "❌ Wrong")
details_df["expected_label"] = details_df["expected"].apply(lambda x: "TRUE" if x else "FALSE")
details_df["predicted_label"] = details_df["predicted"].apply(lambda x: "GROUNDED" if x else "FLAGGED")

show_only_errors = st.checkbox("Show only mistakes (false positives/negatives)")
display_df = details_df[details_df["correct"] == False] if show_only_errors else details_df

st.dataframe(
    display_df[["sentence", "expected_label", "predicted_label", "score", "status"]],
    use_container_width=True,
    hide_index=True
)
st.divider()
st.subheader("🧪 Try It Yourself")
st.caption("Paste any doctor-patient conversation and see MedGrounder check it live")

sample_conversation = """Doctor: What brings you in today?
Patient: I've had a sore throat and mild fever for the past two days.
Doctor: Any cough or trouble breathing?
Patient: A little dry cough, no trouble breathing.
Doctor: Any known allergies or medications you're currently taking?
Patient: No allergies. I take a daily multivitamin, that's it.
Doctor: Okay, this sounds like a common viral throat infection. I recommend rest, fluids, and over-the-counter pain relief. Come back if fever goes above 102°F or lasts more than 5 days."""

user_conversation = st.text_area(
    "Doctor-patient conversation",
    value=sample_conversation,
    height=200
)

if st.button("Run MedGrounder Check", type="primary"):
    with st.spinner("Generating summary..."):
        summary = generate_summary(user_conversation)

    st.markdown("**Generated Summary:**")
    st.info(summary)

    with st.spinner("Checking grounding..."):
        sentences = split_sentences(summary)
        results = check_grounding(user_conversation, sentences)

    st.markdown("**Grounding Check:**")
    for r in results:
        if r["grounded"]:
            st.success(f"✅ [{r['score']:.2f}] {r['sentence']}")
        else:
            st.error(f"🚩 [{r['score']:.2f}] {r['sentence']}")

    avg_score = sum(r["score"] for r in results) / len(results)
    flagged_count = sum(1 for r in results if not r["grounded"])
    st.metric("Overall Grounding Score", f"{avg_score:.1%}", delta=f"{flagged_count} flagged")