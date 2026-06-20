# streamlit/app.py
import sys
import os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import io
import json
import time
import pandas as pd
import streamlit as st
from llm.client import LLMClient
from pipeline.scam_detector.detector import ScamDetector

st.set_page_config(page_title="ScamGuard AI", page_icon="🛡️", layout="wide")
st.title("🛡️ ScamGuard AI")

tab1, tab2 = st.tabs(["🔍 Single Analysis", "📊 Batch Evaluation"])

# ─────────────────────────────────────────────
# TAB 1 — Single message analysis
# ─────────────────────────────────────────────
with tab1:
    st.subheader("Analyze a message")
    message = st.text_area("Paste suspicious message", height=120)

    if st.button("Analyze", type="primary"):
        if message.strip():
            with st.spinner("Checking..."):
                client = LLMClient()
                prompt = f"""
Analyze this message.

Return JSON:
label
reasoning
risk_factors

Message:
{message}
"""
                result = client.call(prompt)
                st.success("Done")
                st.code(result)
        else:
            st.warning("Please enter a message.")

# ─────────────────────────────────────────────
# TAB 2 — Batch dataset evaluation
# ─────────────────────────────────────────────
with tab2:
    st.subheader("Batch Dataset Evaluation")
    st.caption("Upload a CSV with columns: `message_text`, `label`, `intent_type`, `flag_reason`")

    uploaded = st.file_uploader("Upload CSV", type=["csv"])

    col1, col2 = st.columns(2)
    batch_size = col1.number_input("Batch size", min_value=1, max_value=20, value=5, step=1)
    delay = col2.number_input("Delay between batches (seconds)", min_value=0.0, max_value=10.0, value=1.0, step=0.5)

    if uploaded:
        df = pd.read_csv(uploaded)
        st.markdown(f"**{len(df)} rows loaded.** Preview:")
        st.dataframe(df.head(5), use_container_width=True)

        required_cols = {"message_text", "label"}
        if not required_cols.issubset(df.columns):
            st.error(f"CSV must have columns: {required_cols}")
        else:
            if st.button("▶️ Run Batch Evaluation", type="primary"):
                detector = ScamDetector()
                messages = df["message_text"].tolist()
                true_labels = df["label"].tolist()
                total = len(messages)

                results = []
                progress_bar = st.progress(0, text="Starting...")
                status = st.empty()

                # Process in batches
                for batch_start in range(0, total, int(batch_size)):
                    batch = messages[batch_start: batch_start + int(batch_size)]
                    batch_num = batch_start // int(batch_size) + 1
                    total_batches = (total + int(batch_size) - 1) // int(batch_size)
                    status.info(f"Processing batch {batch_num}/{total_batches} ({batch_start+1}–{min(batch_start+int(batch_size), total)} of {total})")

                    batch_results = detector.detect_batch(batch)
                    results.extend(batch_results)

                    progress_bar.progress(min(batch_start + int(batch_size), total) / total,
                                          text=f"{min(batch_start + int(batch_size), total)}/{total} messages done")

                    # Delay between batches to avoid rate limits
                    if batch_start + int(batch_size) < total and delay > 0:
                        time.sleep(delay)

                progress_bar.progress(1.0, text="Complete!")
                status.success(f"✅ Evaluated {total} messages.")

                # ── Build results dataframe ───────────────────
                pred_labels   = [r.get("label", "Uncertain") for r in results]
                pred_reasoning = [r.get("reasoning", "") for r in results]
                pred_risks    = [", ".join(r.get("risk_factors", [])) if isinstance(r.get("risk_factors"), list) else str(r.get("risk_factors", "")) for r in results]

                result_df = df.copy()
                result_df["predicted_label"]  = pred_labels
                result_df["reasoning"]        = pred_reasoning
                result_df["predicted_risks"]  = pred_risks
                result_df["correct"]          = result_df["label"].str.strip().str.lower() == result_df["predicted_label"].str.strip().str.lower()

                # ── Metrics ───────────────────────────────────
                st.markdown("---")
                st.subheader("📈 Evaluation Metrics")

                total_count   = len(result_df)
                correct_count = result_df["correct"].sum()
                accuracy      = correct_count / total_count * 100

                m1, m2, m3, m4 = st.columns(4)
                m1.metric("Total Messages", total_count)
                m2.metric("Correct", correct_count)
                m3.metric("Incorrect", total_count - correct_count)
                m4.metric("Accuracy", f"{accuracy:.1f}%")

                # Label breakdown
                st.markdown("**Predictions by label:**")
                label_counts = result_df["predicted_label"].value_counts().reset_index()
                label_counts.columns = ["Predicted Label", "Count"]
                st.dataframe(label_counts, use_container_width=True)

                # ── Per-message results ───────────────────────
                st.markdown("---")
                st.subheader("📋 Per-Message Results")

                def highlight_correct(row):
                    color = "#d4edda" if row["correct"] else "#f8d7da"
                    return [f"background-color: {color}"] * len(row)

                styled = result_df.style.apply(highlight_correct, axis=1)
                st.dataframe(styled, use_container_width=True)

                # ── Download ──────────────────────────────────
                st.markdown("---")
                csv_out = result_df.to_csv(index=False).encode("utf-8")
                st.download_button(
                    label="⬇️ Download Results CSV",
                    data=csv_out,
                    file_name="scamguard_evaluation_results.csv",
                    mime="text/csv",
                )
