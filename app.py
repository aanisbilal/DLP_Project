"""
Streamlit app (Task 5): predicts the emotion of every clip of a transcribed Urdu podcast episode.

Run locally:   streamlit run app.py
"""
import os
import time

import altair as alt
import pandas as pd
import streamlit as st

from emotion_core import BIN_MINUTES, EmotionPredictor, clip_texts, emotion_shares, validate

HERE = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(HERE, "best_emotion_model.pt")
# Only for automated testing: read this CSV instead of waiting for an upload.
TEST_CSV = os.environ.get("EMOTION_APP_TEST_CSV")

st.set_page_config(page_title="Urdu Podcast Emotion Analyzer", layout="wide")


@st.cache_resource(show_spinner="Loading the model (only the first time)...")
def load_predictor():
    return EmotionPredictor(MODEL_PATH)   # cached: loaded once per server, not on every upload


st.title("Urdu Podcast Emotion Analyzer")
st.write("Upload a CSV of a transcribed podcast episode with at least the columns "
         "**start_s** (seconds from the start) and **human_transcript** or **transcript** (Urdu text of the clip). "
         "The app predicts one emotion per clip and shows how emotions change over the episode.")

uploaded = TEST_CSV or st.file_uploader("Episode CSV", type=["csv"])
if not uploaded:
    st.stop()

try:
    df = pd.read_csv(uploaded, encoding="utf-8-sig")
except Exception as e:
    st.error(f"The file could not be read as a CSV: {e}")
    st.stop()
df.columns = [str(c).strip().lower() for c in df.columns]

errors = validate(df)
if errors:
    for msg in errors:
        st.error(msg)
    st.stop()

if not os.path.exists(MODEL_PATH):
    st.error("Model file best_emotion_model.pt is missing next to app.py.")
    st.stop()

predictor = load_predictor()
df["start_s"] = pd.to_numeric(df["start_s"])
df["transcript"] = clip_texts(df)          # the text that is classified
df = df.sort_values("start_s").reset_index(drop=True)

bar = st.progress(0.0, text=f"Predicting emotions for {len(df)} clips...")
t0 = time.time()
labels, confidence = predictor.predict(
    df["transcript"].tolist(),
    progress=lambda f: bar.progress(f, text=f"Predicting emotions... {int(f * 100)}%"))
bar.empty()

result = df.copy()
result["minute"] = (result["start_s"] / 60).round(2)
result["predicted_emotion"] = labels
result["confidence"] = confidence.round(3)
st.success(f"Predicted {len(result)} clips in {time.time() - t0:.1f} s "
           f"(encoder: {predictor.encoder_name}, classifier: {predictor.kind}).")

tab_table, tab_trend, tab_timeline = st.tabs(["Predictions", "Emotion trends", "Clip timeline"])

with tab_table:
    show_cols = [c for c in ["segment_id", "start_s", "minute", "predicted_emotion", "confidence", "transcript"]
                 if c in result.columns]
    st.dataframe(result[show_cols], width="stretch", height=450)
    st.download_button("Download predictions as CSV", result.to_csv(index=False).encode("utf-8-sig"),
                       file_name="emotion_predictions.csv", mime="text/csv")

with tab_trend:
    shares = emotion_shares(result, predictor.classes)
    shares = shares[shares.groupby("emotion")["share"].transform("sum") > 0]   # hide emotions never predicted
    st.write(f"Share of each predicted emotion in each {BIN_MINUTES}-minute part of the episode.")
    chart = (alt.Chart(shares)
             .mark_line(point=True)
             .encode(x=alt.X("bin_start_min:Q", title=f"minutes from start ({BIN_MINUTES}-min bins)"),
                     y=alt.Y("share:Q", title="share of clips", axis=alt.Axis(format="%")),
                     color=alt.Color("emotion:N"),
                     tooltip=["bin_start_min", "emotion", alt.Tooltip("share:Q", format=".0%")])
             .properties(height=420))
    st.altair_chart(chart, width="stretch")

with tab_timeline:
    st.write("Each point is one clip, placed at its start time.")
    timeline = result.assign(text_start=result["transcript"].str.slice(0, 80))
    chart = (alt.Chart(timeline)
             .mark_circle(size=70)
             .encode(x=alt.X("minute:Q", title="minutes from start"),
                     y=alt.Y("predicted_emotion:N", title="predicted emotion"),
                     color=alt.Color("predicted_emotion:N", legend=None),
                     tooltip=["minute", "predicted_emotion", "confidence", "text_start"])
             .properties(height=420))
    st.altair_chart(chart, width="stretch")
