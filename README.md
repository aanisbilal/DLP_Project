# Urdu Podcast Emotion Analyzer (Task 5)

Upload a CSV of a transcribed podcast episode (columns `start_s` and `human_transcript` or `transcript` at least; the dataset's own CSV format works as it is).
The app predicts one emotion per clip, shows the share of each emotion in every 5-minute part of
the episode and a per-clip timeline, and lets you download the predictions as CSV.

This repository contains **only code and trained model weights**. It contains no project data,
audio or labels; `.gitignore` blocks CSV and audio files.

| File | Purpose |
|---|---|
| `app.py` | Streamlit user interface |
| `emotion_core.py` | Text encoder + classifier, CSV checks, 5-minute shares |
| `best_emotion_model.pt` | Trained classifier, exported by Section 6.3 of the notebook |
| `requirements.txt` | CPU-only PyTorch, transformers, streamlit |

The text encoder (`xlm-roberta-base` or `intfloat/multilingual-e5-base`, whichever the notebook chose)
is downloaded from Hugging Face the first time the app starts; after that it is cached
(`st.cache_resource`), so it is loaded only once.
