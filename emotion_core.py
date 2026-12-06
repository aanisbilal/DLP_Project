"""
Prediction logic for the Streamlit app (no Streamlit code here, so it can be tested on its own).

The model file `best_emotion_model.pt` is written by Section 6.3 of DLP_Phase2.ipynb. It contains
the classifier weights, the standardisation statistics (mu, sd) and the name of the text encoder.
Prediction repeats exactly what the notebook did:
    text -> encoder (mean or CLS pooling) -> (x - mu) / sd -> classifier -> softmax
"""
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from transformers import AutoModel, AutoTokenizer

REQUIRED_COLUMNS = ["start_s"]
# The clip text may be in either column; the dataset's files have only human_transcript (the model was
# trained on it), so it is preferred, and transcript fills rows where it is empty.
TEXT_COLUMNS = ["human_transcript", "transcript"]
BIN_MINUTES = 5


class MLP(nn.Module):
    # Must match the MLP class in the notebook (Section 6).
    def __init__(self, d_in, n_classes, hidden=256, dropout=0.3):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(d_in, hidden), nn.ReLU(), nn.Dropout(dropout),
                                 nn.Linear(hidden, n_classes))

    def forward(self, x):
        return self.net(x)


class EmotionPredictor:
    def __init__(self, model_path):
        ck = torch.load(model_path, map_location="cpu", weights_only=True)
        self.kind = ck["kind"]
        self.classes = list(ck["classes"])
        self.mu, self.sd = ck["mu"], ck["sd"]
        self.prefix, self.pooling, self.max_tokens = ck["prefix"], ck["pooling"], ck["max_tokens"]
        self.encoder_name = ck["encoder_hf_id"]
        self.tokenizer = AutoTokenizer.from_pretrained(self.encoder_name)
        self.encoder = AutoModel.from_pretrained(self.encoder_name).eval()
        if self.kind == "lr":
            self.coef, self.intercept = ck["coef"], ck["intercept"]
        else:
            self.mlp = MLP(len(self.mu), len(self.classes), ck["hidden"])
            self.mlp.load_state_dict(ck["state_dict"])
            self.mlp.eval()

    @torch.no_grad()
    def embed(self, texts, batch_size=16, progress=None):
        # Sorted by length so each batch needs little padding; results are put back in the original order.
        order = np.argsort([len(t) for t in texts])
        out = torch.zeros(len(texts), self.encoder.config.hidden_size)
        for start in range(0, len(texts), batch_size):
            idx = order[start:start + batch_size]
            enc = self.tokenizer([self.prefix + texts[i] for i in idx], padding=True, truncation=True,
                                 max_length=self.max_tokens, return_tensors="pt")
            hidden = self.encoder(**enc).last_hidden_state
            if self.pooling == "mean":
                mask = enc["attention_mask"].unsqueeze(-1).float()
                vec = (hidden * mask).sum(1) / mask.sum(1).clamp(min=1)
            else:
                vec = hidden[:, 0]
            out[torch.as_tensor(idx)] = vec
            if progress is not None:
                progress(min(1.0, (start + len(idx)) / len(texts)))
        return out

    @torch.no_grad()
    def classify(self, X):
        Z = (X - self.mu) / self.sd
        logits = Z @ self.coef.T + self.intercept if self.kind == "lr" else self.mlp(Z)
        return torch.softmax(logits, dim=1).numpy()

    def predict(self, texts, progress=None):
        proba = self.classify(self.embed(texts, progress=progress))
        return np.array(self.classes)[proba.argmax(1)], proba.max(1)


def validate(df):
    """Returns a list of error messages (empty list = the CSV is usable)."""
    if len(df) == 0:
        return ["The CSV file has no rows."]
    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if not any(c in df.columns for c in TEXT_COLUMNS):
        missing.append(" or ".join(TEXT_COLUMNS))
    if missing:
        return [f"Missing required column(s): {', '.join(missing)}. "
                f"The CSV must contain start_s and a text column ({' or '.join(TEXT_COLUMNS)}). "
                f"Columns found: {', '.join(map(str, df.columns))}."]
    bad = pd.to_numeric(df["start_s"], errors="coerce").isna()
    if bad.any():
        return [f"Column start_s must contain numbers (seconds from the start of the episode); "
                f"{int(bad.sum())} row(s) are empty or not numbers, e.g. row {int(bad.idxmax()) + 2} of the file."]
    return []


def clip_texts(df):
    """The text of every clip: human_transcript where present, otherwise transcript, otherwise empty."""
    text = pd.Series(pd.NA, index=df.index, dtype="object")
    for c in TEXT_COLUMNS:
        if c in df.columns:
            col = df[c].where(df[c].astype(str).str.strip() != "")
            text = text.fillna(col)
    return text.fillna("").astype(str)


def emotion_shares(pred_df, classes):
    """Share of each predicted emotion in each BIN_MINUTES-minute bin (long format for plotting)."""
    d = pred_df.assign(bin_start_min=(pred_df["start_s"] // (BIN_MINUTES * 60)).astype(int) * BIN_MINUTES)
    counts = pd.crosstab(d["bin_start_min"], d["predicted_emotion"]).reindex(columns=classes, fill_value=0)
    shares = counts.div(counts.sum(1), axis=0)
    return shares.reset_index().melt(id_vars="bin_start_min", var_name="emotion", value_name="share")
