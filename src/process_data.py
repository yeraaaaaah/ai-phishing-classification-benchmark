import os
import re
import json
import time
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix

SEED = 42
np.random.seed(SEED)

os.makedirs("data/processed", exist_ok=True)
os.makedirs("data/raw", exist_ok=True)

# 1. Загрузка 4 файлов корпуса Greco et al. (2024) из data/raw/
df_h_legit = pd.read_csv("data/raw/human-generated/legit.csv")
df_h_legit["text"] = (df_h_legit["subject"].fillna("") + " " + df_h_legit["body"].fillna("")).str.strip()
df_h_legit["is_phishing"] = 0
df_h_legit["source_type"] = "Human-Legit"

df_h_phish = pd.read_csv("data/raw/human-generated/phishing.csv")
df_h_phish["text"] = (df_h_phish["subject"].fillna("") + " " + df_h_phish["body"].fillna("")).str.strip()
df_h_phish["is_phishing"] = 1
df_h_phish["source_type"] = "Human-Phishing"

df_l_legit = pd.read_csv("data/raw/llm-generated/legit.csv")
df_l_legit["text"] = df_l_legit["text"].fillna("").str.strip()
df_l_legit["is_phishing"] = 0
df_l_legit["source_type"] = "LLM-Legit"

rows_lp = []
with open("data/raw/llm-generated/phishing.csv", "r", encoding="utf-8", errors="replace") as f:
    for i, line in enumerate(f):
        if i == 0 and line.lower().startswith("text"):
            continue
        line = line.strip()
        if not line:
            continue
        m = re.match(r"^(.*),\s*(1(?:\.0)?)\s*$", line)
        txt = m.group(1).strip().strip('"') if m else line.strip('"')
        if len(txt) > 10:
            rows_lp.append(txt)
df_l_phish = pd.DataFrame({"text": rows_lp, "is_phishing": 1, "source_type": "LLM-Phishing"})

df = pd.concat([
    df_h_legit[["text", "is_phishing", "source_type"]],
    df_h_phish[["text", "is_phishing", "source_type"]],
    df_l_legit[["text", "is_phishing", "source_type"]],
    df_l_phish[["text", "is_phishing", "source_type"]],
], ignore_index=True)

df = df[df["text"].str.len() > 5].drop_duplicates(subset=["text"]).reset_index(drop=True)

X_train_txt, X_test_txt, y_train, y_test, src_train, src_test = train_test_split(
    df["text"].values,
    df["is_phishing"].astype(int).values,
    df["source_type"].values,
    test_size=0.20,
    stratify=df["source_type"].values,
    random_state=SEED,
)

# 2. Baseline (Rule-Based Lexical & Urgency Filter)
urgency_pattern = re.compile(
    r"\b(urgent|verify|account|suspended|click here|password|security alert|confirm|bank|login|immediate|unauthorized|wire|invoice|transfer|update your|limited|expire|compromised|dear user|dear customer)\b",
    re.IGNORECASE,
)
url_pattern = re.compile(r"https?://|www\.|\.com/|\.net/|\.org/", re.IGNORECASE)

def predict_baseline_single(text: str) -> int:
    hits = len(urgency_pattern.findall(text))
    return 1 if (hits >= 2 or (hits >= 1 and url_pattern.search(text))) else 0

for t in X_test_txt[:50]:
    _ = predict_baseline_single(t)

y_pred_base, base_lats = [], []
for t in X_test_txt:
    t0 = time.perf_counter()
    pred = predict_baseline_single(t)
    base_lats.append((time.perf_counter() - t0) * 1000.0)
    y_pred_base.append(pred)
y_pred_base = np.array(y_pred_base)
base_lats = np.array(base_lats)

# 3. Proposed Focal-Regularized Neural Classifier (alpha=0.75, gamma=2.0, lambda=1e-4)
vec = TfidfVectorizer(max_features=8000, ngram_range=(1, 2), sublinear_tf=True, min_df=2)
X_tr = vec.fit_transform(X_train_txt).toarray().astype(np.float32)
X_te = vec.transform(X_test_txt).toarray().astype(np.float32)

rng = np.random.default_rng(SEED)
D_in, D_h = X_tr.shape[1], 128
W1 = rng.normal(0, np.sqrt(2.0 / D_in), size=(D_in, D_h)).astype(np.float32)
b1 = np.zeros(D_h, dtype=np.float32)
W2 = rng.normal(0, np.sqrt(2.0 / D_h), size=(D_h, 1)).astype(np.float32)
b2 = np.zeros(1, dtype=np.float32)

alpha, gamma, lam = 0.75, 2.0, 1e-4
lr, batch_size, epochs = 0.002, 128, 18
params = [W1, b1, W2, b2]
m_adam = [np.zeros_like(p) for p in params]
v_adam = [np.zeros_like(p) for p in params]
beta1, beta2, eps, step = 0.9, 0.999, 1e-8, 0
y_tr_col = y_train.reshape(-1, 1).astype(np.float32)

for _ in range(epochs):
    perm = rng.permutation(len(X_tr))
    for i in range(0, len(X_tr), batch_size):
        idx = perm[i : i + batch_size]
        xb, yb = X_tr[idx], y_tr_col[idx]
        bs = len(xb)
        z1 = xb @ W1 + b1
        h1 = np.maximum(0, z1)
        z2 = h1 @ W2 + b2
        p = 1.0 / (1.0 + np.exp(-np.clip(z2, -20, 20)))

        p_c = np.clip(p, 1e-6, 1 - 1e-6)
        g1 = alpha * ((1 - p_c) ** gamma) * (gamma * p_c * np.log(p_c) - (1 - p_c))
        g0 = (1 - alpha) * (p_c ** gamma) * (p_c - gamma * (1 - p_c) * np.log(1 - p_c))
        dz2 = (yb * g1 + (1 - yb) * g0) / bs

        dW2 = h1.T @ dz2 + 2 * lam * W2
        db2 = np.sum(dz2, axis=0)
        dh1 = dz2 @ W2.T
        dz1 = dh1 * (z1 > 0)
        dW1 = xb.T @ dz1 + 2 * lam * W1
        db1 = np.sum(dz1, axis=0)

        grads = [dW1, db1, dW2, db2]
        step += 1
        for k in range(4):
            m_adam[k] = beta1 * m_adam[k] + (1 - beta1) * grads[k]
            v_adam[k] = beta2 * v_adam[k] + (1 - beta2) * (grads[k] ** 2)
            m_hat = m_adam[k] / (1 - beta1 ** step)
            v_hat = v_adam[k] / (1 - beta2 ** step)
            params[k] -= lr * m_hat / (np.sqrt(v_hat) + eps)

def predict_nn(X_mat: np.ndarray) -> np.ndarray:
    z1 = X_mat @ W1 + b1
    h1 = np.maximum(0, z1)
    z2 = h1 @ W2 + b2
    return 1.0 / (1.0 + np.exp(-np.clip(z2, -20, 20))).ravel()

_ = predict_nn(X_te[:50])

nn_lats = []
for i in range(len(X_test_txt)):
    t0 = time.perf_counter()
    xv = vec.transform([X_test_txt[i]]).toarray().astype(np.float32)
    _ = predict_nn(xv)
    nn_lats.append((time.perf_counter() - t0) * 1000.0)
nn_lats = np.array(nn_lats)

probs_nn = predict_nn(X_te)
y_pred_nn = (probs_nn >= 0.5).astype(int)

# 4. Non-parametric Bootstrap (B = 1,000)
def run_bootstrap(y_true, y_pred, B=1000):
    r = np.random.default_rng(SEED)
    n = len(y_true)
    accs, precs, recs, f1s, fprs = [], [], [], [], []
    for _ in range(B):
        idx = r.integers(0, n, size=n)
        yt, yp = y_true[idx], y_pred[idx]
        accs.append(accuracy_score(yt, yp) * 100.0)
        precs.append(precision_score(yt, yp, zero_division=0) * 100.0)
        recs.append(recall_score(yt, yp, zero_division=0) * 100.0)
        f1s.append(f1_score(yt, yp, zero_division=0) * 100.0)
        tn, fp, fn, tp = confusion_matrix(yt, yp, labels=[0, 1]).ravel()
        fprs.append((fp / (fp + tn)) * 100.0)
    return {
        "accs": np.array(accs),
        "precs": np.array(precs),
        "recs": np.array(recs),
        "f1s": np.array(f1s),
        "fprs": np.array(fprs),
    }

boot_base = run_bootstrap(y_test, y_pred_base, B=1000)
boot_nn = run_bootstrap(y_test, y_pred_nn, B=1000)

summary_rows = []
for name, b, lats in [("Baseline (Rule-Based)", boot_base, base_lats), ("Proposed Focal Classifier", boot_nn, nn_lats)]:
    summary_rows.append({
        "Method": name,
        "Mean_Accuracy_pct": round(np.mean(b["accs"]), 2),
        "SD_Accuracy_pct": round(np.std(b["accs"]), 2),
        "CI95_Low_pct": round(np.percentile(b["accs"], 2.5), 2),
        "CI95_High_pct": round(np.percentile(b["accs"], 97.5), 2),
        "Precision_pct": round(np.mean(b["precs"]), 2),
        "Recall_pct": round(np.mean(b["recs"]), 2),
        "F1_pct": round(np.mean(b["f1s"]), 2),
        "Guardrail_FPR_pct": round(np.mean(b["fprs"]), 2),
        "Mean_Latency_ms": round(np.mean(lats), 2),
        "p95_Latency_ms": round(np.percentile(lats, 95), 2),
    })

pd.DataFrame(summary_rows).to_csv("data/processed/metrics_summary.csv", index=False)
np.savez("data/processed/bootstrap_distributions.npz", base_acc=boot_base["accs"], nn_acc=boot_nn["accs"], base_lat=base_lats, nn_lat=nn_lats)

with open("data/raw/test_run.jsonl", "w", encoding="utf-8") as f:
    for i in range(len(X_test_txt)):
        rec = {
            "id": i,
            "source_type": str(src_test[i]),
            "y_true": int(y_test[i]),
            "baseline_pred": int(y_pred_base[i]),
            "baseline_latency_ms": round(float(base_lats[i]), 4),
            "proposed_pred": int(y_pred_nn[i]),
            "proposed_prob": round(float(probs_nn[i]), 4),
            "proposed_latency_ms": round(float(nn_lats[i]), 4),
        }
        f.write(json.dumps(rec) + "\n")

print("Done! Saved data/processed/metrics_summary.csv and data/raw/test_run.jsonl")
