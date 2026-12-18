"""Train phishing-email detector.  python train_email.py --csv data/Phishing_Email.csv"""
import argparse, time, joblib, pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import make_pipeline
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

ap = argparse.ArgumentParser()
ap.add_argument("--csv", required=True)
ap.add_argument("--max-rows", type=int, default=60000)
a = ap.parse_args()

df = pd.read_csv(a.csv, encoding="latin-1")
tcol = next(c for c in df.columns if c.lower() in ("email text", "text", "body", "email_text", "text_combined", "message", "v2"))
lcol = next(c for c in df.columns if c.lower() in ("email type", "label", "class", "v1", "type"))
BAD = {"1", "phishing email", "phishing", "spam", "malicious", "phish"}
df = df.dropna(subset=[tcol, lcol]).drop_duplicates(subset=[tcol])
df["y"] = df[lcol].astype(str).str.lower().isin(BAD).astype(int)   # 1 = phishing
if len(df) > a.max_rows:
    df = df.sample(a.max_rows, random_state=42)
print("Rows:", len(df), "| phishing ratio:", round(df.y.mean(), 3))

Xtr, Xte, ytr, yte = train_test_split(df[tcol].astype(str), df.y, test_size=0.2, stratify=df.y, random_state=42)
tf = lambda: TfidfVectorizer(max_features=30000, ngram_range=(1, 2), stop_words="english", sublinear_tf=True)
models = {
    "Random Forest": make_pipeline(tf(), RandomForestClassifier(n_estimators=200, n_jobs=-1, random_state=42)),
    "Logistic Regression": make_pipeline(tf(), LogisticRegression(max_iter=1000)),
    "Naive Bayes": make_pipeline(tf(), MultinomialNB()),
}
rows = []
for n, m in models.items():
    t = time.time(); m.fit(Xtr, ytr); p = m.predict(Xte)
    rows.append({"Model": n, "Accuracy": accuracy_score(yte, p) * 100, "Precision": precision_score(yte, p) * 100,
                 "Recall": recall_score(yte, p) * 100, "F1": f1_score(yte, p) * 100, "Seconds": time.time() - t})
res = pd.DataFrame(rows).round(2).sort_values("F1", ascending=False)
print(res.to_string(index=False))
best = res.iloc[0]["Model"]
print("Best:", best)
joblib.dump({"model": models[best], "name": best}, "models/email_model.joblib")
res.to_csv("models/metrics_email.csv", index=False)
