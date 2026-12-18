"""Train URL detector.  python train_url.py --csv data/malicious_phish.csv"""
import argparse, time, joblib, pandas as pd
from sklearn.ensemble import RandomForestClassifier, VotingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
from features import url_features

ap = argparse.ArgumentParser()
ap.add_argument("--csv", required=True)
ap.add_argument("--max-rows", type=int, default=100000)
a = ap.parse_args()

df = pd.read_csv(a.csv)
ucol = next(c for c in df.columns if c.lower() in ("url", "urls"))
lcol = next(c for c in df.columns if c.lower() in ("label", "type", "result", "status", "class"))
BENIGN = {"benign", "good", "legitimate", "legit", "0", "safe"}
df["y"] = (~df[lcol].astype(str).str.lower().isin(BENIGN)).astype(int)   # 1 = malicious
df = df.dropna(subset=[ucol]).drop_duplicates(subset=[ucol])
if len(df) > a.max_rows:
    df = df.sample(a.max_rows, random_state=42)
print("Rows:", len(df), "| malicious ratio:", round(df.y.mean(), 3))

X = pd.DataFrame([url_features(u) for u in df[ucol]])
Xtr, Xte, ytr, yte = train_test_split(X, df.y, test_size=0.2, stratify=df.y, random_state=42)

rf = RandomForestClassifier(n_estimators=200, n_jobs=-1, random_state=42)
lr = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))
models = {
    "Random Forest": rf,
    "Logistic Regression": lr,
    "KNN": make_pipeline(StandardScaler(), KNeighborsClassifier(5)),
    "Naive Bayes": GaussianNB(),
    "Voting Classifier": VotingClassifier([("rf", rf), ("lr", lr), ("nb", GaussianNB())], voting="soft"),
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
joblib.dump({"model": models[best], "columns": list(X.columns), "name": best}, "models/url_model.joblib")
res.to_csv("models/metrics_url.csv", index=False)
