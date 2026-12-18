"""Train intrusion or malware detector (any tabular CSV with a label column).
NSL-KDD : python train_tabular.py --csv data/KDDTrain+.txt --nsl-kdd --name intrusion --pca
Others  : python train_tabular.py --csv data/x.csv --label Label --name malware --benign-values benign,0
"""
import argparse, time, joblib, pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import PCA
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.svm import LinearSVC
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

NSL = ("duration,protocol_type,service,flag,src_bytes,dst_bytes,land,wrong_fragment,urgent,hot,num_failed_logins,"
       "logged_in,num_compromised,root_shell,su_attempted,num_root,num_file_creations,num_shells,num_access_files,"
       "num_outbound_cmds,is_host_login,is_guest_login,count,srv_count,serror_rate,srv_serror_rate,rerror_rate,"
       "srv_rerror_rate,same_srv_rate,diff_srv_rate,srv_diff_host_rate,dst_host_count,dst_host_srv_count,"
       "dst_host_same_srv_rate,dst_host_diff_srv_rate,dst_host_same_src_port_rate,dst_host_srv_diff_host_rate,"
       "dst_host_serror_rate,dst_host_srv_serror_rate,dst_host_rerror_rate,dst_host_srv_rerror_rate,label,difficulty").split(",")

ap = argparse.ArgumentParser()
ap.add_argument("--csv", required=True)
ap.add_argument("--name", required=True, help="intrusion or malware")
ap.add_argument("--label", default="label")
ap.add_argument("--benign-values", default="normal,benign,legitimate,goodware,clean,0")
ap.add_argument("--nsl-kdd", action="store_true", help="file has no header (KDDTrain+.txt)")
ap.add_argument("--pca", action="store_true", help="apply PCA (95%% variance)")
ap.add_argument("--max-rows", type=int, default=100000)
a = ap.parse_args()

df = pd.read_csv(a.csv, header=None, names=NSL) if a.nsl_kdd else pd.read_csv(a.csv)
if a.nsl_kdd:
    df = df.drop(columns=["difficulty"])
df.columns = [str(c).strip() for c in df.columns]
benign = {b.strip().lower() for b in a.benign_values.split(",")}
df = df.dropna(subset=[a.label])
df["y"] = (~df[a.label].astype(str).str.strip().str.lower().isin(benign)).astype(int)   # 1 = attack/malware
df = df.drop(columns=[a.label])
if len(df) > a.max_rows:
    df = df.sample(a.max_rows, random_state=42)
X = df.drop(columns=["y"])
X = X.drop(columns=[c for c in X.columns if X[c].dtype == object and X[c].nunique() > 50])  # ids/hashes/names
num = X.select_dtypes("number").columns.tolist()
cat = [c for c in X.columns if c not in num]
print("Rows:", len(X), "| features:", X.shape[1], "| positive ratio:", round(df.y.mean(), 3))

def pre():
    steps = [("ct", ColumnTransformer([
        ("n", Pipeline([("i", SimpleImputer(strategy="median")), ("s", StandardScaler())]), num),
        ("c", Pipeline([("i", SimpleImputer(strategy="most_frequent")),
                        ("o", OneHotEncoder(handle_unknown="ignore", sparse_output=False))]), cat)]))]
    return steps + ([("pca", PCA(0.95, random_state=42))] if a.pca else [])

Xtr, Xte, ytr, yte = train_test_split(X, df.y, test_size=0.2, stratify=df.y, random_state=42)
clfs = {
    "Random Forest": RandomForestClassifier(n_estimators=200, n_jobs=-1, random_state=42),
    "Gradient Boosting": GradientBoostingClassifier(random_state=42),
    "SVM (Linear)": LinearSVC(max_iter=5000),
    "Logistic Regression": LogisticRegression(max_iter=1000),
}
pipes, rows = {}, []
for n, c in clfs.items():
    pipe = Pipeline(pre() + [("clf", c)])
    t = time.time(); pipe.fit(Xtr, ytr); p = pipe.predict(Xte); pipes[n] = pipe
    rows.append({"Model": n, "Accuracy": accuracy_score(yte, p) * 100, "Precision": precision_score(yte, p) * 100,
                 "Recall": recall_score(yte, p) * 100, "F1": f1_score(yte, p) * 100, "Seconds": time.time() - t})
res = pd.DataFrame(rows).round(2).sort_values("F1", ascending=False)
print(res.to_string(index=False))
best = res.iloc[0]["Model"]
print("Best:", best)
joblib.dump({"model": pipes[best], "columns": list(X.columns), "name": best}, f"models/{a.name}_model.joblib")
res.to_csv(f"models/metrics_{a.name}.csv", index=False)
