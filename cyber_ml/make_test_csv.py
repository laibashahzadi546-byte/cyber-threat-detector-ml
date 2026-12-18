"""Creates test_intrusion.csv for the dashboard and evaluates the model on unseen KDDTest+.
Run:  python make_test_csv.py
"""
import joblib, pandas as pd
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix

NSL = ("duration,protocol_type,service,flag,src_bytes,dst_bytes,land,wrong_fragment,urgent,hot,num_failed_logins,"
       "logged_in,num_compromised,root_shell,su_attempted,num_root,num_file_creations,num_shells,num_access_files,"
       "num_outbound_cmds,is_host_login,is_guest_login,count,srv_count,serror_rate,srv_serror_rate,rerror_rate,"
       "srv_rerror_rate,same_srv_rate,diff_srv_rate,srv_diff_host_rate,dst_host_count,dst_host_srv_count,"
       "dst_host_same_srv_rate,dst_host_diff_srv_rate,dst_host_same_src_port_rate,dst_host_srv_diff_host_rate,"
       "dst_host_serror_rate,dst_host_srv_serror_rate,dst_host_rerror_rate,dst_host_srv_rerror_rate,label,difficulty").split(",")

df = pd.read_csv(r"data\KDDTest+.txt", header=None, names=NSL).drop(columns=["difficulty"])
bundle = joblib.load(r"models\intrusion_model.joblib")
y = (df["label"].str.strip().str.lower() != "normal").astype(int)
p = bundle["model"].predict(df[bundle["columns"]])

print(f"Model: {bundle['name']} | rows: {len(df)} (unseen KDDTest+)")
print(f"Accuracy {accuracy_score(y, p)*100:.2f} | Precision {precision_score(y, p)*100:.2f} | "
      f"Recall {recall_score(y, p)*100:.2f} | F1 {f1_score(y, p)*100:.2f}")
print("Confusion matrix [[TN FP],[FN TP]]:\n", confusion_matrix(y, p))

# 100 normal + 100 attack rows, shuffled; 'label' column kept so you can compare with the prediction
sample = pd.concat([df[y == 0].sample(100, random_state=1), df[y == 1].sample(100, random_state=1)]).sample(frac=1, random_state=1)
sample.to_csv("test_intrusion.csv", index=False)
print("Saved test_intrusion.csv (200 rows)")
