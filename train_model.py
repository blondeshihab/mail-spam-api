import joblib
import numpy as np
import pandas as pd
import sklearn
from pathlib import Path
from scipy.sparse import hstack, csr_matrix
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score

df = pd.read_csv(Path(__file__).parent / "mail_spam_v9.csv")
header_cols = ["spf_pass", "dkim_pass", "num_links", "has_suspicious_attachment"]

X_train_df, X_test_df, y_train, y_test = train_test_split(
    df[["text"] + header_cols],
    df["is_malicious"].to_numpy(dtype=int),
    test_size=0.20,
    stratify=df["is_malicious"],
    random_state=42,
)

vectorizer = TfidfVectorizer(max_features=5000, ngram_range=(1, 2), lowercase=True)
X_tr_txt = vectorizer.fit_transform(X_train_df["text"])
X_te_txt = vectorizer.transform(X_test_df["text"])

scaler = StandardScaler()
X_tr_hdr = csr_matrix(scaler.fit_transform(X_train_df[header_cols].to_numpy(dtype=float)))
X_te_hdr = csr_matrix(scaler.transform(X_test_df[header_cols].to_numpy(dtype=float)))

X_tr = hstack([X_tr_txt, X_tr_hdr]).tocsr()
X_te = hstack([X_te_txt, X_te_hdr]).tocsr()

model = LogisticRegression(max_iter=1000, class_weight="balanced", C=2.0, random_state=42)
model.fit(X_tr, y_train)

y_prob = model.predict_proba(X_te)[:, 1]
y_pred = (y_prob >= 0.5).astype(int)

metrics = {
    "test_accuracy": round(float(accuracy_score(y_test, y_pred)), 4),
    "precision": round(float(precision_score(y_test, y_pred)), 4),
    "recall": round(float(recall_score(y_test, y_pred)), 4),
    "f1_score": round(float(f1_score(y_test, y_pred)), 4),
    "roc_auc": round(float(roc_auc_score(y_test, y_prob)), 4),
    "vocab_size": int(len(vectorizer.vocabulary_)),
    "train_samples": int(len(y_train)),
    "test_samples": int(len(y_test)),
}

app_dir = Path(__file__).parent / "app"
app_dir.mkdir(parents=True, exist_ok=True)
art_path = app_dir / "model_artifacts.joblib"

artifacts = {
    "model": model,
    "vectorizer": vectorizer,
    "scaler": scaler,
    "header_features": header_cols,
    "metrics": metrics,
    "sklearn_version": sklearn.__version__,
}
joblib.dump(artifacts, art_path, compress=3)

print("Saved artifacts:", art_path, f"({art_path.stat().st_size:,} bytes)")
print("Metrics:", metrics)
print("sklearn:", sklearn.__version__)
