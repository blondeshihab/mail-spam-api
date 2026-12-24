import logging
import time
from pathlib import Path
import joblib
import numpy as np
from scipy.sparse import hstack, csr_matrix
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
)
logger = logging.getLogger("mail_gateway_api")

ARTIFACTS_PATH = Path(__file__).parent / "model_artifacts.joblib"
artifacts = joblib.load(ARTIFACTS_PATH)
model = artifacts["model"]
vectorizer = artifacts["vectorizer"]
scaler = artifacts["scaler"]
header_features = artifacts["header_features"]
model_metrics = artifacts["metrics"]
sklearn_version = artifacts["sklearn_version"]

logger.info(
    "Model loaded: vocab_size=%d, sklearn=%s",
    len(vectorizer.vocabulary_),
    sklearn_version,
)

class EmailRequest(BaseModel):
    subject: str = Field(..., min_length=1, max_length=300, description="Тема письма")
    body: str = Field(..., min_length=1, max_length=10000, description="Текст письма")
    spf_pass: int = Field(..., ge=0, le=1, description="Результат проверки SPF (0 или 1)")
    dkim_pass: int = Field(..., ge=0, le=1, description="Результат проверки DKIM (0 или 1)")
    num_links: int = Field(..., ge=0, le=100, description="Количество ссылок в письме")
    has_suspicious_attachment: int = Field(..., ge=0, le=1, description="Подозрительное вложение (0 или 1)")

class PredictionResponse(BaseModel):
    is_malicious: bool
    label: str
    probability: float
    risk_level: str
    inference_ms: float

app = FastAPI(
    title="Mail Gateway Anti-Spam & Phishing API",
    description="Микросервис фильтрации спама и фишинга для почтового шлюза на базе TfidfVectorizer и LogisticRegression",
    version="1.0.0",
)

@app.get("/health")
async def health_check():
    return {
        "status": "healthy",
        "vocab_size": len(vectorizer.vocabulary_),
        "sklearn_version": sklearn_version,
        "test_f1": model_metrics["f1_score"],
    }

@app.post("/predict", response_model=PredictionResponse)
async def predict(data: EmailRequest):
    t0 = time.perf_counter()
    try:
        full_text = f"{data.subject} {data.body}".strip()
        x_txt = vectorizer.transform([full_text])
        x_hdr_raw = np.array(
            [[data.spf_pass, data.dkim_pass, data.num_links, data.has_suspicious_attachment]],
            dtype=float,
        )
        x_hdr = csr_matrix(scaler.transform(x_hdr_raw))
        x_combined = hstack([x_txt, x_hdr]).tocsr()

        prob = float(model.predict_proba(x_combined)[0, 1])
        is_mal = prob >= 0.5
        label = "spam_or_phishing" if is_mal else "legitimate"
        if prob >= 0.80:
            risk = "high"
        elif prob >= 0.50:
            risk = "medium"
        else:
            risk = "low"

        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 3)
        logger.info(
            "PREDICT | label=%s | prob=%.4f | risk=%s | spf=%d dkim=%d links=%d | %.3f ms",
            label,
            prob,
            risk,
            data.spf_pass,
            data.dkim_pass,
            data.num_links,
            elapsed_ms,
        )
        return PredictionResponse(
            is_malicious=is_mal,
            label=label,
            probability=round(prob, 4),
            risk_level=risk,
            inference_ms=elapsed_ms,
        )
    except Exception as exc:
        logger.exception("Inference error")
        raise HTTPException(status_code=500, detail=str(exc))
