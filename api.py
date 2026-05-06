
import os
import csv
import json
from datetime import datetime
from typing import Optional, List

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from predict import score_transaction, lookup_customer, CATEGORY_LABELS


# CONFIG

LOGS_FILE = "transaction_logs.csv"
PROFILES_FILE = "customer_profiles.json"
FRONTEND_DIR = "frontend"

LOG_HEADERS = [
    "timestamp", "txn_id", "card_last4", "customer_name",
    "amount", "category", "decision", "fraud_probability",
    "risk_level", "top_reason", "explanations_json",
]


# ----------------------------------------------------------------------
# REQUEST / RESPONSE MODELS
# ----------------------------------------------------------------------
class PredictRequest(BaseModel):
    """Request body for /api/predict."""
    cardholder_name: str = Field(..., min_length=1)
    card_number: str = Field(..., min_length=1)
    amount: float = Field(..., gt=0)
    category: str = Field(..., min_length=1)
    expiry: Optional[str] = None  # cosmetic, not used by model
    cvv: Optional[str] = None     # cosmetic, not used by model


class Explanation(BaseModel):
    feature: str
    impact: float
    direction: str  # "fraud" or "safe"
    message: str


class PredictResponse(BaseModel):
    decision: str
    fraud_probability: Optional[float]
    confidence: Optional[float]
    risk_level: str
    customer_name: Optional[str]
    card_last4: str
    explanations: List[Explanation]
    error: Optional[str]


class LogEntry(BaseModel):
    timestamp: str
    txn_id: str
    card_last4: str
    customer_name: str
    amount: str
    category: str
    decision: str
    fraud_probability: str
    risk_level: str
    top_reason: str


class TestCard(BaseModel):
    cc_num: str
    name: str


# APP INSTANCE

app = FastAPI(
    title="Card Fraud Detection API",
    description="Real-time fraud screening with SHAP explanations",
    version="1.0.0",
)

# CORS — allow the frontend to call us when served from a different origin
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # tighten this in production!
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ----------------------------------------------------------------------
# HELPERS
# ----------------------------------------------------------------------
def append_log(result: dict, amount: float, category: str) -> None:
    """Append the decision to transaction_logs.csv."""
    is_new = not os.path.exists(LOGS_FILE)
    txn_id = f"TXN-{datetime.now().strftime('%Y%m%d%H%M%S%f')[:-3]}"
    top_reason = result["explanations"][0]["message"] if result["explanations"] else ""

    with open(LOGS_FILE, "a", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        if is_new:
            writer.writerow(LOG_HEADERS)
        writer.writerow([
            datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            txn_id,
            result["card_last4"],
            result["customer_name"] or "Unknown",
            f"{amount:.2f}",
            category,
            result["decision"],
            result["fraud_probability"] if result["fraud_probability"] is not None else "",
            result["risk_level"],
            top_reason,
            json.dumps(result["explanations"]),
        ])


def read_logs() -> List[dict]:
    if not os.path.exists(LOGS_FILE):
        return []
    rows = []
    with open(LOGS_FILE, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            rows.append(row)
    return rows


# ----------------------------------------------------------------------
# API ENDPOINTS
# ----------------------------------------------------------------------
@app.get("/api/health")
def health():
    """Simple health-check probe."""
    return {"status": "ok", "service": "fraud-detection-api"}


@app.post("/api/predict", response_model=PredictResponse)
def predict(req: PredictRequest):
    """Score a transaction → APPROVED / DECLINED + explanations."""

    # Strip spaces and dashes from card number
    card_clean = req.card_number.replace(" ", "").replace("-", "")

    # Validate category against the known list
    if req.category not in CATEGORY_LABELS:
        raise HTTPException(
            status_code=400,
            detail=f"Unknown category '{req.category}'. "
                   f"Must be one of: {list(CATEGORY_LABELS.keys())}"
        )

    # Score it
    result = score_transaction(card_clean, req.amount, req.category)

    # Log it (even invalid cards — useful for analyst)
    append_log(result, req.amount, req.category)

    return result


@app.get("/api/logs")
def get_logs(decision: Optional[str] = None, limit: Optional[int] = None):
    """Get all transaction logs (newest first).

    Query params:
        decision : Filter by 'APPROVED' or 'DECLINED'
        limit    : Maximum number of rows to return
    """
    rows = read_logs()
    rows.reverse()  # newest first

    if decision:
        decision = decision.upper()
        rows = [r for r in rows if r.get("decision") == decision]

    if limit and limit > 0:
        rows = rows[:limit]

    # Strip the heavy explanations payload from list view (drill-down only)
    for r in rows:
        r.pop("explanations_json", None)

    # Compute stats
    all_rows = read_logs()
    total = len(all_rows)
    approved = sum(1 for r in all_rows if r["decision"] == "APPROVED")
    declined = sum(1 for r in all_rows if r["decision"] == "DECLINED")
    decline_rate = (declined / total * 100) if total else 0.0

    return {
        "stats": {
            "total": total,
            "approved": approved,
            "declined": declined,
            "decline_rate": round(decline_rate, 2),
        },
        "rows": rows,
    }


@app.get("/api/logs/{txn_id}")
def get_log_detail(txn_id: str):
    """Return the full detail (with parsed SHAP explanations) for a single
    transaction — used by the analyst dashboard's drill-down modal."""
    rows = read_logs()
    for r in rows:
        if r.get("txn_id") == txn_id:
            # Parse the stored JSON back into a list
            try:
                r["explanations"] = json.loads(r.get("explanations_json") or "[]")
            except Exception:
                r["explanations"] = []
            r.pop("explanations_json", None)
            return r
    raise HTTPException(status_code=404, detail=f"Transaction {txn_id} not found")


@app.delete("/api/logs")
def clear_logs():
    """Delete the transaction log file."""
    if os.path.exists(LOGS_FILE):
        os.remove(LOGS_FILE)
    return {"success": True, "message": "Logs cleared"}


@app.get("/api/test-cards", response_model=List[TestCard])
def test_cards(n: int = 3):
    """Return a few sample customer cards for the demo hint."""
    if not os.path.exists(PROFILES_FILE):
        raise HTTPException(
            status_code=503,
            detail=f"{PROFILES_FILE} not found. Run train.py first."
        )
    with open(PROFILES_FILE) as f:
        profiles = json.load(f)
    cards = list(profiles.items())[:n]
    return [
        {"cc_num": cc, "name": f"{p['first']} {p['last']}"}
        for cc, p in cards
    ]


@app.get("/api/categories")
def categories():
    """Return the 14 transaction categories with pretty labels."""
    return [
        {"code": code, "label": label}
        for code, label in CATEGORY_LABELS.items()
    ]



# FRONTEND STATIC SERVING


if os.path.isdir(FRONTEND_DIR):
    @app.get("/")
    def index():
        return FileResponse(os.path.join(FRONTEND_DIR, "index.html"))

    app.mount("/", StaticFiles(directory=FRONTEND_DIR, html=True), name="frontend")