from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from pathlib import Path
import csv
import pickle
import statistics
import xgboost as xgb

try:
    import joblib
except ImportError:
    joblib = None

app = FastAPI(title="Auto Valuation Portal API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"

gbm_pipeline = None
xgb_model = None
load_errors = []
dataset_rows = []


def _load_pickle_or_joblib(path: Path):
    with open(path, "rb") as f:
        try:
            return pickle.load(f)
        except Exception as pickle_exc:
            if joblib is not None:
                return joblib.load(path)
            raise pickle_exc


def _load_dataset_prices():
    rows = []
    candidates = [
        DATA_DIR / "cardekho_dataset.csv",
        DATA_DIR / "Car details v3.csv",
    ]
    for csv_path in candidates:
        if not csv_path.exists():
            continue
        try:
            with open(csv_path, "r", encoding="utf-8", errors="ignore", newline="") as f:
                reader = csv.DictReader(f)
                for row in reader:
                    raw_price = (
                        row.get("selling_price")
                        or row.get("Selling_Price")
                        or row.get("price")
                        or ""
                    )
                    cleaned = "".join(ch for ch in str(raw_price) if ch.isdigit() or ch == ".")
                    if not cleaned:
                        continue
                    price_val = float(cleaned)
                    # cardekho_dataset often stores selling_price in lakhs (e.g., 5.5)
                    if "cardekho" in csv_path.name.lower() and price_val < 200:
                        price_inr = price_val * 100000
                    else:
                        price_inr = price_val

                    name = (row.get("name") or row.get("Car_Name") or "").lower()
                    fuel = (row.get("fuel") or row.get("Fuel_Type") or "").lower()
                    year_raw = row.get("year") or row.get("Year") or "0"
                    try:
                        year_val = int(float(year_raw))
                    except ValueError:
                        year_val = 0

                    if price_inr > 10000:
                        rows.append(
                            {
                                "name": name,
                                "fuel": fuel,
                                "year": year_val,
                                "price_inr": price_inr,
                            }
                        )
        except Exception as exc:
            load_errors.append(f"Dataset load failed ({csv_path.name}): {exc}")
    return rows


def load_artifacts():
    global gbm_pipeline, xgb_model, load_errors, dataset_rows
    load_errors = []
    gbm_pipeline = None
    xgb_model = None

    gbm_path = DATA_DIR / "GBM_Regressor_pipeline.pkl"
    if gbm_path.exists():
        try:
            gbm_pipeline = _load_pickle_or_joblib(gbm_path)
        except Exception as exc:
            load_errors.append(f"GBM load failed: {exc}")
    else:
        load_errors.append("Missing artifact: data/GBM_Regressor_pipeline.pkl")

    xgb_path = DATA_DIR / "Best_model.xgb"
    if xgb_path.exists():
        try:
            booster = xgb.XGBRegressor()
            booster.load_model(str(xgb_path))
            xgb_model = booster
        except Exception as exc:
            load_errors.append(f"XGB load failed: {exc}")
    else:
        load_errors.append("Missing artifact: data/Best_model.xgb")

    dataset_rows = _load_dataset_prices()


load_artifacts()


class ValuationRequest(BaseModel):
    brand: str
    model: str
    year: int
    km_driven: int
    fuel_type: str
    seller_type: str
    model_choice: str = "auto"


@app.get("/")
def root():
    return {
        "service": "Auto Valuation Portal API",
        "status": "ok",
        "health": "/health",
        "predict": "/predict",
        "docs": "/docs",
    }


@app.get("/health")
def health():
    files = sorted(p.name for p in DATA_DIR.iterdir()) if DATA_DIR.exists() else []
    return {
        "status": "ok",
        "data_files": files,
        "dataset_rows_loaded": len(dataset_rows),
        "gbm_loaded": gbm_pipeline is not None,
        "xgb_loaded": xgb_model is not None,
        "warnings": load_errors,
    }


def _dataset_anchor_price(req: ValuationRequest):
    brand_q = req.brand.strip().lower()
    model_q = req.model.strip().lower()
    fuel_q = req.fuel_type.strip().lower()

    exact_matches = [
        r["price_inr"]
        for r in dataset_rows
        if brand_q in r["name"] and model_q in r["name"] and (not fuel_q or fuel_q in r["fuel"])
    ]
    if exact_matches:
        return statistics.median(exact_matches), "dataset_brand_model_fuel"

    brand_matches = [
        r["price_inr"] for r in dataset_rows if brand_q and brand_q in r["name"]
    ]
    if brand_matches:
        return statistics.median(brand_matches), "dataset_brand_median"

    return None, None


@app.post("/predict")
def predict_price(req: ValuationRequest):
    if req.model_choice in ("auto", "gbm") and gbm_pipeline is not None:
        return {
            "status": "ready_for_mapping",
            "engine": "GBM_Regressor_pipeline.pkl",
            "input": req.model_dump(),
            "note": "Pipeline loaded; feature column mapping next.",
            "warnings": load_errors,
        }

    if req.model_choice in ("auto", "xgb") and xgb_model is not None:
        return {
            "status": "ready_for_mapping",
            "engine": "Best_model.xgb",
            "input": req.model_dump(),
            "note": "XGB model loaded; scaled feature mapping next.",
            "warnings": load_errors,
        }

    age = max(0, 2026 - req.year)
    anchor, source = _dataset_anchor_price(req)

    if anchor is not None:
        adjusted = anchor * (0.94 ** min(age, 12)) - (req.km_driven * 0.25)
        estimate = max(80000, int(adjusted))
        status = "dataset_estimate"
    else:
        estimate = max(100000, int(900000 * (0.88 ** age) - (req.km_driven * 0.4)))
        status = "fallback_estimate"
        source = "formula_fallback"

    return {
        "status": status,
        "source": source,
        "estimated_price_inr": estimate,
        "input": req.model_dump(),
        "warnings": load_errors,
    }
