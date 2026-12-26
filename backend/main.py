from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from pathlib import Path
import pickle
import xgboost as xgb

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


def load_artifacts():
    global gbm_pipeline, xgb_model, load_errors
    load_errors = []

    gbm_path = DATA_DIR / "GBM_Regressor_pipeline.pkl"
    if gbm_path.exists():
        try:
            with open(gbm_path, "rb") as f:
                gbm_pipeline = pickle.load(f)
        except Exception as exc:
            load_errors.append(f"GBM load failed: {exc}")

    xgb_path = DATA_DIR / "Best_model.xgb"
    if xgb_path.exists():
        try:
            booster = xgb.XGBRegressor()
            booster.load_model(str(xgb_path))
            xgb_model = booster
        except Exception as exc:
            load_errors.append(f"XGB load failed: {exc}")


load_artifacts()


class ValuationRequest(BaseModel):
    brand: str
    model: str
    year: int
    km_driven: int
    fuel_type: str
    seller_type: str
    model_choice: str = "auto"


@app.get("/health")
def health():
    files = sorted(p.name for p in DATA_DIR.iterdir()) if DATA_DIR.exists() else []
    return {
        "status": "ok",
        "data_files": files,
        "gbm_loaded": gbm_pipeline is not None,
        "xgb_loaded": xgb_model is not None,
        "warnings": load_errors,
    }


@app.post("/predict")
def predict_price(req: ValuationRequest):
    if req.model_choice in ("auto", "gbm") and gbm_pipeline is not None:
        return {
            "status": "ready_for_mapping",
            "engine": "GBM_Regressor_pipeline.pkl",
            "input": req.model_dump(),
            "note": "Pipeline loaded; feature column mapping next.",
        }

    if req.model_choice in ("auto", "xgb") and xgb_model is not None:
        return {
            "status": "ready_for_mapping",
            "engine": "Best_model.xgb",
            "input": req.model_dump(),
            "note": "XGB model loaded; scaled feature mapping next.",
        }

    age = max(0, 2026 - req.year)
    rough_estimate = max(100000, int(900000 * (0.88 ** age) - (req.km_driven * 0.4)))
    return {
        "status": "fallback_estimate",
        "estimated_price_inr": rough_estimate,
        "input": req.model_dump(),
        "warnings": load_errors,
    }
