from fastapi import FastAPI
from pydantic import BaseModel
from pathlib import Path

app = FastAPI(title="Auto Valuation Portal API")

DATA_DIR = Path(__file__).resolve().parent.parent / "data"

class ValuationRequest(BaseModel):
    brand: str
    model: str
    year: int
    km_driven: int
    fuel_type: str
    seller_type: str

@app.get("/health")
def health():
    available_files = [p.name for p in DATA_DIR.iterdir()] if DATA_DIR.exists() else []
    return {"status": "ok", "data_files": available_files}

@app.post("/predict")
def predict_price(req: ValuationRequest):
    return {
        "status": "placeholder",
        "input": req.model_dump(),
        "message": "Model pipeline wiring pending in Step 5"
    }
