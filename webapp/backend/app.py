
from fastapi import FastAPI, BackgroundTasks, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import List, Optional
import os
import sys

# Add current directory to path
current_dir = os.path.dirname(os.path.abspath(__file__))
sys.path.append(current_dir)

from ml_logic import TestPrioritizationModel

app = FastAPI(title="LTR Test Prioritization API")

# CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Robust Dataset Path Resolution
# webapp/backend/app.py -> webapp/backend -> webapp -> webSE (root)
BASE_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DATASET_FILENAME = "merged_output_154_cols_labeled.csv"
DATASET_PATH = os.path.join(BASE_DIR, DATASET_FILENAME)

print(f"DEBUG: Calculated Dataset Path: {DATASET_PATH}")
if not os.path.exists(DATASET_PATH):
    print(f"WARNING: Dataset not found at {DATASET_PATH}")

model_instance = TestPrioritizationModel(DATASET_PATH)

class TrainRequest(BaseModel):
    models: List[str] = ["LightGBM", "XGBoost", "CatBoost"]

@app.get("/")
def read_root():
    return {"message": "LTR Test Prioritization API is running", "dataset_path": DATASET_PATH}

@app.post("/api/load-data")
async def load_data():
    try:
        stats = model_instance.load_and_preprocess()
        return {"status": "success", "message": "Data loaded successfully", "stats": stats}
    except Exception as e:
        import traceback
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/api/train")
async def train_models(request: TrainRequest, background_tasks: BackgroundTasks):
    if model_instance.df is None:
        raise HTTPException(status_code=400, detail="Data not loaded. Call /load-data first.")
    
    background_tasks.add_task(model_instance.train, request.models)
    return {"status": "accepted", "message": "Training started in background"}

@app.get("/api/results")
async def get_results():
    if not model_instance.models:
        return {"status": "pending", "message": "No models trained yet"}
    
    try:
        results = model_instance.evaluate()
        return {"status": "success", "results": results}
    except Exception as e:
        return {"status": "error", "detail": str(e)}

@app.get("/api/shap/{model_name}")
async def get_shap(model_name: str):
    if model_name not in model_instance.models:
        raise HTTPException(status_code=404, detail=f"Model {model_name} not found or not trained")
    
    try:
        data = model_instance.get_shap_values(model_name)
        return data
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/api/rankings/{model_name}")
async def get_rankings(model_name: str):
    if model_name not in model_instance.models:
        raise HTTPException(status_code=404, detail=f"Model {model_name} not found or not trained")
        
    try:
        data = model_instance.get_example_rankings(model_name)
        return data
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
