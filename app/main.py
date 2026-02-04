from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
import logging
import sys
import numpy as np

from app.config import Config
from app.schemas import PredictionResponse, ErrorResponse
from app.utils.loader import load_artifacts, get_model_info
from app.utils.preprocessing import validate_and_prepare, validate_feature_ranges
from app.utils.validators import parse_csv, validate_file_extension
from app.utils.explain import explain_prediction

# Configure logging
logging.basicConfig(
    level=getattr(logging, Config.LOG_LEVEL),
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.StreamHandler(sys.stdout)
    ]
)

logger = logging.getLogger(__name__)

# Initialize FastAPI app
app = FastAPI(
    title=Config.API_TITLE,
    description=Config.API_DESCRIPTION,
    version=Config.API_VERSION,
    docs_url="/docs",
    redoc_url="/redoc"
)

# Enable CORS for React Frontend
app.add_middleware(
    CORSMiddleware,
    allow_origins=Config.CORS_ORIGINS,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Load model artifacts on startup
logger.info("Starting FastAPI application...")
try:
    model, scaler, feature_names, metadata = load_artifacts()
    logger.info("Model artifacts loaded successfully")
except Exception as e:
    logger.error(f"Failed to load model artifacts on startup: {e}")
    logger.error("Application will start but predictions will fail until artifacts are available")


@app.get("/", tags=["Health"])
def root():
    """
    Health check endpoint.
    
    Returns basic API information and model status.
    """
    try:
        model_info = get_model_info()
        return {
            "message": "Organic Fertilizer Detection API Running Successfully",
            "status": "healthy",
            "model": {
                "name": model_info["model_info"]["name"],
                "version": model_info["model_info"]["version"],
                "training_date": model_info["model_info"]["training_date"],
                "accuracy": model_info["performance_metrics"]["Accuracy"],
                "roc_auc": model_info["performance_metrics"]["ROC AUC"]
            }
        }
    except Exception as e:
        return {
            "message": "API Running but model not loaded",
            "status": "degraded",
            "error": str(e)
        }


@app.get("/model/info", tags=["Model"])
def model_info():
    """
    Get detailed model information including metadata and performance metrics.
    """
    try:
        info = get_model_info()
        return info
    except Exception as e:
        logger.error(f"Error retrieving model info: {e}")
        raise HTTPException(status_code=500, detail=f"Failed to retrieve model info: {str(e)}")


@app.post("/predict", response_model=PredictionResponse, tags=["Prediction"])
async def predict(file: UploadFile = File(..., description="CSV file with spectral indices")):
    """
    Predict organic fertilizer application from spectral indices.
    
    **Input**: CSV file with spectral index columns (NDVI, SAVI, EVI, etc.)
    
    **Output**: 
    - `organic_likelihood`: Probability (0-100%) that organic fertilizer was applied
    - `prediction`: 1 = fertilizer detected, 0 = no fertilizer detected
    - `confidence`: Model confidence in the prediction
    """
    try:
        # Validate file extension
        validate_file_extension(file.filename)
        
        # Parse CSV
        df = parse_csv(file)
        
        # Validate and prepare features
        X = validate_and_prepare(df, feature_names)
        
        # Optional: Validate feature ranges
        validate_feature_ranges(X, feature_names)
        
        # Scale features
        X_scaled = scaler.transform(X)
        
        # Predict probabilities
        probs = model.predict_proba(X_scaled)[:, 1]  # Probability of class 1 (fertilizer detected)
        
        # Make binary predictions
        preds = (probs > 0.5).astype(int)
        
        # Calculate confidence (max probability)
        confidence = float(max(probs[0], 1 - probs[0]))
        
        response = {
            "organic_likelihood": float(probs[0] * 100),
            "prediction": int(preds[0]),
            "confidence": confidence,
            "explanation": None
        }
        
        logger.info(f"Prediction successful: {response}")
        
        return PredictionResponse(**response)
    
    except ValueError as e:
        logger.error(f"Validation error: {e}")
        raise HTTPException(status_code=400, detail=str(e))
    
    except Exception as e:
        logger.error(f"Prediction error: {e}")
        raise HTTPException(status_code=500, detail=f"Prediction failed: {str(e)}")


@app.post("/explain", response_model=PredictionResponse, tags=["Prediction"])
async def explain(file: UploadFile = File(..., description="CSV file with spectral indices")):
    """
    Predict organic fertilizer application with SHAP-based explanation.
    
    **Input**: CSV file with spectral index columns (NDVI, SAVI, EVI, etc.)
    
    **Output**: 
    - `organic_likelihood`: Probability (0-100%) that organic fertilizer was applied
    - `prediction`: 1 = fertilizer detected, 0 = no fertilizer detected
    - `confidence`: Model confidence in the prediction
    - `explanation`: SHAP values showing which features contributed most to the prediction
    
    **Note**: This endpoint is slower than `/predict` due to SHAP computation.
    """
    try:
        # Validate file extension
        validate_file_extension(file.filename)
        
        # Parse CSV
        df = parse_csv(file)
        
        # Validate and prepare features
        X = validate_and_prepare(df, feature_names)
        
        # Optional: Validate feature ranges
        validate_feature_ranges(X, feature_names)
        
        # Generate SHAP explanation
        explanation = explain_prediction(model, scaler, feature_names, X)
        
        # Also make prediction for context
        X_scaled = scaler.transform(X)
        prob = float(model.predict_proba(X_scaled)[0, 1])
        pred = 1 if prob > 0.5 else 0
        confidence = float(max(prob, 1 - prob))
        
        response = {
            "organic_likelihood": prob * 100,
            "prediction": pred,
            "confidence": confidence,
            "explanation": explanation
        }
        
        logger.info(f"Explanation successful: prediction={pred}, likelihood={prob*100:.2f}%")
        
        return PredictionResponse(**response)
    
    except ValueError as e:
        logger.error(f"Validation error: {e}")
        raise HTTPException(status_code=400, detail=str(e))
    
    except Exception as e:
        logger.error(f"Explanation error: {e}")
        raise HTTPException(status_code=500, detail=f"Explanation failed: {str(e)}")


@app.get("/features", tags=["Model"])
def get_features():
    """
    Get the list of required feature names for predictions.
    
    Returns the 61 spectral indices required by the model.
    """
    try:
        return {
            "feature_count": len(feature_names),
            "features": feature_names
        }
    except Exception as e:
        logger.error(f"Error retrieving features: {e}")
        raise HTTPException(status_code=500, detail=f"Failed to retrieve features: {str(e)}")


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
