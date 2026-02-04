import os
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent

class Config:
    """Configuration settings for the FastAPI backend."""
    
    # Model artifacts directory
    MODEL_DIR = BASE_DIR / "models"
    MODEL_PATH = MODEL_DIR / "model.joblib"
    SCALER_PATH = MODEL_DIR / "scaler.joblib"
    METADATA_PATH = MODEL_DIR / "metadata.json"
    
    # API settings
    API_TITLE = "Organic Fertilizer Detection API"
    API_DESCRIPTION = "ML-powered API for detecting organic fertilizer/manure application on crop fields using satellite spectral indices"
    API_VERSION = "1.0.0"
    
    # CORS settings
    CORS_ORIGINS = ["*"]  # In production, replace with specific frontend URLs
    
    # Logging
    LOG_LEVEL = os.getenv("LOG_LEVEL", "INFO")
