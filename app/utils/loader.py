import json
import joblib
import logging
from pathlib import Path
from app.config import Config

logger = logging.getLogger(__name__)

# Global variables to store loaded artifacts
_model = None
_scaler = None
_feature_names = None
_metadata = None

def load_artifacts():
    """
    Load model, scaler, and metadata from disk.
    Uses singleton pattern to load artifacts only once.
    
    Returns:
        tuple: (model, scaler, feature_names, metadata)
    
    Raises:
        RuntimeError: If artifacts cannot be loaded
        FileNotFoundError: If artifact files are missing
    """
    global _model, _scaler, _feature_names, _metadata
    
    # Return cached artifacts if already loaded
    if _model is not None:
        return _model, _scaler, _feature_names, _metadata
    
    try:
        logger.info("Loading model artifacts...")
        
        # Validate paths exist
        if not Config.MODEL_PATH.exists():
            raise FileNotFoundError(f"Model file not found: {Config.MODEL_PATH}")
        if not Config.SCALER_PATH.exists():
            raise FileNotFoundError(f"Scaler file not found: {Config.SCALER_PATH}")
        if not Config.METADATA_PATH.exists():
            raise FileNotFoundError(f"Metadata file not found: {Config.METADATA_PATH}")
        
        # Load model
        logger.info(f"Loading model from {Config.MODEL_PATH}")
        _model = joblib.load(Config.MODEL_PATH)
        
        # Load scaler
        logger.info(f"Loading scaler from {Config.SCALER_PATH}")
        _scaler = joblib.load(Config.SCALER_PATH)
        
        # Load metadata
        logger.info(f"Loading metadata from {Config.METADATA_PATH}")
        with open(Config.METADATA_PATH, "r") as f:
            _metadata = json.load(f)
        
        # Extract feature names from metadata
        _feature_names = _metadata["data_info"]["feature_names"]
        
        logger.info(f"Successfully loaded artifacts. Model: {_metadata['model_info']['name']}, "
                   f"Version: {_metadata['model_info']['version']}, "
                   f"Features: {len(_feature_names)}")
        
        return _model, _scaler, _feature_names, _metadata
    
    except FileNotFoundError as e:
        logger.error(f"Artifact file not found: {e}")
        raise RuntimeError(f"Failed to load model artifacts: {e}")
    except Exception as e:
        logger.error(f"Error loading model artifacts: {e}")
        raise RuntimeError(f"Failed to load model artifacts: {e}")


def get_model_info():
    """
    Get model metadata information.
    
    Returns:
        dict: Model metadata including version, performance metrics, etc.
    """
    _, _, _, metadata = load_artifacts()
    return metadata
