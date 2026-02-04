from pydantic import BaseModel, Field
from typing import Optional, Dict, List

class PredictionResponse(BaseModel):
    """Response schema for prediction endpoints."""
    
    organic_likelihood: float = Field(
        ..., 
        description="Probability (0-100%) that organic fertilizer was applied",
        ge=0.0,
        le=100.0
    )
    prediction: int = Field(
        ..., 
        description="Binary prediction: 1 = fertilizer detected, 0 = no fertilizer detected",
        ge=0,
        le=1
    )
    confidence: float = Field(
        ..., 
        description="Model confidence in the prediction (0-1)",
        ge=0.0,
        le=1.0
    )
    explanation: Optional[Dict] = Field(
        None,
        description="SHAP-based explanation with feature contributions (only for /explain endpoint)"
    )
    
    class Config:
        json_schema_extra = {
            "example": {
                "organic_likelihood": 87.5,
                "prediction": 1,
                "confidence": 0.875,
                "explanation": {
                    "base_value": 0.5,
                    "feature_names": ["NDVI", "SAVI", "EVI"],
                    "shap_values": [0.15, 0.12, 0.08],
                    "scaled_values": [0.75, 0.68, 0.82]
                }
            }
        }


class ErrorResponse(BaseModel):
    """Response schema for error messages."""
    
    error: str = Field(..., description="Error message describing what went wrong")
    detail: Optional[str] = Field(None, description="Additional error details")
    
    class Config:
        json_schema_extra = {
            "example": {
                "error": "Invalid CSV file",
                "detail": "Missing required feature columns: ['NDVI', 'SAVI']"
            }
        }
