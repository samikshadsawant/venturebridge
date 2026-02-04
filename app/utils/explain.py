import shap
import numpy as np
import pandas as pd
import logging
from typing import Dict, List

logger = logging.getLogger(__name__)

def explain_prediction(model, scaler, feature_names: List[str], df: pd.DataFrame) -> Dict:
    """
    Generate SHAP-based explanation for model predictions.
    
    Args:
        model: Trained ML model (Random Forest)
        scaler: Fitted scaler for feature normalization
        feature_names: List of feature names
        df: Input DataFrame with features (single row expected)
    
    Returns:
        dict: Explanation containing base_value, feature_names, shap_values, and scaled_values
    
    Raises:
        ValueError: If input data is invalid
        RuntimeError: If SHAP explanation fails
    """
    try:
        # Ensure we have exactly one sample
        if len(df) != 1:
            logger.warning(f"Expected 1 sample for explanation, got {len(df)}. Using first sample only.")
            df = df.iloc[[0]]
        
        # Scale features
        X = scaler.transform(df[feature_names])
        
        logger.info("Generating SHAP explanation using TreeExplainer...")
        
        # Create SHAP explainer for tree-based models
        explainer = shap.TreeExplainer(model)
        
        # Calculate SHAP values
        shap_values = explainer.shap_values(X)
        
        # For binary classification, shap_values is a list [class_0_values, class_1_values]
        # We want explanations for the positive class (organic fertilizer detected)
        if isinstance(shap_values, list):
            shap_values_positive = shap_values[1]  # Class 1 (fertilizer detected)
            base_value = explainer.expected_value[1]
        else:
            shap_values_positive = shap_values
            base_value = explainer.expected_value
        
        # Extract SHAP values for the single sample
        sample_shap_values = shap_values_positive[0]
        
        # Create explanation dictionary
        explanation = {
            "base_value": float(base_value),
            "feature_names": feature_names,
            "shap_values": sample_shap_values.tolist(),
            "scaled_values": X[0].tolist(),
            "top_features": _get_top_features(feature_names, sample_shap_values, top_n=10)
        }
        
        logger.info("SHAP explanation generated successfully")
        
        return explanation
    
    except Exception as e:
        logger.error(f"Failed to generate SHAP explanation: {e}")
        raise RuntimeError(f"Failed to generate SHAP explanation: {e}")


def _get_top_features(feature_names: List[str], shap_values: np.ndarray, top_n: int = 10) -> List[Dict]:
    """
    Get the top N features by absolute SHAP value contribution.
    
    Args:
        feature_names: List of feature names
        shap_values: SHAP values for each feature
        top_n: Number of top features to return
    
    Returns:
        list: List of dicts with feature name, shap_value, and contribution direction
    """
    # Get absolute SHAP values for sorting
    abs_shap = np.abs(shap_values)
    
    # Get indices of top features
    top_indices = np.argsort(abs_shap)[::-1][:top_n]
    
    # Create list of top features with their contributions
    top_features = []
    for idx in top_indices:
        top_features.append({
            "feature": feature_names[idx],
            "shap_value": float(shap_values[idx]),
            "abs_contribution": float(abs_shap[idx]),
            "direction": "positive" if shap_values[idx] > 0 else "negative"
        })
    
    return top_features
