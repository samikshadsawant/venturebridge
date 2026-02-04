import pandas as pd
import logging
from typing import List

logger = logging.getLogger(__name__)

def validate_and_prepare(df: pd.DataFrame, required_features: List[str]) -> pd.DataFrame:
    """
    Validate that the DataFrame contains all required features and prepare for inference.
    
    Args:
        df: Input DataFrame with feature columns
        required_features: List of required feature column names
    
    Returns:
        pd.DataFrame: DataFrame with only the required features in correct order
    
    Raises:
        ValueError: If required features are missing
    """
    # Check for missing features
    missing = [f for f in required_features if f not in df.columns]
    
    if missing:
        logger.error(f"Missing required feature columns: {missing}")
        raise ValueError(f"Missing required feature columns: {missing}")
    
    # Check for extra features (log warning but don't fail)
    extra = [f for f in df.columns if f not in required_features]
    if extra:
        logger.warning(f"Extra columns in input data (will be ignored): {extra}")
    
    # Select and order features correctly
    X = df[required_features]
    
    # Check for NaN values
    if X.isnull().any().any():
        nan_cols = X.columns[X.isnull().any()].tolist()
        logger.error(f"NaN values found in columns: {nan_cols}")
        raise ValueError(f"Input data contains NaN values in columns: {nan_cols}")
    
    logger.info(f"Successfully validated {len(X)} samples with {len(required_features)} features")
    
    return X


def validate_feature_ranges(df: pd.DataFrame, feature_names: List[str]) -> None:
    """
    Validate that feature values are within reasonable ranges.
    This is a sanity check for spectral indices.
    
    Args:
        df: Input DataFrame with feature columns
        feature_names: List of feature column names
    
    Raises:
        ValueError: If feature values are outside reasonable ranges
    """
    # Most spectral indices should be in range [-1, 1] or similar
    # This is a soft validation - log warnings for suspicious values
    
    for feature in feature_names:
        if feature in df.columns:
            min_val = df[feature].min()
            max_val = df[feature].max()
            
            # Check for extreme values (likely data errors)
            if min_val < -10 or max_val > 10:
                logger.warning(
                    f"Feature '{feature}' has extreme values: min={min_val:.2f}, max={max_val:.2f}. "
                    "This may indicate data quality issues."
                )
