from fastapi import UploadFile
import pandas as pd
import io
import logging

logger = logging.getLogger(__name__)

def parse_csv(file: UploadFile) -> pd.DataFrame:
    """
    Parse and validate uploaded CSV file.
    
    Args:
        file: Uploaded CSV file from FastAPI
    
    Returns:
        pd.DataFrame: Parsed DataFrame
    
    Raises:
        ValueError: If CSV is invalid or empty
    """
    try:
        # Read file content
        content = file.file.read()
        
        # Parse CSV
        df = pd.read_csv(io.BytesIO(content))
        
        # Validate not empty
        if df.empty:
            raise ValueError("Uploaded CSV is empty.")
        
        logger.info(f"Successfully parsed CSV with {len(df)} rows and {len(df.columns)} columns")
        
        return df
    
    except pd.errors.EmptyDataError:
        logger.error("CSV file is empty")
        raise ValueError("CSV file is empty")
    
    except pd.errors.ParserError as e:
        logger.error(f"CSV parsing error: {e}")
        raise ValueError(f"Invalid CSV format: {e}")
    
    except Exception as e:
        logger.error(f"Error parsing CSV file: {e}")
        raise ValueError(f"Invalid CSV file: {e}")
    
    finally:
        # Reset file pointer for potential re-reading
        file.file.seek(0)


def validate_file_extension(filename: str) -> None:
    """
    Validate that uploaded file has .csv extension.
    
    Args:
        filename: Name of uploaded file
    
    Raises:
        ValueError: If file is not a CSV
    """
    if not filename.lower().endswith('.csv'):
        raise ValueError(f"Invalid file type. Expected .csv, got: {filename}")
