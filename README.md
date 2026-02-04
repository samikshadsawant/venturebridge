# Organic Fertilizer Detection API

Production-grade FastAPI backend for detecting organic fertilizer/manure application on crop fields using satellite spectral indices and Machine Learning.

## 🎯 What This API Does

This API detects **organic fertilizer (manure) application events** on crop fields by analyzing satellite spectral indices from Sentinel-2 imagery. It does **NOT** certify farms as "organic" - it identifies specific manure application events for:

- Environmental compliance monitoring (EU nitrates directive)
- Soil fertility management
- Agricultural practice verification
- Remote sensing applications

## 🚀 Features

- ✅ **ML-Powered Predictions**: Random Forest classifier with 88% accuracy, 96.7% ROC AUC
- ✅ **SHAP Explainability**: Understand which spectral indices drive each prediction
- ✅ **Production-Ready**: Comprehensive error handling, logging, and validation
- ✅ **Docker Support**: Containerized deployment
- ✅ **CORS Enabled**: Ready for React/web frontend integration
- ✅ **Auto-Generated Docs**: Interactive API documentation at `/docs`

## 📋 Requirements

- Python 3.10+
- Model artifacts (automatically included in `app/models/`)

## 🛠️ Installation

### Local Development

1. **Install dependencies**:
```bash
cd backend
pip install -r requirements.txt
```

2. **Run the server**:
```bash
uvicorn app.main:app --reload
```

The API will be available at `http://localhost:8000`

### Docker Deployment

1. **Build the Docker image**:
```bash
docker build -t organic-fertilizer-api .
```

2. **Run the container**:
```bash
docker run -p 8000:8000 organic-fertilizer-api
```

## 📚 API Endpoints

### Health Check
```bash
GET /
```
Returns API status and model information.

### Get Model Info
```bash
GET /model/info
```
Returns detailed model metadata, performance metrics, and configuration.

### Get Required Features
```bash
GET /features
```
Returns the list of 61 spectral indices required for predictions.

### Predict (Basic)
```bash
POST /predict
```
Upload a CSV file with spectral indices to get organic fertilizer detection prediction.

**Input**: CSV file with columns matching the 61 required features (NDVI, SAVI, EVI, etc.)

**Output**:
```json
{
  "organic_likelihood": 87.5,
  "prediction": 1,
  "confidence": 0.875,
  "explanation": null
}
```

### Predict with Explanation
```bash
POST /explain
```
Same as `/predict` but includes SHAP-based explanation of feature contributions.

**Output**:
```json
{
  "organic_likelihood": 87.5,
  "prediction": 1,
  "confidence": 0.875,
  "explanation": {
    "base_value": 0.5,
    "feature_names": ["B1", "B2", "NDVI", ...],
    "shap_values": [0.15, 0.12, 0.08, ...],
    "scaled_values": [0.75, 0.68, 0.82, ...],
    "top_features": [
      {
        "feature": "NDVI",
        "shap_value": 0.15,
        "abs_contribution": 0.15,
        "direction": "positive"
      },
      ...
    ]
  }
}
```

## 🧪 Testing the API

### Using cURL

**Health check**:
```bash
curl http://localhost:8000/
```

**Get features**:
```bash
curl http://localhost:8000/features
```

**Make prediction**:
```bash
curl -X POST "http://localhost:8000/predict" \
  -H "accept: application/json" \
  -H "Content-Type: multipart/form-data" \
  -F "file=@your_data.csv"
```

**Get explanation**:
```bash
curl -X POST "http://localhost:8000/explain" \
  -H "accept: application/json" \
  -H "Content-Type: multipart/form-data" \
  -F "file=@your_data.csv"
```

### Using Swagger UI

Navigate to `http://localhost:8000/docs` for interactive API documentation where you can:
- View all endpoints
- Test API calls directly in the browser
- See request/response schemas
- Download OpenAPI specification

## 📊 Input Data Format

Your CSV file should contain the following 61 spectral indices as columns:

**Sentinel-2 Bands**: B1, B2, B3, B4, B5, B6, B7, B8, B8A, B9, B11, B12

**Vegetation Indices**: NDVI, NSNDVI, GNDVI, RENDVI1, RENDVI2, RENDVI3, GRNDVI, GBNDVI, SAVI, OSAVI, MSAVI, TSAVI, ATSAVI, RVI, DVI, CVI, CTVI, AVI, ARVI1, ARVI2, EVI1, EVI2, EVI3, WDRVI, MTVI1, MTVI2, EOMI1, EOMI2, EOMI3, EOMI4

**Other Indices**: NBR, NBR2, CI1, CI2, CI3, GCI, SCI, NDRE1, NDRE2, NDRE3, CARI1, CARI2, MCARI, MCARI1, MCARI2, BSI, GLI, ALTERATION, SDI

**Example CSV**:
```csv
B1,B2,B3,B4,B5,B6,B7,B8,B8A,B9,B11,B12,NDVI,SAVI,...
0.05,0.06,0.07,0.08,0.15,0.20,0.25,0.30,0.28,0.02,0.18,0.12,0.65,0.45,...
```

## 🏗️ Project Structure

```
backend/
├── app/
│   ├── __init__.py
│   ├── main.py              # FastAPI application
│   ├── config.py            # Configuration settings
│   ├── schemas.py           # Pydantic models
│   ├── models/              # Model artifacts
│   │   ├── model.joblib
│   │   ├── scaler.joblib
│   │   └── metadata.json
│   └── utils/
│       ├── __init__.py
│       ├── loader.py        # Model loading
│       ├── preprocessing.py # Feature validation
│       ├── explain.py       # SHAP explainability
│       └── validators.py    # Input validation
├── requirements.txt
├── Dockerfile
└── README.md
```

## 🔧 Configuration

Edit `app/config.py` to customize:
- Model artifact paths
- API metadata
- CORS origins (for production, specify your frontend URL)
- Logging level

## 📈 Model Information

- **Model Type**: Random Forest Classifier
- **Version**: 1.0.0
- **Training Date**: 2026-02-03
- **Features**: 61 spectral indices
- **Performance**:
  - Accuracy: 88.0%
  - ROC AUC: 96.7%
  - Precision (Organic): 97.1%
  - Recall (Organic): 79.3%
  - F1 Score: 84.4%

## 🐛 Troubleshooting

**Model artifacts not found**:
- Ensure `app/models/` contains `model.joblib`, `scaler.joblib`, and `metadata.json`
- Check file paths in `app/config.py`

**Missing features error**:
- Verify your CSV contains all 61 required spectral indices
- Use `GET /features` to see the exact feature names

**SHAP explanation slow**:
- This is normal - SHAP computation is computationally intensive
- Use `/predict` for faster predictions without explanations

## 📝 License

This project is part of the organic fertilizer detection research. See main repository for license details.

## 🤝 Contributing

For issues or contributions, please refer to the main project repository.

## 📧 Contact

For questions about the API or model, please open an issue in the main repository.
