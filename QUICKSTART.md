# 🚀 Quick Start Guide

## Start the API Server

```bash
cd backend
uvicorn app.main:app --reload
```

Server will run at: **http://localhost:8000**

## View Interactive Documentation

Open in your browser:
- **Swagger UI**: http://localhost:8000/docs
- **ReDoc**: http://localhost:8000/redoc

## Test the API

### Option 1: Use the Test Script
```bash
python test_api.py
```

### Option 2: Use cURL

**Health Check**:
```bash
curl http://localhost:8000/
```

**Get Features**:
```bash
curl http://localhost:8000/features
```

**Make Prediction**:
```bash
curl -X POST "http://localhost:8000/predict" \
  -H "Content-Type: multipart/form-data" \
  -F "file=@sample_data.csv"
```

**Get Explanation**:
```bash
curl -X POST "http://localhost:8000/explain" \
  -H "Content-Type: multipart/form-data" \
  -F "file=@sample_data.csv"
```

### Option 3: Use Python Requests

```python
import requests

# Make prediction
with open('sample_data.csv', 'rb') as f:
    files = {'file': ('sample_data.csv', f, 'text/csv')}
    response = requests.post('http://localhost:8000/predict', files=files)
    print(response.json())
```

## Input Data Format

Your CSV must have these 61 columns:
```
B1,B2,B3,B4,B5,B6,B7,B8,B8A,B9,B11,B12,
NDVI,NSNDVI,GNDVI,RENDVI1,RENDVI2,RENDVI3,GRNDVI,GBNDVI,
SAVI,OSAVI,MSAVI,TSAVI,ATSAVI,RVI,DVI,CVI,CTVI,AVI,
ARVI1,ARVI2,EVI1,EVI2,EVI3,WDRVI,MTVI1,MTVI2,
EOMI1,EOMI2,EOMI3,EOMI4,NBR,NBR2,
CI1,CI2,CI3,GCI,SCI,
NDRE1,NDRE2,NDRE3,
CARI1,CARI2,MCARI,MCARI1,MCARI2,
BSI,GLI,ALTERATION,SDI
```

See `sample_data.csv` for an example.

## Docker Deployment

```bash
# Build image
docker build -t organic-fertilizer-api .

# Run container
docker run -p 8000:8000 organic-fertilizer-api
```

## Troubleshooting

**Server won't start?**
- Check if port 8000 is already in use
- Ensure all dependencies are installed: `pip install -r requirements.txt`

**Model not found?**
- Verify `app/models/` contains: `model.joblib`, `scaler.joblib`, `metadata.json`

**Missing features error?**
- Use `GET /features` to see required column names
- Ensure your CSV has all 61 spectral indices

**Need help?**
- Check the full [README.md](README.md) for detailed documentation
- View API docs at http://localhost:8000/docs
