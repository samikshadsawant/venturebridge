"""
Test script for the Organic Fertilizer Detection API.

This script demonstrates how to use the API endpoints.
"""

import requests
import json

# API base URL
BASE_URL = "http://localhost:8000"

def test_health_check():
    """Test the health check endpoint."""
    print("=" * 60)
    print("Testing Health Check Endpoint")
    print("=" * 60)
    
    response = requests.get(f"{BASE_URL}/")
    print(f"Status Code: {response.status_code}")
    print(f"Response: {json.dumps(response.json(), indent=2)}")
    print()

def test_model_info():
    """Test the model info endpoint."""
    print("=" * 60)
    print("Testing Model Info Endpoint")
    print("=" * 60)
    
    response = requests.get(f"{BASE_URL}/model/info")
    print(f"Status Code: {response.status_code}")
    print(f"Response: {json.dumps(response.json(), indent=2)}")
    print()

def test_features():
    """Test the features endpoint."""
    print("=" * 60)
    print("Testing Features Endpoint")
    print("=" * 60)
    
    response = requests.get(f"{BASE_URL}/features")
    print(f"Status Code: {response.status_code}")
    data = response.json()
    print(f"Feature Count: {data['feature_count']}")
    print(f"Features: {', '.join(data['features'][:10])}... (showing first 10)")
    print()

def test_predict(csv_file="sample_data.csv"):
    """Test the prediction endpoint."""
    print("=" * 60)
    print("Testing Prediction Endpoint")
    print("=" * 60)
    
    try:
        with open(csv_file, 'rb') as f:
            files = {'file': (csv_file, f, 'text/csv')}
            response = requests.post(f"{BASE_URL}/predict", files=files)
        
        print(f"Status Code: {response.status_code}")
        if response.status_code == 200:
            data = response.json()
            print(f"Organic Likelihood: {data['organic_likelihood']:.2f}%")
            print(f"Prediction: {'Fertilizer Detected' if data['prediction'] == 1 else 'No Fertilizer'}")
            print(f"Confidence: {data['confidence']:.2%}")
        else:
            print(f"Error: {response.json()}")
        print()
    except FileNotFoundError:
        print(f"Error: {csv_file} not found!")
        print()

def test_explain(csv_file="sample_data.csv"):
    """Test the explanation endpoint."""
    print("=" * 60)
    print("Testing Explanation Endpoint (with SHAP)")
    print("=" * 60)
    
    try:
        with open(csv_file, 'rb') as f:
            files = {'file': (csv_file, f, 'text/csv')}
            response = requests.post(f"{BASE_URL}/explain", files=files)
        
        print(f"Status Code: {response.status_code}")
        if response.status_code == 200:
            data = response.json()
            print(f"Organic Likelihood: {data['organic_likelihood']:.2f}%")
            print(f"Prediction: {'Fertilizer Detected' if data['prediction'] == 1 else 'No Fertilizer'}")
            print(f"Confidence: {data['confidence']:.2%}")
            
            if data.get('explanation'):
                exp = data['explanation']
                print(f"\nSHAP Explanation:")
                print(f"  Base Value: {exp['base_value']:.4f}")
                print(f"  Top Contributing Features:")
                for feat in exp['top_features'][:5]:
                    print(f"    - {feat['feature']}: {feat['shap_value']:.4f} ({feat['direction']})")
        else:
            print(f"Error: {response.json()}")
        print()
    except FileNotFoundError:
        print(f"Error: {csv_file} not found!")
        print()

if __name__ == "__main__":
    print("\n🚀 Organic Fertilizer Detection API Test Suite\n")
    
    # Run all tests
    test_health_check()
    test_model_info()
    test_features()
    test_predict()
    test_explain()
    
    print("=" * 60)
    print("✅ All tests completed!")
    print("=" * 60)
    print("\n📚 View interactive API docs at: http://localhost:8000/docs")
