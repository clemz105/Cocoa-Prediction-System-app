from flask import Flask, request, jsonify
from flask_cors import CORS  # Add CORS support
import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
import joblib
import os
from datetime import datetime
import matplotlib.pyplot as plt
import seaborn as sns
import urllib.request
from urllib.error import URLError

app = Flask(__name__)
CORS(app)  # Enable CORS for all routes

# Configuration
MODEL_PATH = "cocoa_model.pkl"
DATA_URL = "https://raw.githubusercontent.com/clemz105/development-of-a-machine-learning-model-for-predicting-climate-change-impact-on-cocoa-production/refs/heads/main/cocoa_climate_impact_dataset.csv"
LOCAL_DATA_PATH = "cocoa_climate_impact_dataset.csv"

def download_dataset():
    """Download dataset from URL and save locally"""
    try:
        urllib.request.urlretrieve(DATA_URL, LOCAL_DATA_PATH)
        return True
    except URLError as e:
        print(f"Failed to download dataset: {e}")
        return False

def load_data():
    """Load data from local file or download if needed"""
    if os.path.exists(LOCAL_DATA_PATH):
        return pd.read_csv(LOCAL_DATA_PATH)
    
    print("Dataset not found locally, attempting to download...")
    if download_dataset():
        return pd.read_csv(LOCAL_DATA_PATH)
    else:
        raise Exception("Could not load dataset - check internet connection and URL")

def train_model():
    try:
        # Load and preprocess data
        df = load_data()
        print("Available columns in dataset:", df.columns.tolist())
        
        # Verify required columns exist
        required_columns = ['timestamp', 'avg_temperature_C', 'rainfall_mm', 
                          'humidity_percent', 'soil_moisture_percent', 'cocoa_yield_kg']
        missing_cols = [col for col in required_columns if col not in df.columns]
        if missing_cols:
            raise ValueError(f"Missing required columns: {missing_cols}")
        
        # Convert timestamp
        df['timestamp'] = pd.to_datetime(df['timestamp'], errors='coerce')
        df = df.dropna(subset=['timestamp'])
        df['year'] = df['timestamp'].dt.year
        df['month'] = df['timestamp'].dt.month
        df['day'] = df['timestamp'].dt.day
        
        # Features and target
        features = ['avg_temperature_C', 'rainfall_mm', 'humidity_percent', 
                   'soil_moisture_percent', 'year', 'month']
        X = df[features]
        y = df['cocoa_yield_kg']
        
        # Train-test split
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
        
        # Train model
        model = RandomForestRegressor(n_estimators=100, random_state=42)
        model.fit(X_train, y_train)
        
        # Save model
        joblib.dump(model, MODEL_PATH)
        print(f"Model trained successfully using target column: 'cocoa_yield_kg'")
        
        return model
    
    except Exception as e:
        print(f"Error during model training: {str(e)}")
        raise

# Initialize model
try:
    if os.path.exists(MODEL_PATH):
        model = joblib.load(MODEL_PATH)
    else:
        model = train_model()
except Exception as e:
    print(f"Failed to initialize model: {e}")
    model = None

@app.route('/api/predict', methods=['POST'])
def predict():
    if model is None:
        return jsonify({'error': 'Model not available', 'status': 'error'}), 500
    
    if not request.is_json:
        return jsonify({'error': 'Request must be JSON', 'status': 'error'}), 400
    
    data = request.get_json()
    if not data:
        return jsonify({'error': 'No data provided', 'status': 'error'}), 400
    
    try:
        # Validate input data
        required_fields = ['temperature', 'rainfall', 'humidity', 'soil_moisture', 'year', 'month']
        missing_fields = [field for field in required_fields if field not in data]
        if missing_fields:
            return jsonify({
                'error': f'Missing required fields: {missing_fields}',
                'status': 'error'
            }), 400
        
        # Prepare input data
        input_data = pd.DataFrame([{
            'avg_temperature_C': float(data['temperature']),
            'rainfall_mm': float(data['rainfall']),
            'humidity_percent': float(data['humidity']),
            'soil_moisture_percent': float(data['soil_moisture']),
            'year': int(data['year']),
            'month': int(data['month'])
        }])
        
        # Make prediction
        prediction = model.predict(input_data)[0]
        
        # Generate visualization
        try:
            generate_plots(input_data, prediction)
        except Exception as e:
            print(f"Warning: Could not generate plots: {e}")
        
        return jsonify({
            'prediction': float(prediction),
            'status': 'success',
            'units': 'kg/ha'
        })
    
    except ValueError as e:
        return jsonify({'error': f'Invalid input data: {str(e)}', 'status': 'error'}), 400
    except Exception as e:
        return jsonify({'error': str(e), 'status': 'error'}), 500

def generate_plots(input_data, prediction):
    """Generate visualization plots"""
    try:
        # Create static directory if it doesn't exist
        os.makedirs('static', exist_ok=True)
        
        # Feature importance plot
        if hasattr(model, 'feature_importances_'):
            plt.figure(figsize=(10, 6))
            feature_imp = pd.Series(model.feature_importances_, 
                                  index=model.feature_names_in_).sort_values(ascending=False)
            sns.barplot(x=feature_imp, y=feature_imp.index)
            plt.title("Feature Importance")
            plt.tight_layout()
            plt.savefig('static/feature_importance.png')
            plt.close()
        
        # Prediction plot
        plt.figure(figsize=(8, 6))
        plt.bar(['Predicted'], [prediction], color='blue')
        plt.ylabel('Cocoa Yield (kg/ha)')
        plt.title('Predicted Cocoa Yield')
        plt.tight_layout()
        plt.savefig('static/prediction.png')
        plt.close()
    except Exception as e:
        print(f"Error generating plots: {e}")
        raise

@app.route('/api/visualizations', methods=['GET'])
def get_visualizations():
    """Return paths to generated visualizations"""
    try:
        return jsonify({
            'feature_importance': '/static/feature_importance.png' if os.path.exists('static/feature_importance.png') else None,
            'prediction': '/static/prediction.png' if os.path.exists('static/prediction.png') else None
        })
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/')
def health_check():
    """Endpoint to check if server is running"""
    return jsonify({'status': 'ok', 'message': 'Cocoa prediction server is running'})

if __name__ == '__main__':
    os.makedirs('static', exist_ok=True)
    app.run(debug=True, port=5000, host='0.0.0.0')