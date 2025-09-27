 the structured overview of the full-stack Cocoa Yield Prediction System

 cocoa-yield-prediction/
├── backend/                  # Python/Flask server
│   ├── app.py                # Main Flask application
│   ├── cocoa_model.pkl       # Trained ML model (generated)
│   ├── cocoa_data.csv        # Dataset (climate + yield data)
│   ├── static/               # Generated visualizations
│   │   ├── feature_importance.png
│   │   └── prediction.png
│   └── requirements.txt      # Python dependencies
│
├── frontend/                 # React.js application
│   ├── public/
│   │   └── index.html        # Base HTML
│   ├── src/
│   │   ├── App.js           # Main React component
│   │   ├── App.css          # Styling
│   │   └── index.js         # React entry point
│   └── package.json         # Frontend dependencies
│
└── README.md                # Project documentation












# Full-Stack Climate Impact on Cocoa Production Prediction System

Here's a complete implementation with Python/Flask for the backend and React.js for the frontend.

## Backend (Python/Flask)

### 1. Set up the backend server

```python
# app.py
from flask import Flask, request, jsonify
import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
import joblib
import os
from datetime import datetime
import matplotlib.pyplot as plt
import seaborn as sns

app = Flask(__name__)

# Load or train model
MODEL_PATH = "cocoa_model.pkl"
DATA_PATH = "cocoa_data.csv"

def train_model():
    # Load and preprocess data
    df = pd.read_csv(DATA_PATH)
    
    # Convert timestamp and extract features
    df['timestamp'] = pd.to_datetime(df['timestamp'])
    df['year'] = df['timestamp'].dt.year
    df['month'] = df['timestamp'].dt.month
    df['day'] = df['timestamp'].dt.day
    
    # Features and target
    features = ['avg_temperature_C', 'rainfall_mm', 'humidity_percent', 
                'soil_moisture_percent', 'year', 'month']
    X = df[features]
    y = df['cocoa_yield']  # Assuming this column exists
    
    # Train-test split
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    # Train model
    model = RandomForestRegressor(n_estimators=100, random_state=42)
    model.fit(X_train, y_train)
    
    # Save model
    joblib.dump(model, MODEL_PATH)
    
    return model

# Initialize model
if os.path.exists(MODEL_PATH):
    model = joblib.load(MODEL_PATH)
else:
    model = train_model()

@app.route('/api/predict', methods=['POST'])
def predict():
    data = request.json
    try:
        # Prepare input data
        input_data = pd.DataFrame([{
            'avg_temperature_C': data['temperature'],
            'rainfall_mm': data['rainfall'],
            'humidity_percent': data['humidity'],
            'soil_moisture_percent': data['soil_moisture'],
            'year': data['year'],
            'month': data['month']
        }])
        
        # Make prediction
        prediction = model.predict(input_data)[0]
        
        # Generate visualization
        generate_plots(input_data, prediction)
        
        return jsonify({
            'prediction': float(prediction),
            'status': 'success'
        })
    except Exception as e:
        return jsonify({'error': str(e), 'status': 'error'})

def generate_plots(input_data, prediction):
    """Generate visualization plots"""
    # Feature importance plot
    feature_imp = pd.Series(model.feature_importances_, 
                          index=model.feature_names_in_).sort_values(ascending=False)
    
    plt.figure(figsize=(10, 6))
    sns.barplot(x=feature_imp, y=feature_imp.index)
    plt.title("Feature Importance")
    plt.tight_layout()
    plt.savefig('static/feature_importance.png')
    plt.close()
    
    # Prediction vs actual (simplified example)
    plt.figure(figsize=(8, 6))
    plt.bar(['Predicted'], [prediction], color='blue')
    plt.ylabel('Cocoa Yield (kg/ha)')
    plt.title('Predicted Cocoa Yield')
    plt.tight_layout()
    plt.savefig('static/prediction.png')
    plt.close()

@app.route('/api/visualizations', methods=['GET'])
def get_visualizations():
    """Return paths to generated visualizations"""
    return jsonify({
        'feature_importance': '/static/feature_importance.png',
        'prediction': '/static/prediction.png'
    })

if __name__ == '__main__':
    app.run(debug=True, port=5000)
```

### 2. Frontend (React.js)

```jsx
// src/App.js
import React, { useState } from 'react';
import './App.css';

function App() {
  const [formData, setFormData] = useState({
    temperature: '',
    rainfall: '',
    humidity: '',
    soil_moisture: '',
    year: new Date().getFullYear(),
    month: new Date().getMonth() + 1
  });
  const [prediction, setPrediction] = useState(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState('');
  const [visualizations, setVisualizations] = useState({
    featureImportance: '',
    predictionChart: ''
  });

  const handleChange = (e) => {
    const { name, value } = e.target;
    setFormData(prev => ({
      ...prev,
      [name]: value
    }));
  };

  const handleSubmit = async (e) => {
    e.preventDefault();
    setLoading(true);
    setError('');
    
    try {
      // Send prediction request
      const response = await fetch('http://localhost:5000/api/predict', {
        method: 'POST',
        headers: {
          'Content-Type': 'application/json',
        },
        body: JSON.stringify(formData)
      });
      
      const data = await response.json();
      
      if (data.status === 'error') {
        throw new Error(data.error);
      }
      
      setPrediction(data.prediction);
      
      // Get visualizations
      const vizResponse = await fetch('http://localhost:5000/api/visualizations');
      const vizData = await vizResponse.json();
      setVisualizations({
        featureImportance: `http://localhost:5000${vizData.feature_importance}`,
        predictionChart: `http://localhost:5000${vizData.prediction}`
      });
      
    } catch (err) {
      setError(err.message);
    } finally {
      setLoading(false);
    }
  };

  return (
    <div className="App">
      <header className="header">
        <h1>Cocoa Yield Prediction System</h1>
        <p>Predicting climate change impact on cocoa production in Akamkpa LGA</p>
      </header>
      
      <div className="container">
        <div className="form-section">
          <h2>Enter Climate Data</h2>
          <form onSubmit={handleSubmit}>
            <div className="form-group">
              <label>Temperature (°C)</label>
              <input
                type="number"
                name="temperature"
                value={formData.temperature}
                onChange={handleChange}
                required
                step="0.1"
              />
            </div>
            
            <div className="form-group">
              <label>Rainfall (mm)</label>
              <input
                type="number"
                name="rainfall"
                value={formData.rainfall}
                onChange={handleChange}
                required
                step="0.1"
              />
            </div>
            
            <div className="form-group">
              <label>Humidity (%)</label>
              <input
                type="number"
                name="humidity"
                value={formData.humidity}
                onChange={handleChange}
                required
                min="0"
                max="100"
              />
            </div>
            
            <div className="form-group">
              <label>Soil Moisture (%)</label>
              <input
                type="number"
                name="soil_moisture"
                value={formData.soil_moisture}
                onChange={handleChange}
                required
                min="0"
                max="100"
              />
            </div>
            
            <div className="form-group">
              <label>Year</label>
              <input
                type="number"
                name="year"
                value={formData.year}
                onChange={handleChange}
                required
                min="2000"
                max="2050"
              />
            </div>
            
            <div className="form-group">
              <label>Month</label>
              <input
                type="number"
                name="month"
                value={formData.month}
                onChange={handleChange}
                required
                min="1"
                max="12"
              />
            </div>
            
            <button type="submit" disabled={loading}>
              {loading ? 'Predicting...' : 'Predict Yield'}
            </button>
          </form>
          
          {error && <div className="error">{error}</div>}
        </div>
        
        {prediction && (
          <div className="results-section">
            <h2>Prediction Results</h2>
            <div className="prediction-card">
              <h3>Estimated Cocoa Yield</h3>
              <p className="prediction-value">{prediction.toFixed(2)} kg/ha</p>
            </div>
            
            <div className="visualizations">
              <h3>Analysis</h3>
              
              <div className="viz-row">
                <div className="viz-card">
                  <h4>Feature Importance</h4>
                  {visualizations.featureImportance && (
                    <img 
                      src={visualizations.featureImportance} 
                      alt="Feature importance" 
                    />
                  )}
                </div>
                
                <div className="viz-card">
                  <h4>Prediction Visualization</h4>
                  {visualizations.predictionChart && (
                    <img 
                      src={visualizations.predictionChart} 
                      alt="Prediction chart" 
                    />
                  )}
                </div>
              </div>
            </div>
          </div>
        )}
      </div>
    </div>
  );
}

export default App;
```

### 3. CSS Styling (App.css)

```css
/* src/App.css */
body {
  font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif;
  margin: 0;
  padding: 0;
  background-color: #f5f5f5;
  color: #333;
}

.App {
  max-width: 1200px;
  margin: 0 auto;
  padding: 20px;
}

.header {
  text-align: center;
  margin-bottom: 40px;
  padding: 20px;
  background-color: #2c3e50;
  color: white;
  border-radius: 8px;
}

.header h1 {
  margin: 0;
  font-size: 2.2rem;
}

.header p {
  margin: 10px 0 0;
  font-size: 1.1rem;
  opacity: 0.9;
}

.container {
  display: flex;
  gap: 30px;
}

.form-section {
  flex: 1;
  background: white;
  padding: 25px;
  border-radius: 8px;
  box-shadow: 0 2px 10px rgba(0,0,0,0.1);
}

.form-section h2 {
  margin-top: 0;
  color: #2c3e50;
}

.form-group {
  margin-bottom: 20px;
}

.form-group label {
  display: block;
  margin-bottom: 8px;
  font-weight: 600;
}

.form-group input {
  width: 100%;
  padding: 10px;
  border: 1px solid #ddd;
  border-radius: 4px;
  font-size: 16px;
}

button {
  background-color: #27ae60;
  color: white;
  border: none;
  padding: 12px 20px;
  font-size: 16px;
  border-radius: 4px;
  cursor: pointer;
  transition: background-color 0.3s;
}

button:hover {
  background-color: #219653;
}

button:disabled {
  background-color: #95a5a6;
  cursor: not-allowed;
}

.error {
  color: #e74c3c;
  margin-top: 20px;
  padding: 10px;
  background-color: #fadbd8;
  border-radius: 4px;
}

.results-section {
  flex: 1;
}

.prediction-card {
  background: white;
  padding: 25px;
  border-radius: 8px;
  box-shadow: 0 2px 10px rgba(0,0,0,0.1);
  margin-bottom: 30px;
  text-align: center;
}

.prediction-card h3 {
  margin-top: 0;
  color: #2c3e50;
}

.prediction-value {
  font-size: 2.5rem;
  font-weight: bold;
  color: #27ae60;
  margin: 15px 0;
}

.visualizations {
  background: white;
  padding: 25px;
  border-radius: 8px;
  box-shadow: 0 2px 10px rgba(0,0,0,0.1);
}

.visualizations h3 {
  margin-top: 0;
  color: #2c3e50;
}

.viz-row {
  display: flex;
  gap: 20px;
  margin-top: 20px;
}

.viz-card {
  flex: 1;
}

.viz-card h4 {
  margin-top: 0;
  color: #34495e;
}

.viz-card img {
  width: 100%;
  border-radius: 4px;
  border: 1px solid #eee;
}
```

## System Architecture

```
Cocoa Prediction System
│
├── Backend (Python/Flask)
│   ├── Machine Learning Model (Random Forest)
│   ├── REST API Endpoints
│   ├── Data Processing
│   └── Visualization Generation
│
├── Frontend (React.js)
│   ├── User Input Form
│   ├── Prediction Display
│   └── Visualization Renderer
│
└── Data Flow
    └── User Input → API → Model → Predictions → Visualizations → Frontend Display
```

## Setup Instructions

1. **Backend Setup**:
   ```bash
   pip install flask pandas scikit-learn matplotlib seaborn joblib
   python app.py
   ```

2. **Frontend Setup**:
   ```bash
   npx create-react-app cocoa-frontend
   cd cocoa-frontend
   npm install
   # Replace src/App.js and src/App.css with the code above
   npm start
   ```

3. **Prepare Data**:
   - Create a `cocoa_data.csv` file with your dataset
   - Ensure it has the required columns including 'cocoa_yield'

## Features

1. **Interactive Prediction**:
   - Users input climate parameters
   - System returns yield prediction in kg/ha

2. **Visual Analytics**:
   - Feature importance plots
   - Prediction visualization
   - Dynamic chart generation

3. **Responsive Design**:
   - Works on desktop and mobile devices
   - Clean, modern interface

This full-stack implementation provides a complete solution for your climate impact prediction system, ready for integration into your project report."# Cocoa-Prediction-System-app" 
