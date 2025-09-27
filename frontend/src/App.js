import React, { useState, useEffect } from 'react';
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
  const [serverStatus, setServerStatus] = useState('checking');
  const [visualizations, setVisualizations] = useState({
    featureImportance: '',
    predictionChart: ''
  });

  // Check if backend server is running
  useEffect(() => {
    const checkServer = async () => {
      try {
        const response = await fetch('http://localhost:5000/');
        if (response.ok) {
          setServerStatus('online');
        } else {
          setServerStatus('offline');
        }
      } catch (err) {
        setServerStatus('offline');
      }
    };
    checkServer();
  }, []);

  const handleChange = (e) => {
    const { name, value } = e.target;
    setFormData(prev => ({
      ...prev,
      [name]: value
    }));
  };

  const handleSubmit = async (e) => {
    e.preventDefault();
    
    if (serverStatus !== 'online') {
      setError('Backend server is not available. Please start the Flask server.');
      return;
    }

    setLoading(true);
    setError('');
    
    try {
      // First make the prediction request
      const predictionResponse = await fetch('http://localhost:5000/api/predict', {
        method: 'POST',
        headers: {
          'Content-Type': 'application/json',
        },
        body: JSON.stringify(formData)
      });

      if (!predictionResponse.ok) {
        const errorData = await predictionResponse.json();
        throw new Error(errorData.error || 'Prediction failed');
      }

      const predictionData = await predictionResponse.json();
      
      if (predictionData.status === 'error') {
        throw new Error(predictionData.error);
      }
      
      setPrediction(predictionData.prediction);
      
      // Then get the visualizations
      const vizResponse = await fetch('http://localhost:5000/api/visualizations');
      if (!vizResponse.ok) {
        throw new Error('Failed to load visualizations');
      }
      
      const vizData = await vizResponse.json();
      setVisualizations({
        featureImportance: vizData.feature_importance ? 
          `http://localhost:5000${vizData.feature_importance}` : '',
        predictionChart: vizData.prediction ? 
          `http://localhost:5000${vizData.prediction}` : ''
      });
      
    } catch (err) {
      setError(err.message);
      console.error('API Error:', err);
    } finally {
      setLoading(false);
    }
  };

  return (
    <div className="App">
      <header className="header">
        <h1>Cocoa Yield Prediction System</h1>
        <p>Predicting climate change impact on cocoa production</p>
        <div className={`server-status ${serverStatus}`}>
          Backend Status: {serverStatus === 'online' ? 'Online' : 'Offline'}
        </div>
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
                min="10"
                max="40"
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
                min="0"
                max="500"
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
            
            <button 
              type="submit" 
              disabled={loading || serverStatus !== 'online'}
            >
              {loading ? 'Predicting...' : 'Predict Yield'}
            </button>
          </form>
          
          {error && <div className="error">{error}</div>}
        </div>
        
        {prediction !== null && (
          <div className="results-section">
            <h2>Prediction Results</h2>
            <div className="prediction-card">
              <h3>Estimated Cocoa Yield</h3>
              <p className="prediction-value">
                {prediction.toFixed(2)} kg/ha
              </p>
            </div>
            
            <div className="visualizations">
              <h3>Analysis</h3>
              
              <div className="viz-row">
                {visualizations.featureImportance && (
                  <div className="viz-card">
                    <h4>Feature Importance</h4>
                    <img 
                      src={visualizations.featureImportance} 
                      alt="Feature importance"
                      onError={(e) => e.target.style.display = 'none'}
                    />
                  </div>
                )}
                
                {visualizations.predictionChart && (
                  <div className="viz-card">
                    <h4>Prediction Visualization</h4>
                    <img 
                      src={visualizations.predictionChart} 
                      alt="Prediction chart" 
                      onError={(e) => e.target.style.display = 'none'}
                    />
                  </div>
                )}
              </div>
            </div>
          </div>
        )}
      </div>
    </div>
  );
}

export default App;