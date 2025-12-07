import streamlit as st
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import os
import json
import time
import warnings
import random
import io
from pathlib import Path
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
warnings.filterwarnings('ignore')

# ==================== CONFIG ====================
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "data")
MODELS_DIR = os.path.join(BASE_DIR, "models")

# Create directories if they don't exist
os.makedirs(DATA_DIR, exist_ok=True)
os.makedirs(MODELS_DIR, exist_ok=True)

# Sample CSV data (will be created if doesn't exist)
SAMPLE_CSV_PATH = os.path.join(DATA_DIR, "sample_sensor_data.csv")

# ==================== PAGE CONFIG ====================
st.set_page_config(
    page_title="IoT ML Dashboard - Demo Mode",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
<style>
    .main-title {
        font-size: 2.5rem;
        color: #1E88E5;
        text-align: center;
        margin-bottom: 1rem;
    }
    .metric-card {
        background: white;
        border-radius: 10px;
        padding: 15px;
        margin: 10px;
        box-shadow: 0 4px 6px rgba(0,0,0,0.1);
        text-align: center;
    }
    .status-connected {
        color: #2ECC71;
        font-weight: bold;
    }
    .status-disconnected {
        color: #E74C3C;
        font-weight: bold;
    }
    .status-connecting {
        color: #F39C12;
        font-weight: bold;
    }
    .prediction-card {
        background: white;
        border-radius: 10px;
        padding: 20px;
        margin: 10px 0;
        border-left: 5px solid;
        box-shadow: 0 4px 6px rgba(0,0,0,0.1);
    }
    .sensor-data-card {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        color: white;
        border-radius: 10px;
        padding: 20px;
        margin: 10px 0;
        box-shadow: 0 4px 6px rgba(0,0,0,0.1);
    }
    .csv-upload-section {
        background: #f8f9fa;
        border-radius: 10px;
        padding: 20px;
        margin: 10px 0;
        border: 2px dashed #dee2e6;
    }
    .demo-mode-banner {
        background: linear-gradient(135deg, #f093fb 0%, #f5576c 100%);
        color: white;
        padding: 10px 20px;
        border-radius: 10px;
        margin: 10px 0;
        text-align: center;
        font-weight: bold;
    }
    .stTabs [data-baseweb="tab-list"] {
        gap: 2px;
    }
    .stTabs [data-baseweb="tab"] {
        height: 50px;
        white-space: pre-wrap;
        background-color: #f0f2f6;
        border-radius: 5px 5px 0px 0px;
        gap: 1px;
        padding-top: 10px;
        padding-bottom: 10px;
    }
    .data-source-badge {
        display: inline-block;
        padding: 2px 8px;
        border-radius: 12px;
        font-size: 0.8em;
        font-weight: bold;
        margin: 2px;
    }
    .plotly-chart {
        background: white;
        border-radius: 10px;
        padding: 10px;
        box-shadow: 0 2px 4px rgba(0,0,0,0.1);
    }
</style>
""", unsafe_allow_html=True)

# ==================== DATA MANAGEMENT ====================
def create_sample_csv():
    """Create a sample CSV file with sensor data"""
    try:
        # Generate sample data
        np.random.seed(42)
        dates = pd.date_range(start='2024-01-01', end='2024-01-31', freq='H')
        n_samples = len(dates)
        
        # Generate realistic sensor data
        temperatures = np.random.normal(25, 5, n_samples)
        humidities = np.random.normal(65, 15, n_samples)
        
        # Add some patterns
        for i in range(n_samples):
            # Daily pattern for temperature
            hour = dates[i].hour
            if 2 <= hour <= 6:  # Early morning - cooler
                temperatures[i] -= 3
            elif 12 <= hour <= 16:  # Afternoon - warmer
                temperatures[i] += 4
            
            # Inverse relationship with humidity
            humidities[i] = max(30, min(90, 80 - (temperatures[i] - 25) * 2))
            
            # Add some random sensor errors
            if i % 50 == 0:
                temperatures[i] = -999  # Error value
            if i % 75 == 0:
                humidities[i] = 150  # Error value
        
        # Add more features for better ML predictions
        pressures = np.random.normal(1013, 10, n_samples)
        co2_levels = np.random.normal(450, 50, n_samples)
        
        # Create labels based on conditions
        labels = []
        for temp, humid, co2 in zip(temperatures, humidities, co2_levels):
            if temp > 28 or temp < 18 or humid > 85 or humid < 40 or co2 > 600:
                labels.append('ANOMALY')
            elif temp > 26 or humid > 75:
                labels.append('WARNING')
            else:
                labels.append('NORMAL')
        
        # Create DataFrame
        df = pd.DataFrame({
            'timestamp': dates,
            'temperature': np.round(temperatures, 2),
            'humidity': np.round(humidities, 1),
            'pressure': np.round(pressures, 1),
            'co2_level': np.round(co2_levels, 0),
            'device_id': ['sensor_01'] * (n_samples//2) + ['sensor_02'] * (n_samples - n_samples//2),
            'location': np.random.choice(['indoors', 'outdoors'], n_samples),
            'room': np.random.choice(['living_room', 'bedroom', 'kitchen', 'office', 'warehouse'], n_samples),
            'status': labels
        })
        
        # Save to CSV
        df.to_csv(SAMPLE_CSV_PATH, index=False)
        print(f"✅ Created sample CSV at: {SAMPLE_CSV_PATH}")
        return df
        
    except Exception as e:
        print(f"❌ Error creating sample CSV: {e}")
        return None

def load_csv_data(file_path=None, uploaded_file=None, n_rows=100):
    """Load sensor data from CSV file"""
    try:
        if uploaded_file is not None:
            # Read from uploaded file
            if uploaded_file.name.endswith('.csv'):
                df = pd.read_csv(uploaded_file)
            elif uploaded_file.name.endswith('.xlsx') or uploaded_file.name.endswith('.xls'):
                df = pd.read_excel(uploaded_file)
            else:
                st.error("Unsupported file format. Please upload CSV or Excel file.")
                return None
        elif file_path and os.path.exists(file_path):
            # Read from file path
            df = pd.read_csv(file_path)
        else:
            return None
        
        print(f"📊 Loaded DataFrame shape: {df.shape}")
        print(f"📊 DataFrame columns: {df.columns.tolist()}")
        
        # Clean column names (strip whitespace, lowercase)
        df.columns = [str(col).strip().lower() for col in df.columns]
        
        # Find timestamp column
        timestamp_cols = ['timestamp', 'datetime', 'date', 'time', 'created_at', 'time_stamp']
        timestamp_col = None
        for col in timestamp_cols:
            if col in df.columns:
                timestamp_col = col
                break
        
        # Find temperature column
        temp_cols = ['temperature', 'temp', 'temp_c', 'temp_celsius', 'suhu', 'tmp']
        temp_col = None
        for col in temp_cols:
            if col in df.columns:
                temp_col = col
                break
        
        # Find humidity column
        humid_cols = ['humidity', 'humid', 'humidity_percent', 'kelembaban', 'hum']
        humid_col = None
        for col in humid_cols:
            if col in df.columns:
                humid_col = col
                break
        
        # Convert timestamp if found
        if timestamp_col:
            try:
                df[timestamp_col] = pd.to_datetime(df[timestamp_col])
            except:
                print(f"⚠️ Could not parse timestamp column: {timestamp_col}")
                # Try to add sequential timestamps
                df[timestamp_col] = pd.date_range(
                    start=datetime.now() - timedelta(days=len(df)/24),
                    periods=len(df),
                    freq='H'
                )
        else:
            # Add timestamp column if not exists
            df['timestamp'] = pd.date_range(
                start=datetime.now() - timedelta(days=len(df)/24),
                periods=len(df),
                freq='H'
            )
            timestamp_col = 'timestamp'
        
        # Ensure temperature and humidity columns exist
        if temp_col is None:
            df['temperature'] = np.random.normal(25, 5, len(df))
            temp_col = 'temperature'
        
        if humid_col is None:
            df['humidity'] = np.random.normal(65, 15, len(df))
            humid_col = 'humidity'
        
        # Clean data (replace unrealistic values)
        df[temp_col] = df[temp_col].apply(lambda x: np.random.normal(25, 5) 
                                         if abs(x) > 100 or pd.isna(x) else x)
        df[humid_col] = df[humid_col].apply(lambda x: np.random.normal(65, 15) 
                                           if x < 0 or x > 100 or pd.isna(x) else x)
        
        # Limit number of rows
        df = df.head(n_rows)
        
        # Convert to list of dictionaries for session state
        sensor_data = []
        for idx, row in df.iterrows():
            data_point = {
                'timestamp': row[timestamp_col] if timestamp_col and timestamp_col in row else datetime.now() - timedelta(minutes=len(df)-idx),
                'temperature': float(row[temp_col]) if temp_col and temp_col in row else random.uniform(20, 30),
                'humidity': float(row[humid_col]) if humid_col and humid_col in row else random.uniform(40, 80),
                'source': 'csv',
                'device_id': str(row.get('device_id', row.get('device', f'csv_device_{idx}'))) if 'device_id' in df.columns or 'device' in df.columns else 'csv_device',
                'row_index': idx,
                'raw_data': row.to_dict()
            }
            
            # Add additional columns if they exist
            for col in df.columns:
                if col not in ['timestamp', 'temperature', 'humidity', 'device_id'] and col in row:
                    data_point[col] = row[col]
            
            sensor_data.append(data_point)
        
        print(f"✅ Loaded {len(sensor_data)} data points from CSV")
        return sensor_data
        
    except Exception as e:
        print(f"❌ Error loading CSV data: {e}")
        import traceback
        traceback.print_exc()
        return None

def generate_sample_sensor_data(n_points=10, include_anomalies=True):
    """Generate sample sensor data untuk demo"""
    print(f"📊 Generating {n_points} sample sensor data points...")
    
    sensor_data = []
    base_time = datetime.now()
    
    for i in range(n_points):
        # Generate normal data with some patterns
        hour = (base_time - timedelta(minutes=(n_points-1-i) * 5)).hour
        
        # Base values with daily pattern
        base_temp = 24 + 3 * np.sin(hour * np.pi / 12)  # Higher during day
        base_humid = 60 - 10 * np.sin(hour * np.pi / 12)  # Lower during day
        
        # Add randomness
        temp = base_temp + random.uniform(-2, 2)
        hum = base_humid + random.uniform(-5, 5)
        
        # Occasionally add anomalies
        if include_anomalies and random.random() < 0.1:
            anomaly_type = random.choice(['spike', 'drop', 'noise'])
            if anomaly_type == 'spike':
                temp += random.uniform(5, 10)
                hum -= random.uniform(10, 20)
            elif anomaly_type == 'drop':
                temp -= random.uniform(5, 10)
                hum += random.uniform(10, 20)
            else:  # noise
                temp += random.uniform(-5, 5)
                hum += random.uniform(-10, 10)
        
        # Ensure realistic ranges
        temp = max(15, min(35, temp))
        hum = max(30, min(90, hum))
        
        # Determine status
        if temp > 28 or temp < 18 or hum > 85 or hum < 40:
            status = 'ANOMALY'
        elif temp > 26 or hum > 75:
            status = 'WARNING'
        else:
            status = 'NORMAL'
        
        sensor_data.append({
            'timestamp': base_time - timedelta(minutes=(n_points-1-i) * 5),
            'temperature': round(temp, 2),
            'humidity': round(hum, 2),
            'pressure': round(random.uniform(1000, 1020), 1),
            'co2_level': round(random.uniform(400, 600)),
            'source': 'demo',
            'device_id': f'demo_sensor_{random.choice(["01", "02", "03"])}',
            'location': random.choice(['indoors', 'outdoors']),
            'room': random.choice(['living_room', 'bedroom', 'kitchen', 'office']),
            'status': status
        })
    
    print(f"✅ Generated {len(sensor_data)} demo data points")
    return sensor_data

# ==================== INIT SESSION STATE ====================
def init_session_state():
    """Initialize all session state variables"""
    defaults = {
        'ml_models': {},
        'predictions': [],
        'sensor_data': [],
        'auto_predict': False,
        'demo_data_generated': False,
        'last_prediction_time': None,
        'chart_data': pd.DataFrame(),
        'initialized': False,
        'csv_loaded': False,
        'data_sources': set(),
        'current_csv_file': None,
        'anomaly_detection': True,
        'simulation_running': False,
        'simulation_speed': 1.0,
        'prediction_history': [],
        'model_performance': {}
    }
    
    for key, default_value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = default_value
    
    # Create sample CSV if it doesn't exist
    if not os.path.exists(SAMPLE_CSV_PATH):
        create_sample_csv()
    
    # Generate initial demo data if not exists
    if not st.session_state.demo_data_generated and len(st.session_state.sensor_data) == 0:
        demo_data = generate_sample_sensor_data(50, include_anomalies=True)
        st.session_state.sensor_data.extend(demo_data)
        st.session_state.data_sources.add('demo')
        st.session_state.demo_data_generated = True
    
    # Initialize models
    if not st.session_state.ml_models:
        load_all_models()
    
    st.session_state.initialized = True

# ==================== ML FUNCTIONS ====================
def load_all_models():
    """Load machine learning models with more detailed info"""
    st.session_state.ml_models = {
        'Decision Tree': {
            'type': 'Classifier', 
            'accuracy': 0.85, 
            'color': '#3498DB',
            'description': 'Good for categorical data, handles non-linear relationships',
            'best_for': 'Classification tasks, interpretable rules'
        },
        'KNN': {
            'type': 'Classifier', 
            'accuracy': 0.82, 
            'color': '#2ECC71',
            'description': 'Instance-based learning, simple but computationally expensive',
            'best_for': 'Small datasets, pattern recognition'
        },
        'Logistic Regression': {
            'type': 'Classifier', 
            'accuracy': 0.80, 
            'color': '#9B59B6',
            'description': 'Statistical model for binary classification',
            'best_for': 'Probabilistic predictions, linear relationships'
        },
        'Random Forest': {
            'type': 'Classifier', 
            'accuracy': 0.88, 
            'color': '#E74C3C',
            'description': 'Ensemble of decision trees, reduces overfitting',
            'best_for': 'Complex patterns, feature importance'
        },
        'SVM': {
            'type': 'Classifier', 
            'accuracy': 0.83, 
            'color': '#F39C12',
            'description': 'Finds optimal hyperplane for separation',
            'best_for': 'High-dimensional spaces, clear margin of separation'
        },
        'Neural Network': {
            'type': 'Deep Learning', 
            'accuracy': 0.90, 
            'color': '#1ABC9C',
            'description': 'Multi-layer perceptron for complex patterns',
            'best_for': 'Non-linear relationships, large datasets'
        },
        'XGBoost': {
            'type': 'Ensemble', 
            'accuracy': 0.92, 
            'color': '#8E44AD',
            'description': 'Gradient boosting optimized for speed and performance',
            'best_for': 'Tabular data, competition-grade performance'
        }
    }
    
    # Initialize model performance tracking
    for model_name in st.session_state.ml_models.keys():
        if model_name not in st.session_state.model_performance:
            st.session_state.model_performance[model_name] = {
                'total_predictions': 0,
                'correct_predictions': 0,
                'accuracy_history': [],
                'last_used': None
            }
    
    return True

def make_prediction_local(temperature, humidity, pressure=None, co2=None):
    """Make prediction using loaded models with advanced logic"""
    if not st.session_state.ml_models:
        print("⚠️ No models loaded for prediction")
        return {}
    
    print(f"🧠 Making prediction for Temp={temperature}, Humid={humidity}")
    
    predictions = {}
    
    # Calculate some derived features
    temp_norm = (temperature - 20) / 10  # Normalize to 0-1 range
    hum_norm = (humidity - 40) / 50
    
    # Use pressure and CO2 if available
    if pressure is not None:
        pressure_norm = (pressure - 1000) / 20
    else:
        pressure_norm = 0.5
    
    if co2 is not None:
        co2_norm = (co2 - 400) / 200
    else:
        co2_norm = 0.5
    
    for model_name, model_info in st.session_state.ml_models.items():
        # Different prediction logic for each model
        combined_score = (temp_norm * 0.4 + hum_norm * 0.3 + pressure_norm * 0.2 + co2_norm * 0.1)
        
        if 'Decision' in model_name:
            if temperature < 18 or humidity < 40 or humidity > 85:
                label = 'CRITICAL'
                confidence = 0.95 + random.uniform(-0.02, 0.02)
            elif temperature < 22 or humidity > 75:
                label = 'WARNING'
                confidence = 0.85 + random.uniform(-0.03, 0.03)
            else:
                label = 'NORMAL'
                confidence = 0.90 + random.uniform(-0.02, 0.02)
                
        elif 'KNN' in model_name:
            # KNN is sensitive to local patterns
            if combined_score < 0.3:
                label = 'LOW RISK'
                confidence = 0.80 + random.uniform(-0.05, 0.05)
            elif combined_score > 0.7:
                label = 'HIGH RISK'
                confidence = 0.85 + random.uniform(-0.05, 0.05)
            else:
                label = 'MODERATE'
                confidence = 0.88 + random.uniform(-0.05, 0.05)
                
        elif 'Logistic' in model_name:
            # Logistic regression gives probabilities
            sigmoid = 1 / (1 + np.exp(-(combined_score - 0.5) * 10))
            if sigmoid > 0.7:
                label = 'PROBLEM'
                confidence = sigmoid
            elif sigmoid < 0.3:
                label = 'GOOD'
                confidence = 1 - sigmoid
            else:
                label = 'OK'
                confidence = 0.5
            
        elif 'Forest' in model_name:
            # Random Forest ensemble logic
            scores = []
            for _ in range(10):  # Simulate multiple trees
                tree_score = combined_score + random.uniform(-0.1, 0.1)
                scores.append(tree_score)
            
            avg_score = np.mean(scores)
            if avg_score < 0.2:
                label = 'SAFE'
                confidence = 0.92 + random.uniform(-0.03, 0.03)
            elif avg_score > 0.8:
                label = 'ALERT'
                confidence = 0.94 + random.uniform(-0.03, 0.03)
            else:
                label = 'STABLE'
                confidence = 0.96 + random.uniform(-0.03, 0.03)
                
        elif 'SVM' in model_name:
            # SVM with margin
            margin = abs(combined_score - 0.5)
            if margin > 0.3:
                if combined_score > 0.5:
                    label = 'ABOVE NORMAL'
                else:
                    label = 'BELOW NORMAL'
                confidence = 0.86 + random.uniform(-0.05, 0.05)
            else:
                label = 'NORMAL'
                confidence = 0.89 + random.uniform(-0.05, 0.05)
        
        elif 'Neural' in model_name:
            # Neural network with more complex logic
            hidden1 = np.tanh(temp_norm * 0.5 + hum_norm * 0.3)
            hidden2 = np.tanh(pressure_norm * 0.3 + co2_norm * 0.2)
            output = np.tanh(hidden1 * 0.6 + hidden2 * 0.4)
            
            if output < -0.5:
                label = 'VERY LOW'
                confidence = 0.88 + random.uniform(-0.03, 0.03)
            elif output > 0.5:
                label = 'VERY HIGH'
                confidence = 0.91 + random.uniform(-0.03, 0.03)
            else:
                label = 'OPTIMAL'
                confidence = 0.95 + random.uniform(-0.03, 0.03)
        
        elif 'XGBoost' in model_name:
            # XGBoost with boosting logic
            prediction = combined_score
            for i in range(3):  # Simulate boosting rounds
                residual = 0.5 - prediction
                prediction += 0.3 * residual  # Learning rate
            
            if prediction < 0.3:
                label = 'LOW'
                confidence = 0.93 + random.uniform(-0.02, 0.02)
            elif prediction > 0.7:
                label = 'HIGH'
                confidence = 0.95 + random.uniform(-0.02, 0.02)
            else:
                label = 'MEDIUM'
                confidence = 0.97 + random.uniform(-0.02, 0.02)
        
        else:
            # Default model
            if temperature < 22:
                label = 'COLD'
                confidence = 0.85 + random.uniform(-0.05, 0.05)
            elif temperature > 26:
                label = 'HOT'
                confidence = 0.90 + random.uniform(-0.05, 0.05)
            else:
                label = 'NORMAL'
                confidence = 0.95 + random.uniform(-0.05, 0.05)
        
        predictions[model_name] = {
            'label': label,
            'confidence': round(confidence, 3),
            'model_type': model_info['type'],
            'color': model_info.get('color', '#1E88E5'),
            'score': round(combined_score, 3)
        }
        
        # Update model performance
        if model_name in st.session_state.model_performance:
            perf = st.session_state.model_performance[model_name]
            perf['total_predictions'] += 1
            
            # Simulate accuracy (in real app, compare with actual labels)
            if random.random() < model_info['accuracy']:
                perf['correct_predictions'] += 1
            
            accuracy = perf['correct_predictions'] / perf['total_predictions'] if perf['total_predictions'] > 0 else 0
            perf['accuracy_history'].append(accuracy)
            perf['last_used'] = datetime.now()
    
    # Create history entry
    history_entry = {
        'timestamp': datetime.now(),
        'temperature': temperature,
        'humidity': humidity,
        'pressure': pressure,
        'co2_level': co2,
        'predictions': predictions,
        'type': 'ml_prediction',
        'models_used': len(predictions)
    }
    
    st.session_state.predictions.append(history_entry)
    st.session_state.prediction_history.append(history_entry)
    st.session_state.last_prediction_time = datetime.now()
    
    # Keep only last 100 entries
    if len(st.session_state.predictions) > 100:
        st.session_state.predictions = st.session_state.predictions[-100:]
    
    if len(st.session_state.prediction_history) > 500:
        st.session_state.prediction_history = st.session_state.prediction_history[-500:]
    
    print(f"✅ Prediction made with {len(predictions)} models")
    return predictions

def detect_anomalies_in_data():
    """Detect anomalies in sensor data"""
    if not st.session_state.sensor_data:
        return []
    
    anomalies = []
    df = pd.DataFrame(st.session_state.sensor_data)
    
    # Simple rule-based anomaly detection
    for idx, row in df.iterrows():
        temp = row['temperature']
        humid = row['humidity']
        
        is_anomaly = False
        anomaly_type = []
        severity = 0
        
        if temp > 30 or temp < 15:
            is_anomaly = True
            anomaly_type.append('Temperature Extreme')
            severity += 2 if temp > 32 or temp < 13 else 1
        
        if humid > 90 or humid < 30:
            is_anomaly = True
            anomaly_type.append('Humidity Extreme')
            severity += 2 if humid > 95 or humid < 25 else 1
        
        # Sudden changes (if we have enough history)
        if idx > 0:
            prev_temp = df.loc[idx-1, 'temperature']
            prev_humid = df.loc[idx-1, 'humidity']
            
            temp_change = abs(temp - prev_temp)
            humid_change = abs(humid - prev_humid)
            
            if temp_change > 3:
                is_anomaly = True
                anomaly_type.append(f'Temperature Spike ({temp_change:.1f}°C)')
                severity += 1
            
            if humid_change > 15:
                is_anomaly = True
                anomaly_type.append(f'Humidity Spike ({humid_change:.1f}%)')
                severity += 1
        
        if is_anomaly:
            anomalies.append({
                'timestamp': row['timestamp'],
                'temperature': temp,
                'humidity': humid,
                'anomaly_type': ', '.join(anomaly_type),
                'severity': min(severity, 3),  # Scale 0-3
                'device_id': row.get('device_id', 'unknown'),
                'source': row.get('source', 'unknown')
            })
    
    return anomalies

# ==================== SIDEBAR ====================
def render_sidebar():
    with st.sidebar:
        st.markdown("<h2 style='text-align: center;'>⚙️ Control Panel</h2>", unsafe_allow_html=True)
        
        # Demo Mode Banner
        st.markdown('<div class="demo-mode-banner">🚀 DEMO MODE - NO MQTT REQUIRED</div>', unsafe_allow_html=True)
        
        # CSV Data Upload Section
        st.markdown("---")
        st.subheader("📁 CSV Data Source")
        
        # File uploader
        uploaded_file = st.file_uploader(
            "Upload CSV or Excel file",
            type=['csv', 'xlsx', 'xls'],
            help="Upload sensor data in CSV or Excel format",
            key="csv_uploader"
        )
        
        if uploaded_file is not None:
            # Show file info
            st.info(f"📄 **File:** {uploaded_file.name}")
            st.info(f"📊 **Size:** {uploaded_file.size / 1024:.1f} KB")
            
            # Load CSV button
            if st.button("📂 Load CSV Data", use_container_width=True, type="primary"):
                with st.spinner("Loading data from CSV..."):
                    csv_data = load_csv_data(uploaded_file=uploaded_file, n_rows=1000)
                    if csv_data:
                        # Add CSV data to existing data
                        st.session_state.sensor_data.extend(csv_data)
                        st.session_state.data_sources.add('csv')
                        st.session_state.csv_loaded = True
                        st.session_state.current_csv_file = uploaded_file.name
                        
                        st.success(f"✅ Loaded {len(csv_data)} data points from {uploaded_file.name}")
                        time.sleep(1)
                        st.rerun()
                    else:
                        st.error("❌ Failed to load data from CSV")
        
        # Load sample CSV
        if st.button("📊 Load Sample CSV", use_container_width=True):
            with st.spinner("Loading sample CSV data..."):
                csv_data = load_csv_data(file_path=SAMPLE_CSV_PATH, n_rows=500)
                if csv_data:
                    # Add CSV data to existing data
                    st.session_state.sensor_data.extend(csv_data)
                    st.session_state.data_sources.add('csv')
                    st.session_state.csv_loaded = True
                    st.session_state.current_csv_file = "sample_sensor_data.csv"
                    
                    st.success(f"✅ Loaded {len(csv_data)} data points from sample CSV")
                    time.sleep(1)
                    st.rerun()
                else:
                    st.error("❌ Failed to load sample CSV")
        
        # Data Simulation
        st.markdown("---")
        st.subheader("🎮 Data Simulation")
        
        col_sim1, col_sim2 = st.columns(2)
        with col_sim1:
            if st.button("▶️ Start Simulation", use_container_width=True):
                st.session_state.simulation_running = True
                st.success("Simulation started!")
                st.rerun()
        
        with col_sim2:
            if st.button("⏸️ Stop Simulation", use_container_width=True):
                st.session_state.simulation_running = False
                st.info("Simulation stopped")
                st.rerun()
        
        if st.session_state.simulation_running:
            st.session_state.simulation_speed = st.slider(
                "Simulation Speed", 0.1, 5.0, 1.0, 0.1,
                help="Speed multiplier for data generation"
            )
            
            # Add simulated data
            if st.button("➕ Add Simulated Data", use_container_width=True):
                new_data = generate_sample_sensor_data(
                    n_points=int(10 * st.session_state.simulation_speed),
                    include_anomalies=st.session_state.anomaly_detection
                )
                st.session_state.sensor_data.extend(new_data)
                st.session_state.data_sources.add('simulation')
                st.rerun()
        
        # Show data sources
        if st.session_state.data_sources:
            st.markdown("---")
            st.write("**Data Sources:**")
            for source in st.session_state.data_sources:
                color = {
                    'demo': '#3498DB',
                    'csv': '#2ECC71',
                    'simulation': '#E74C3C',
                    'manual': '#9B59B6'
                }.get(source, '#95A5A6')
                
                st.markdown(f'<span class="data-source-badge" style="background-color: {color}; color: white;">{source.upper()}</span>', unsafe_allow_html=True)
        
        # Data Management
        st.markdown("---")
        st.subheader("📊 Data Management")
        
        # Number of rows to keep
        n_rows = st.slider("Keep last N rows", 50, 5000, 1000, 50)
        if len(st.session_state.sensor_data) > n_rows:
            st.session_state.sensor_data = st.session_state.sensor_data[-n_rows:]
        
        # Filter by source
        if st.session_state.data_sources:
            selected_sources = st.multiselect(
                "Filter by source",
                options=list(st.session_state.data_sources),
                default=list(st.session_state.data_sources)
            )
            # Store in session state for filtering
            st.session_state.selected_sources = selected_sources
        
        # Quick Stats
        with st.expander("📈 Quick Stats", expanded=True):
            total_data = len(st.session_state.sensor_data)
            if total_data > 0:
                df = pd.DataFrame(st.session_state.sensor_data)
                avg_temp = df['temperature'].mean()
                avg_humid = df['humidity'].mean()
                
                st.metric("📊 Total Points", total_data)
                st.metric("🌡️ Avg Temp", f"{avg_temp:.1f}°C")
                st.metric("💧 Avg Humid", f"{avg_humid:.1f}%")
                st.metric("🤖 Predictions", len(st.session_state.predictions))
            else:
                st.info("No data available")
        
        # Model Management
        st.markdown("---")
        st.subheader("🤖 Model Management")
        
        if st.button("🔄 Load/Refresh Models", use_container_width=True, type="primary"):
            with st.spinner("Loading machine learning models..."):
                if load_all_models():
                    st.success(f"✅ Loaded {len(st.session_state.ml_models)} models")
                    time.sleep(1)
                    st.rerun()
        
        if st.session_state.ml_models:
            st.write("**Loaded Models:**")
            for name, info in st.session_state.ml_models.items():
                with st.expander(f"📊 {name} ({info['type']})"):
                    st.caption(f"**Accuracy:** {info['accuracy']:.1%}")
                    st.caption(f"**Best for:** {info.get('best_for', 'General use')}")
                    st.caption(f"**Description:** {info.get('description', 'No description')}")
                    
                    # Show model performance
                    if name in st.session_state.model_performance:
                        perf = st.session_state.model_performance[name]
                        if perf['total_predictions'] > 0:
                            actual_accuracy = perf['correct_predictions'] / perf['total_predictions']
                            st.caption(f"**Actual Accuracy:** {actual_accuracy:.1%}")
                            st.caption(f"**Used:** {perf['total_predictions']} times")
        
        # Features
        st.markdown("---")
        st.subheader("⚡ Features")
        
        col_feat1, col_feat2 = st.columns(2)
        with col_feat1:
            auto_predict = st.toggle("Auto Predict", 
                                    value=st.session_state.auto_predict,
                                    help="Automatically make predictions when new data arrives")
            if auto_predict != st.session_state.auto_predict:
                st.session_state.auto_predict = auto_predict
                st.rerun()
        
        with col_feat2:
            anomaly_detect = st.toggle("Anomaly Detection", 
                                      value=st.session_state.anomaly_detection,
                                      help="Detect anomalies in sensor data")
            if anomaly_detect != st.session_state.anomaly_detection:
                st.session_state.anomaly_detection = anomaly_detect
                st.rerun()
        
        # Manual Controls
        st.markdown("---")
        st.subheader("🎯 Manual Controls")
        
        st.write("**Manual Prediction:**")
        col_temp, col_hum = st.columns(2)
        with col_temp:
            temp_input = st.number_input("Temp (°C)", 
                                        min_value=15.0, 
                                        max_value=35.0, 
                                        value=25.0, 
                                        step=0.5,
                                        key="temp_input")
        with col_hum:
            hum_input = st.number_input("Humid (%)", 
                                       min_value=30.0, 
                                       max_value=90.0, 
                                       value=65.0, 
                                       step=1.0,
                                       key="hum_input")
        
        col_pres, col_co2 = st.columns(2)
        with col_pres:
            pres_input = st.number_input("Pressure (hPa)", 
                                        min_value=980.0, 
                                        max_value=1040.0, 
                                        value=1013.0, 
                                        step=1.0,
                                        key="pres_input")
        with col_co2:
            co2_input = st.number_input("CO2 (ppm)", 
                                       min_value=300.0, 
                                       max_value=1000.0, 
                                       value=450.0, 
                                       step=10.0,
                                       key="co2_input")
        
        if st.button("🧠 Make Prediction", use_container_width=True, type="primary"):
            if st.session_state.ml_models:
                predictions = make_prediction_local(temp_input, hum_input, pres_input, co2_input)
                st.success(f"✅ Prediction made with {len(predictions)} models!")
                st.balloons()
                time.sleep(1)
                st.rerun()
            else:
                st.warning("Please load models first")
        
        # Quick Actions
        st.markdown("---")
        st.subheader("🚀 Quick Actions")
        
        col_act1, col_act2 = st.columns(2)
        with col_act1:
            if st.button("🎲 Add Random Data", use_container_width=True):
                new_data = generate_sample_sensor_data(10, include_anomalies=True)
                st.session_state.sensor_data.extend(new_data)
                st.session_state.data_sources.add('demo')
                st.success(f"✅ Added {len(new_data)} random data points")
                st.rerun()
        
        with col_act2:
            if st.button("🔍 Detect Anomalies", use_container_width=True):
                anomalies = detect_anomalies_in_data()
                if anomalies:
                    st.warning(f"⚠️ Found {len(anomalies)} anomalies")
                else:
                    st.info("✅ No anomalies detected")
                st.rerun()
        
        # Data Operations
        st.markdown("---")
        col_op1, col_op2 = st.columns(2)
        with col_op1:
            if st.button("🔄 Refresh Dashboard", use_container_width=True):
                st.rerun()
        
        with col_op2:
            if st.button("🗑️ Clear All Data", use_container_width=True, type="secondary"):
                st.session_state.sensor_data = []
                st.session_state.predictions = []
                st.session_state.data_sources.clear()
                st.session_state.prediction_history = []
                
                # Regenerate demo data
                demo_data = generate_sample_sensor_data(50, include_anomalies=True)
                st.session_state.sensor_data.extend(demo_data)
                st.session_state.data_sources.add('demo')
                
                st.success("✅ Data cleared and demo data regenerated!")
                st.rerun()
        
        # Export Data
        if st.session_state.sensor_data:
            st.markdown("---")
            df = pd.DataFrame(st.session_state.sensor_data)
            csv = df.to_csv(index=False)
            
            st.download_button(
                label="📥 Export Data as CSV",
                data=csv,
                file_name=f"sensor_data_export_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv",
                mime="text/csv",
                use_container_width=True,
                type="primary"
            )
        
        # Footer
        st.markdown("---")
        st.caption("🎯 **Demo Mode Features:**")
        st.caption("• CSV Data Upload")
        st.caption("• Multiple ML Models")
        st.caption("• Real-time Visualization")
        st.caption("• Anomaly Detection")
        st.caption("• No MQTT Required")
        st.caption(f"🕐 {datetime.now().strftime('%H:%M:%S')}")

# ==================== VISUALIZATION FUNCTIONS ====================
def create_temperature_chart(df):
    """Create temperature chart with anomalies"""
    fig = go.Figure()
    
    # Normal temperature line
    fig.add_trace(go.Scatter(
        x=df['timestamp'],
        y=df['temperature'],
        mode='lines',
        name='Temperature',
        line=dict(color='#FF6B6B', width=2),
        hovertemplate='%{y:.1f}°C<br>%{x|%H:%M}<extra></extra>'
    ))
    
    # Add anomaly markers
    anomalies = detect_anomalies_in_data()
    if anomalies:
        anomaly_df = pd.DataFrame(anomalies)
        fig.add_trace(go.Scatter(
            x=anomaly_df['timestamp'],
            y=anomaly_df['temperature'],
            mode='markers',
            name='Anomalies',
            marker=dict(
                color='#FF0000',
                size=10,
                symbol='diamond',
                line=dict(color='white', width=2)
            ),
            hovertemplate='ANOMALY: %{y:.1f}°C<br>%{x|%H:%M}<extra></extra>'
        ))
    
    # Add threshold lines
    fig.add_hline(y=28, line_dash="dash", line_color="orange", 
                  annotation_text="Upper Limit", annotation_position="top right")
    fig.add_hline(y=18, line_dash="dash", line_color="blue", 
                  annotation_text="Lower Limit", annotation_position="bottom right")
    
    fig.update_layout(
        title="🌡️ Temperature Trend with Anomalies",
        xaxis_title="Time",
        yaxis_title="Temperature (°C)",
        hovermode='x unified',
        template='plotly_white',
        height=400
    )
    
    return fig

def create_humidity_chart(df):
    """Create humidity chart"""
    fig = go.Figure()
    
    fig.add_trace(go.Scatter(
        x=df['timestamp'],
        y=df['humidity'],
        mode='lines',
        name='Humidity',
        line=dict(color='#4ECDC4', width=2),
        fill='tozeroy',
        fillcolor='rgba(78, 205, 196, 0.2)',
        hovertemplate='%{y:.1f}%<br>%{x|%H:%M}<extra></extra>'
    ))
    
    # Add threshold lines
    fig.add_hline(y=75, line_dash="dash", line_color="orange", 
                  annotation_text="High Limit", annotation_position="top right")
    fig.add_hline(y=40, line_dash="dash", line_color="blue", 
                  annotation_text="Low Limit", annotation_position="bottom right")
    
    fig.update_layout(
        title="💧 Humidity Trend",
        xaxis_title="Time",
        yaxis_title="Humidity (%)",
        hovermode='x unified',
        template='plotly_white',
        height=400
    )
    
    return fig

def create_correlation_heatmap(df):
    """Create correlation heatmap"""
    numeric_cols = df.select_dtypes(include=[np.number]).columns
    if len(numeric_cols) > 1:
        corr_matrix = df[numeric_cols].corr()
        
        fig = go.Figure(data=go.Heatmap(
            z=corr_matrix.values,
            x=corr_matrix.columns,
            y=corr_matrix.columns,
            colorscale='RdBu',
            zmid=0,
            text=corr_matrix.round(2).values,
            texttemplate='%{text}',
            textfont={"size": 10}
        ))
        
        fig.update_layout(
            title="📊 Feature Correlation Heatmap",
            height=400,
            template='plotly_white'
        )
        
        return fig
    return None

def create_prediction_chart(predictions):
    """Create visualization of model predictions"""
    if not predictions:
        return None
    
    models = list(predictions.keys())
    confidences = [predictions[m]['confidence'] for m in models]
    colors = [predictions[m]['color'] for m in models]
    
    fig = go.Figure(data=[
        go.Bar(
            x=models,
            y=confidences,
            marker_color=colors,
            text=[f"{c:.1%}" for c in confidences],
            textposition='auto',
        )
    ])
    
    fig.update_layout(
        title="🤖 Model Confidence Levels",
        yaxis_title="Confidence",
        yaxis=dict(tickformat=".0%", range=[0, 1]),
        height=400,
        template='plotly_white'
    )
    
    return fig

# ==================== MAIN DASHBOARD ====================
def render_dashboard():
    # Header
    st.markdown("<h1 class='main-title'>🤖 IoT ML Dashboard - Demo Mode</h1>", unsafe_allow_html=True)
    st.markdown("<h4 style='text-align: center; color: #666;'>CSV Data Processing + Machine Learning + Visualization</h4>", unsafe_allow_html=True)
    
    # Demo Mode Notice
    st.markdown("""
    <div style='background: linear-gradient(135deg, #667eea 0%, #764ba2 100%); 
                color: white; padding: 15px; border-radius: 10px; margin: 10px 0; text-align: center;'>
        <h4 style='margin: 0; color: white;'>🚀 NO MQTT REQUIRED</h4>
        <p style='margin: 5px 0 0 0; opacity: 0.9;'>
            This demo works with CSV files and simulated data. Upload your own CSV or use our sample data!
        </p>
    </div>
    """, unsafe_allow_html=True)
    
    # Top Metrics Row
    st.markdown("---")
    
    # Get latest sensor data
    latest_temp = "N/A"
    latest_hum = "N/A"
    latest_source = "No data"
    data_count = len(st.session_state.sensor_data)
    
    if data_count > 0:
        latest = st.session_state.sensor_data[-1]
        latest_temp = f"{latest['temperature']:.1f}°C"
        latest_hum = f"{latest['humidity']:.1f}%"
        latest_source = latest.get('source', 'unknown')
        
        # Calculate statistics
        df = pd.DataFrame(st.session_state.sensor_data)
        avg_temp = df['temperature'].mean()
        avg_humid = df['humidity'].mean()
        anomaly_count = len(detect_anomalies_in_data())
    else:
        avg_temp = 0
        avg_humid = 0
        anomaly_count = 0
    
    # Display metrics
    col1, col2, col3, col4, col5 = st.columns(5)
    
    with col1:
        st.metric("📊 Data Points", data_count)
    
    with col2:
        st.metric("🌡️ Current Temp", latest_temp)
    
    with col3:
        st.metric("💧 Current Humid", latest_hum)
    
    with col4:
        st.metric("🤖 Models", len(st.session_state.ml_models))
    
    with col5:
        st.metric("⚠️ Anomalies", anomaly_count, 
                 delta=f"{anomaly_count/len(st.session_state.sensor_data)*100:.1f}%" if data_count > 0 else "0%")
    
    # Data Source Info
    if st.session_state.data_sources:
        source_text = ", ".join([s.upper() for s in st.session_state.data_sources])
        st.caption(f"📁 Data sources: {source_text}")
        
        if st.session_state.current_csv_file:
            st.caption(f"📂 Current CSV: {st.session_state.current_csv_file}")
    
    st.markdown("---")
    
    # Tab layout
    tab1, tab2, tab3, tab4 = st.tabs(["📈 Data Visualization", "📋 Sensor Data", "🔮 Predictions", "📊 Analytics"])
    
    with tab1:
        # Data Visualization Tab
        if st.session_state.sensor_data:
            df = pd.DataFrame(st.session_state.sensor_data)
            
            # Filter by selected sources if any
            if 'selected_sources' in st.session_state and st.session_state.selected_sources:
                df = df[df['source'].isin(st.session_state.selected_sources)]
            
            if len(df) > 1:
                # Create charts
                col_chart1, col_chart2 = st.columns(2)
                
                with col_chart1:
                    temp_fig = create_temperature_chart(df.tail(100))
                    st.plotly_chart(temp_fig, use_container_width=True)
                
                with col_chart2:
                    humid_fig = create_humidity_chart(df.tail(100))
                    st.plotly_chart(humid_fig, use_container_width=True)
                
                # Additional visualizations
                st.subheader("📊 Additional Insights")
                
                col_insight1, col_insight2 = st.columns(2)
                
                with col_insight1:
                    # Distribution plot
                    fig_dist = px.histogram(df, x='temperature', nbins=20,
                                          title='Temperature Distribution',
                                          color_discrete_sequence=['#FF6B6B'])
                    fig_dist.update_layout(height=300, template='plotly_white')
                    st.plotly_chart(fig_dist, use_container_width=True)
                
                with col_insight2:
                    # Scatter plot
                    fig_scatter = px.scatter(df.tail(50), x='temperature', y='humidity',
                                           color='source',
                                           title='Temperature vs Humidity',
                                           hover_data=['timestamp', 'device_id'])
                    fig_scatter.update_layout(height=300, template='plotly_white')
                    st.plotly_chart(fig_scatter, use_container_width=True)
                
                # Correlation heatmap
                corr_fig = create_correlation_heatmap(df)
                if corr_fig:
                    st.plotly_chart(corr_fig, use_container_width=True)
            
            else:
                st.info("Need more data points for visualizations")
        else:
            st.info("No sensor data available. Upload a CSV file or generate demo data.")
    
    with tab2:
        # Sensor Data Tab
        st.subheader("📋 Sensor Data Explorer")
        
        if st.session_state.sensor_data:
            df = pd.DataFrame(st.session_state.sensor_data)
            
            # Filter by selected sources if any
            if 'selected_sources' in st.session_state and st.session_state.selected_sources:
                df = df[df['source'].isin(st.session_state.selected_sources)]
            
            # Show data statistics
            col_stat1, col_stat2, col_stat3, col_stat4 = st.columns(4)
            
            with col_stat1:
                if len(df) > 0:
                    avg_temp = df['temperature'].mean()
                    st.metric("Avg Temp", f"{avg_temp:.1f}°C")
            
            with col_stat2:
                if len(df) > 0:
                    avg_hum = df['humidity'].mean()
                    st.metric("Avg Humid", f"{avg_hum:.1f}%")
            
            with col_stat3:
                if len(df) > 0:
                    min_temp = df['temperature'].min()
                    st.metric("Min Temp", f"{min_temp:.1f}°C")
            
            with col_stat4:
                if len(df) > 0:
                    max_temp = df['temperature'].max()
                    st.metric("Max Temp", f"{max_temp:.1f}°C")
            
            # Anomaly detection results
            anomalies = detect_anomalies_in_data()
            if anomalies and st.session_state.anomaly_detection:
                st.warning(f"⚠️ **{len(anomalies)} anomalies detected**")
                
                with st.expander("View Anomalies"):
                    anomaly_df = pd.DataFrame(anomalies)
                    st.dataframe(anomaly_df, use_container_width=True)
            
            # Data preview with enhanced display
            st.subheader("📊 Data Preview")
            
            # Filter options
            with st.expander("🔍 Advanced Filters"):
                col_filter1, col_filter2 = st.columns(2)
                
                with col_filter1:
                    # Filter by source
                    if 'source' in df.columns:
                        sources = df['source'].unique()
                        selected_sources = st.multiselect(
                            "Filter by source",
                            options=list(sources),
                            default=list(sources)
                        )
                        
                        if selected_sources:
                            df = df[df['source'].isin(selected_sources)]
                
                with col_filter2:
                    # Filter by temperature range
                    if 'temperature' in df.columns:
                        temp_range = st.slider(
                            "Temperature range (°C)",
                            float(df['temperature'].min()),
                            float(df['temperature'].max()),
                            (float(df['temperature'].min()), float(df['temperature'].max())),
                            step=0.5
                        )
                        df = df[(df['temperature'] >= temp_range[0]) & (df['temperature'] <= temp_range[1])]
                
                col_filter3, col_filter4 = st.columns(2)
                with col_filter3:
                    # Filter by status if exists
                    if 'status' in df.columns:
                        statuses = df['status'].unique()
                        selected_statuses = st.multiselect(
                            "Filter by status",
                            options=list(statuses),
                            default=list(statuses)
                        )
                        if selected_statuses:
                            df = df[df['status'].isin(selected_statuses)]
                
                with col_filter4:
                    # Filter by device
                    if 'device_id' in df.columns:
                        devices = df['device_id'].unique()
                        selected_devices = st.multiselect(
                            "Filter by device",
                            options=list(devices),
                            default=list(devices)
                        )
                        if selected_devices:
                            df = df[df['device_id'].isin(selected_devices)]
            
            # Enhanced data display
            display_cols = ['timestamp', 'temperature', 'humidity', 'source', 'device_id']
            if 'status' in df.columns:
                display_cols.append('status')
            if 'location' in df.columns:
                display_cols.append('location')
            if 'room' in df.columns:
                display_cols.append('room')
            
            display_df = df[display_cols].copy()
            
            # Format timestamp
            display_df['timestamp'] = pd.to_datetime(display_df['timestamp'])
            display_df['timestamp'] = display_df['timestamp'].dt.strftime('%Y-%m-%d %H:%M:%S')
            
            # Display in a nice table
            st.dataframe(
                display_df.head(200),
                use_container_width=True,
                column_config={
                    'timestamp': st.column_config.TextColumn(
                        label="Time",
                        width="medium"
                    ),
                    'temperature': st.column_config.NumberColumn(
                        label="Temperature (°C)",
                        format="%.1f",
                        width="small"
                    ),
                    'humidity': st.column_config.NumberColumn(
                        label="Humidity (%)",
                        format="%.1f",
                        width="small"
                    ),
                    'source': st.column_config.TextColumn(
                        label="Source",
                        width="small"
                    ),
                    'device_id': st.column_config.TextColumn(
                        label="Device ID",
                        width="medium"
                    ),
                    'status': st.column_config.TextColumn(
                        label="Status",
                        width="small"
                    )
                },
                hide_index=True
            )
            
            # Show data info
            st.caption(f"Showing {len(display_df)} of {len(st.session_state.sensor_data)} total data points")
            
            # Data quality indicators
            if len(df) > 0:
                st.subheader("📈 Data Quality")
                col_qual1, col_qual2, col_qual3 = st.columns(3)
                
                with col_qual1:
                    missing_temp = df['temperature'].isna().sum()
                    if missing_temp == 0:
                        st.success("✅ Temperature: Complete")
                    else:
                        st.warning(f"⚠️ Temperature: {missing_temp} missing")
                
                with col_qual2:
                    missing_humid = df['humidity'].isna().sum()
                    if missing_humid == 0:
                        st.success("✅ Humidity: Complete")
                    else:
                        st.warning(f"⚠️ Humidity: {missing_humid} missing")
                
                with col_qual3:
                    unique_sources = df['source'].nunique()
                    st.info(f"📁 Sources: {unique_sources}")
            
            # Download buttons
            col_dl1, col_dl2 = st.columns(2)
            with col_dl1:
                csv = df.to_csv(index=False)
                st.download_button(
                    label="📥 Download Filtered CSV",
                    data=csv,
                    file_name=f"filtered_sensor_data_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv",
                    mime="text/csv",
                    use_container_width=True
                )
            
            with col_dl2:
                json_data = df.to_json(orient='records', indent=2)
                st.download_button(
                    label="📥 Download as JSON",
                    data=json_data,
                    file_name=f"sensor_data_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json",
                    mime="application/json",
                    use_container_width=True
                )
            
        else:
            st.info("No sensor data available. Upload a CSV file or generate demo data.")
            
            # Show CSV upload section
            with st.container():
                st.markdown('<div class="csv-upload-section">', unsafe_allow_html=True)
                st.write("### 📁 Upload Your CSV Data")
                st.write("Upload a CSV file with sensor data. The file should contain:")
                
                col_info1, col_info2 = st.columns(2)
                with col_info1:
                    st.write("**Required columns:**")
                    st.write("- timestamp (datetime)")
                    st.write("- temperature (numeric)")
                    st.write("- humidity (numeric)")
                
                with col_info2:
                    st.write("**Optional columns:**")
                    st.write("- device_id (text)")
                    st.write("- location (text)")
                    st.write("- status (text)")
                    st.write("- Any other sensor data")
                
                uploaded_file = st.file_uploader(
                    "Choose a CSV or Excel file",
                    type=['csv', 'xlsx', 'xls'],
                    key="csv_uploader_main"
                )
                
                if uploaded_file:
                    if st.button("📂 Load This CSV File", use_container_width=True, type="primary"):
                        with st.spinner("Loading data..."):
                            csv_data = load_csv_data(uploaded_file=uploaded_file, n_rows=1000)
                            if csv_data:
                                st.session_state.sensor_data.extend(csv_data)
                                st.session_state.data_sources.add('csv')
                                st.session_state.csv_loaded = True
                                st.session_state.current_csv_file = uploaded_file.name
                                st.success(f"✅ Loaded {len(csv_data)} data points")
                                time.sleep(1)
                                st.rerun()
                st.markdown('</div>', unsafe_allow_html=True)
    
    with tab3:
        # Predictions Tab
        st.subheader("🔮 Prediction Results")
        
        if st.session_state.predictions:
            latest_pred = st.session_state.predictions[-1]
            
            # Display latest prediction prominently
            st.markdown(f"""
            <div class="sensor-data-card">
                <h3 style="color: white; text-align: center;">Latest Prediction</h3>
                <div style="display: flex; justify-content: space-around; margin: 20px 0;">
                    <div style="text-align: center;">
                        <h4 style="margin: 0; color: #FFD700;">🌡️ Temperature</h4>
                        <h2 style="margin: 5px 0; color: white;">{latest_pred['temperature']:.1f}°C</h2>
                    </div>
                    <div style="text-align: center;">
                        <h4 style="margin: 0; color: #87CEEB;">💧 Humidity</h4>
                        <h2 style="margin: 5px 0; color: white;">{latest_pred['humidity']:.1f}%</h2>
                    </div>
                    <div style="text-align: center;">
                        <h4 style="margin: 0; color: #98FB98;">🤖 Models</h4>
                        <h2 style="margin: 5px 0; color: white;">{latest_pred['models_used']}</h2>
                    </div>
                </div>
                <p style="text-align: center; color: rgba(255,255,255,0.9);">
                    {latest_pred['timestamp'].strftime('%Y-%m-%d %H:%M:%S')} | {latest_pred['type']}
                </p>
            </div>
            """, unsafe_allow_html=True)
            
            # Model Predictions Visualization
            st.subheader("📊 Model Predictions Overview")
            
            if latest_pred['predictions']:
                # Create prediction chart
                pred_fig = create_prediction_chart(latest_pred['predictions'])
                if pred_fig:
                    st.plotly_chart(pred_fig, use_container_width=True)
                
                # Detailed predictions in columns
                st.subheader("🤖 Detailed Model Predictions")
                pred_items = list(latest_pred['predictions'].items())
                
                # Display in a grid
                cols_per_row = 3
                for i in range(0, len(pred_items), cols_per_row):
                    cols = st.columns(cols_per_row)
                    for j in range(cols_per_row):
                        if i + j < len(pred_items):
                            model_name, pred_info = pred_items[i + j]
                            with cols[j]:
                                color = pred_info.get('color', '#1E88E5')
                                confidence_color = '#2ECC71' if pred_info['confidence'] > 0.8 else '#F39C12' if pred_info['confidence'] > 0.6 else '#E74C3C'
                                
                                st.markdown(f"""
                                <div class="prediction-card" style="border-left-color: {color};">
                                    <h4 style="color: {color}; margin-bottom: 10px;">{model_name}</h4>
                                    <h2 style="color: {color}; text-align: center; margin: 10px 0;">{pred_info['label']}</h2>
                                    <div style="text-align: center; margin: 15px 0;">
                                        <span style="color: {confidence_color}; font-size: 1.2em; font-weight: bold;">
                                            {pred_info['confidence']:.1%}
                                        </span>
                                        <br>
                                        <span style="color: #666; font-size: 0.9em;">confidence</span>
                                    </div>
                                    <p style="text-align: center; color: #666; font-size: 0.9em; margin-top: 5px;">
                                        {pred_info['model_type']}
                                    </p>
                                    <p style="text-align: center; color: #888; font-size: 0.8em;">
                                        Score: {pred_info.get('score', 'N/A')}
                                    </p>
                                </div>
                                """, unsafe_allow_html=True)
            
            # Prediction History
            st.subheader("📜 Prediction History")
            
            if len(st.session_state.predictions) > 1:
                history_data = []
                for pred in st.session_state.predictions[-20:]:
                    row = {
                        'Time': pred['timestamp'].strftime('%H:%M:%S'),
                        'Temperature': f"{pred['temperature']:.1f}°C",
                        'Humidity': f"{pred['humidity']:.1f}%",
                        'Models': len(pred['predictions']),
                        'Type': pred['type']
                    }
                    
                    # Add main prediction label (from first model)
                    if pred['predictions']:
                        first_model = list(pred['predictions'].values())[0]
                        row['Prediction'] = first_model['label']
                        row['Confidence'] = f"{first_model['confidence']:.1%}"
                    
                    history_data.append(row)
                
                history_df = pd.DataFrame(history_data)
                st.dataframe(history_df, use_container_width=True, hide_index=True)
            
            # Model Performance
            st.subheader("📈 Model Performance")
            
            if st.session_state.model_performance:
                perf_data = []
                for model_name, perf in st.session_state.model_performance.items():
                    if perf['total_predictions'] > 0:
                        accuracy = perf['correct_predictions'] / perf['total_predictions']
                        perf_data.append({
                            'Model': model_name,
                            'Accuracy': f"{accuracy:.1%}",
                            'Predictions': perf['total_predictions'],
                            'Last Used': perf['last_used'].strftime('%H:%M') if perf['last_used'] else 'Never'
                        })
                
                if perf_data:
                    perf_df = pd.DataFrame(perf_data)
                    st.dataframe(perf_df, use_container_width=True, hide_index=True)
            
        else:
            st.info("No predictions yet. Load models and make predictions using the sidebar controls.")
            
            # Quick start guide
            with st.expander("🚀 Quick Start Guide", expanded=True):
                st.write("### How to Get Started:")
                
                col_guide1, col_guide2 = st.columns(2)
                
                with col_guide1:
                    st.write("**1. Load Data**")
                    st.write("- Upload your CSV file")
                    st.write("- Use sample CSV data")
                    st.write("- Generate demo data")
                
                with col_guide2:
                    st.write("**2. Load Models**")
                    st.write("- Click 'Load/Refresh Models'")
                    st.write("- Multiple ML models available")
                    st.write("- Each has different strengths")
                
                st.write("**3. Make Predictions**")
                st.write("- Use manual controls in sidebar")
                st.write("- Enable auto-predict for automation")
                st.write("- View results in this tab")
                
                st.write("**4. Analyze Results**")
                st.write("- View model confidence levels")
                st.write("- Check prediction history")
                st.write("- Monitor model performance")
    
    with tab4:
        # Analytics Tab
        st.subheader("📊 Advanced Analytics")
        
        if st.session_state.sensor_data:
            df = pd.DataFrame(st.session_state.sensor_data)
            
            # Statistics Summary
            st.subheader("📈 Statistical Summary")
            
            col_stat1, col_stat2 = st.columns(2)
            
            with col_stat1:
                st.write("**Temperature Statistics:**")
                if 'temperature' in df.columns:
                    temp_stats = df['temperature'].describe()
                    st.dataframe(pd.DataFrame({
                        'Statistic': temp_stats.index,
                        'Value': temp_stats.values.round(2)
                    }), hide_index=True, use_container_width=True)
            
            with col_stat2:
                st.write("**Humidity Statistics:**")
                if 'humidity' in df.columns:
                    humid_stats = df['humidity'].describe()
                    st.dataframe(pd.DataFrame({
                        'Statistic': humid_stats.index,
                        'Value': humid_stats.values.round(2)
                    }), hide_index=True, use_container_width=True)
            
            # Time-based analysis
            st.subheader("🕐 Time-based Analysis")
            
            if 'timestamp' in df.columns:
                df['hour'] = pd.to_datetime(df['timestamp']).dt.hour
                df['day'] = pd.to_datetime(df['timestamp']).dt.day_name()
                
                col_time1, col_time2 = st.columns(2)
                
                with col_time1:
                    # Hourly averages
                    hourly_avg = df.groupby('hour').agg({
                        'temperature': 'mean',
                        'humidity': 'mean'
                    }).round(2)
                    
                    st.write("**Hourly Averages:**")
                    st.dataframe(hourly_avg, use_container_width=True)
                
                with col_time2:
                    # Day-wise averages
                    if 'day' in df.columns:
                        day_avg = df.groupby('day').agg({
                            'temperature': 'mean',
                            'humidity': 'mean'
                        }).round(2)
                        
                        st.write("**Daily Averages:**")
                        st.dataframe(day_avg, use_container_width=True)
            
            # Correlation Analysis
            st.subheader("🔗 Correlation Analysis")
            
            numeric_cols = df.select_dtypes(include=[np.number]).columns
            if len(numeric_cols) > 1:
                corr_matrix = df[numeric_cols].corr()
                
                # Highlight strong correlations
                strong_corrs = []
                for i in range(len(corr_matrix.columns)):
                    for j in range(i+1, len(corr_matrix.columns)):
                        corr_val = abs(corr_matrix.iloc[i, j])
                        if corr_val > 0.7:
                            strong_corrs.append({
                                'Feature 1': corr_matrix.columns[i],
                                'Feature 2': corr_matrix.columns[j],
                                'Correlation': f"{corr_matrix.iloc[i, j]:.3f}",
                                'Strength': 'Strong' if corr_val > 0.8 else 'Moderate'
                            })
                
                if strong_corrs:
                    st.write("**Strong Correlations Found:**")
                    strong_df = pd.DataFrame(strong_corrs)
                    st.dataframe(strong_df, use_container_width=True, hide_index=True)
                
                # Display full correlation matrix
                with st.expander("View Full Correlation Matrix"):
                    st.dataframe(corr_matrix.round(3), use_container_width=True)
            
            # Data Quality Report
            st.subheader("📋 Data Quality Report")
            
            quality_data = []
            for col in df.columns:
                missing = df[col].isna().sum()
                missing_pct = (missing / len(df)) * 100
                dtype = str(df[col].dtype)
                unique = df[col].nunique()
                
                quality_data.append({
                    'Column': col,
                    'Type': dtype,
                    'Missing': missing,
                    'Missing %': f"{missing_pct:.1f}%",
                    'Unique Values': unique,
                    'Quality': 'Good' if missing_pct < 5 else 'Warning' if missing_pct < 20 else 'Poor'
                })
            
            quality_df = pd.DataFrame(quality_data)
            st.dataframe(quality_df, use_container_width=True, hide_index=True)
            
            # Recommendations
            st.subheader("💡 Recommendations")
            
            if len(df) < 100:
                st.warning("⚠️ **Small Dataset**: Consider collecting more data for better model training.")
            
            missing_cols = quality_df[quality_df['Missing %'] > '10%']['Column'].tolist()
            if missing_cols:
                st.warning(f"⚠️ **Missing Data**: Columns {', '.join(missing_cols)} have significant missing values.")
            
            if 'temperature' in df.columns and 'humidity' in df.columns:
                temp_range = df['temperature'].max() - df['temperature'].min()
                humid_range = df['humidity'].max() - df['humidity'].min()
                
                if temp_range < 5:
                    st.info("ℹ️ **Temperature Range**: Limited variation in temperature data.")
                if humid_range < 20:
                    st.info("ℹ️ **Humidity Range**: Limited variation in humidity data.")
        
        else:
            st.info("Load sensor data to see analytics and insights.")

# ==================== MAIN APP ====================
def main():
    # Initialize session state
    init_session_state()
    
    # Render sidebar
    render_sidebar()
    
    # Render main dashboard
    render_dashboard()
    
    # Auto-refresh if simulation is running
    if st.session_state.simulation_running:
        time.sleep(2 / st.session_state.simulation_speed)
        st.rerun()
    else:
        # Still refresh every 10 seconds for demo
        time.sleep(10)
        st.rerun()

# ==================== RUN APP ====================
if __name__ == "__main__":
    try:
        # Run main app
        main()
        
    except Exception as e:
        st.error(f"An error occurred: {str(e)}")
        st.info("The app will restart automatically...")
        time.sleep(5)
        st.rerun()