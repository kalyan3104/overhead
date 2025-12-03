from **future** import annotations
from datetime import datetime, timedelta
from pathlib import Path
from typing import List, Optional, Tuple, Dict, Any
import logging
from enum import Enum

import joblib
import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException, BackgroundTasks
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, validator, Field
import uvicorn

# Optional heavy imports

try:
import xgboost as xgb
except Exception:
xgb = None
try:
from tensorflow.keras.models import load_model
except Exception:
load_model = None

# Database support

try:
import sqlite3
except Exception:
sqlite3 = None

# –– LOGGING ––

logging.basicConfig(
level=logging.INFO,
format=’%(asctime)s - %(name)s - %(levelname)s - %(message)s’
)
logger = logging.getLogger(**name**)

# –– PATHS ––

ROOT_DIR = Path(**file**).resolve().parents[2]
DATA_DIR = ROOT_DIR / “data” / “processed”
DB_PATH = DATA_DIR / “energy.db”
APP_DIR = Path(**file**).resolve().parent
MODEL_DIR = APP_DIR / “models”

# –– CONFIGURATION ––

class Config:
“”“Application configuration”””
EXTERNAL_API_URL: Optional[str] = None  # e.g., “https://api.example.com/energy”
CACHE_TTL_SECONDS: int = 30
MAX_HORIZON_MINUTES: int = 1440
MIN_DATA_POINTS: int = 60
AUTO_CLEANUP_DAYS: int = 30  # Delete data older than 30 days

config = Config()

# –– APP SETUP ––

app = FastAPI(
title=“Real-Time Energy Forecast API”,
description=“Multi-model energy forecasting with database storage”,
version=“2.0.0”
)

app.add_middleware(
CORSMiddleware,
allow_origins=[”*”],
allow_credentials=True,
allow_methods=[”*”],
allow_headers=[”*”],
)

# –– GLOBAL STATE ––

class AppState:
“”“Application state”””
def **init**(self):
self.arima_model = None
self.xgb_model = None
self.xgb_features: Optional[List[str]] = None
self.lstm_model = None
self.lstm_scaler = None

state = AppState()

# –– DATABASE OPERATIONS ––

def init_database():
“”“Initialize SQLite database for real-time data storage”””
if sqlite3 is None:
logger.warning(“SQLite not available”)
return

```
DATA_DIR.mkdir(parents=True, exist_ok=True)
conn = sqlite3.connect(str(DB_PATH))
cursor = conn.cursor()

cursor.execute("""
    CREATE TABLE IF NOT EXISTS measurements (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        timestamp DATETIME NOT NULL,
        power REAL NOT NULL,
        temperature REAL,
        humidity REAL,
        source TEXT DEFAULT 'manual',
        metadata TEXT,
        created_at DATETIME DEFAULT CURRENT_TIMESTAMP
    )
""")

cursor.execute("""
    CREATE INDEX IF NOT EXISTS idx_timestamp 
    ON measurements(timestamp DESC)
""")

conn.commit()
conn.close()
logger.info("✓ Database initialized")
```

def store_measurement(
power: float,
timestamp: Optional[str] = None,
temperature: Optional[float] = None,
humidity: Optional[float] = None,
source: str = “api”,
metadata: Optional[str] = None
):
“”“Store a single measurement in database”””
if sqlite3 is None:
logger.warning(“SQLite not available - measurement not stored”)
return False

```
if timestamp is None:
    timestamp = datetime.utcnow().isoformat()

try:
    conn = sqlite3.connect(str(DB_PATH))
    cursor = conn.cursor()
    cursor.execute(
        """INSERT INTO measurements 
        (timestamp, power, temperature, humidity, source, metadata) 
        VALUES (?, ?, ?, ?, ?, ?)""",
        (timestamp, power, temperature, humidity, source, metadata)
    )
    conn.commit()
    conn.close()
    logger.info(f"✓ Stored: {power}W at {timestamp}")
    return True
except Exception as e:
    logger.error(f"Database write error: {e}")
    return False
```

def store_batch_measurements(readings: List[Dict[str, Any]]):
“”“Store multiple measurements at once (bulk insert)”””
if sqlite3 is None or not readings:
return False

```
try:
    conn = sqlite3.connect(str(DB_PATH))
    cursor = conn.cursor()
    
    for reading in readings:
        cursor.execute(
            """INSERT INTO measurements 
            (timestamp, power, temperature, humidity, source, metadata) 
            VALUES (?, ?, ?, ?, ?, ?)""",
            (
                reading.get('timestamp', datetime.utcnow().isoformat()),
                reading['power'],
                reading.get('temperature'),
                reading.get('humidity'),
                reading.get('source', 'batch'),
                reading.get('metadata')
            )
        )
    
    conn.commit()
    conn.close()
    logger.info(f"✓ Stored batch: {len(readings)} measurements")
    return True
except Exception as e:
    logger.error(f"Batch write error: {e}")
    return False
```

def get_measurements(
n_points: int = 120,
start_time: Optional[str] = None,
end_time: Optional[str] = None
) -> pd.DataFrame:
“”“Fetch measurements from database”””
if sqlite3 is None or not DB_PATH.exists():
return pd.DataFrame(columns=[“timestamp”, “power”])

```
try:
    conn = sqlite3.connect(str(DB_PATH))
    
    if start_time and end_time:
        query = """
            SELECT timestamp, power, temperature, humidity, source
            FROM measurements
            WHERE timestamp BETWEEN ? AND ?
            ORDER BY timestamp ASC
        """
        df = pd.read_sql_query(query, conn, params=(start_time, end_time), parse_dates=['timestamp'])
    elif start_time:
        query = """
            SELECT timestamp, power, temperature, humidity, source
            FROM measurements
            WHERE timestamp >= ?
            ORDER BY timestamp ASC
            LIMIT ?
        """
        df = pd.read_sql_query(query, conn, params=(start_time, n_points), parse_dates=['timestamp'])
    else:
        query = f"""
            SELECT timestamp, power, temperature, humidity, source
            FROM measurements
            ORDER BY timestamp DESC
            LIMIT {n_points}
        """
        df = pd.read_sql_query(query, conn, parse_dates=['timestamp'])
        df = df.sort_values('timestamp')
    
    conn.close()
    return df
except Exception as e:
    logger.error(f"Database read error: {e}")
    return pd.DataFrame(columns=["timestamp", "power"])
```

def cleanup_old_data(days: int = 30):
“”“Delete measurements older than specified days”””
if sqlite3 is None:
return 0

```
try:
    cutoff = (datetime.utcnow() - timedelta(days=days)).isoformat()
    conn = sqlite3.connect(str(DB_PATH))
    cursor = conn.cursor()
    cursor.execute("DELETE FROM measurements WHERE timestamp < ?", (cutoff,))
    deleted = cursor.rowcount
    conn.commit()
    conn.close()
    logger.info(f"✓ Cleaned up {deleted} old records")
    return deleted
except Exception as e:
    logger.error(f"Cleanup error: {e}")
    return 0
```

def get_database_stats() -> Dict[str, Any]:
“”“Get database statistics”””
if sqlite3 is None or not DB_PATH.exists():
return {“error”: “Database not available”}

```
try:
    conn = sqlite3.connect(str(DB_PATH))
    cursor = conn.cursor()
    
    cursor.execute("SELECT COUNT(*) FROM measurements")
    total_count = cursor.fetchone()[0]
    
    cursor.execute("SELECT MIN(timestamp), MAX(timestamp) FROM measurements")
    min_ts, max_ts = cursor.fetchone()
    
    cursor.execute("SELECT AVG(power), MIN(power), MAX(power) FROM measurements")
    avg_power, min_power, max_power = cursor.fetchone()
    
    conn.close()
    
    return {
        "total_records": total_count,
        "earliest_timestamp": min_ts,
        "latest_timestamp": max_ts,
        "avg_power": round(avg_power, 2) if avg_power else None,
        "min_power": round(min_power, 2) if min_power else None,
        "max_power": round(max_power, 2) if max_power else None,
        "database_size_mb": round(DB_PATH.stat().st_size / (1024 * 1024), 2)
    }
except Exception as e:
    return {"error": str(e)}
```

# –– EXTERNAL API INTEGRATION ––

async def fetch_from_external_api() -> Optional[Dict[str, Any]]:
“”“Fetch latest reading from external API”””
if config.EXTERNAL_API_URL is None:
return None

```
try:
    import aiohttp
    async with aiohttp.ClientSession() as session:
        async with session.get(config.EXTERNAL_API_URL, timeout=10) as response:
            if response.status == 200:
                data = await response.json()
                logger.info("✓ Fetched from external API")
                return data
            else:
                logger.error(f"API returned status {response.status}")
                return None
except Exception as e:
    logger.error(f"External API error: {e}")
    return None
```

# –– FEATURE ENGINEERING ––

def build_features(df: pd.DataFrame, horizon_minutes: int) -> Tuple[np.ndarray, np.ndarray]:
“”“Build features for XGBoost and LSTM models”””
if df.empty or len(df) < config.MIN_DATA_POINTS:
logger.warning(f”Insufficient data: {len(df)} points (need {config.MIN_DATA_POINTS})”)
return np.array([[0.0] * 5]), np.zeros((1, 60, 1))

```
df = df.copy()
df["timestamp"] = pd.to_datetime(df["timestamp"])

# Temporal features
df["hour"] = df["timestamp"].dt.hour + df["timestamp"].dt.minute / 60.0
df["sin_hour"] = np.sin(2 * np.pi * df["hour"] / 24.0)
df["cos_hour"] = np.cos(2 * np.pi * df["hour"] / 24.0)

# Lag features
df["lag_1"] = df["power"].shift(1).fillna(df["power"].iloc[0])
df["rolling_3"] = df["power"].rolling(window=3, min_periods=1).mean()

df = df.dropna()

# XGBoost features (2D)
feature_cols = ["power", "sin_hour", "cos_hour", "lag_1", "rolling_3"]
X_xgb = df[feature_cols].tail(1).to_numpy()

# LSTM sequence (3D) - pad if necessary
power_values = df["power"].tail(60).to_numpy()
if len(power_values) < 60:
    power_values = np.pad(power_values, (60 - len(power_values), 0), mode='edge')
X_lstm = power_values.reshape(1, 60, 1)

return X_xgb, X_lstm
```

# –– MODEL LOADING ––

def load_models() -> None:
“”“Load all forecasting models at startup”””
logger.info(“Loading models…”)

```
# ARIMA
try:
    state.arima_model = joblib.load(MODEL_DIR / "arima_model.pkl")
    logger.info("✓ ARIMA model loaded")
except Exception as e:
    logger.warning(f"✗ ARIMA model not loaded: {e}")

# XGBoost
try:
    if xgb is not None:
        state.xgb_model = xgb.Booster()
        state.xgb_model.load_model(str(MODEL_DIR / "xgb_model.bst"))
        state.xgb_features = joblib.load(MODEL_DIR / "xgb_features.joblib")
        logger.info("✓ XGBoost model loaded")
except Exception as e:
    logger.warning(f"✗ XGBoost model not loaded: {e}")

# LSTM
try:
    if load_model is not None:
        state.lstm_model = load_model(str(MODEL_DIR / "lstm_final.h5"))
        state.lstm_scaler = joblib.load(MODEL_DIR / "lstm_scaler.joblib")
        logger.info("✓ LSTM model loaded")
except Exception as e:
    logger.warning(f"✗ LSTM model not loaded: {e}")
```

# –– PYDANTIC MODELS ––

class MeasurementInput(BaseModel):
power: float = Field(…, description=“Power consumption in watts”)
timestamp: Optional[str] = Field(None, description=“ISO format timestamp”)
temperature: Optional[float] = Field(None, description=“Temperature in Celsius”)
humidity: Optional[float] = Field(None, description=“Humidity percentage”)
source: str = Field(default=“api”, description=“Data source identifier”)
metadata: Optional[str] = Field(None, description=“Additional metadata (JSON string)”)

class BatchMeasurementInput(BaseModel):
readings: List[MeasurementInput]

class ForecastRequest(BaseModel):
horizon: int = Field(default=60, ge=1, le=1440, description=“Forecast horizon in minutes”)
recent_window: Optional[List[float]] = Field(None, description=“Recent power readings”)
recent_timestamps: Optional[List[str]] = Field(None, description=“Timestamps for readings”)

```
@validator('recent_window')
def validate_window_length(cls, v, values):
    if v is not None and 'recent_timestamps' in values:
        ts = values.get('recent_timestamps')
        if ts and len(v) != len(ts):
            raise ValueError('recent_window and recent_timestamps must have same length')
    return v
```

class PredictionResponse(BaseModel):
pred_arima: Optional[float]
pred_xgb: Optional[float]
pred_lstm: Optional[float]
ensemble: Optional[float]
confidence: Optional[float]
models_used: Dict[str, bool]
metadata: Dict[str, Any]

# –– API ENDPOINTS ––

@app.on_event(“startup”)
async def startup_event():
“”“Initialize on startup”””
logger.info(”=” * 60)
logger.info(“Starting Energy Forecast API v2.0 (Non-IoT)”)
logger.info(”=” * 60)
init_database()
load_models()
logger.info(“✓ API ready”)

@app.get(”/health”)
def health():
“”“Health check endpoint”””
df = get_measurements(10)
stats = get_database_stats()

```
return {
    "status": "healthy",
    "models": {
        "arima": state.arima_model is not None,
        "xgb": state.xgb_model is not None,
        "lstm": state.lstm_model is not None
    },
    "database": stats,
    "data_points_available": len(df),
    "latest_reading": df.tail(1).to_dict('records')[0] if not df.empty else None
}
```

@app.post(”/data/ingest”, summary=“Ingest single measurement”)
def ingest_measurement(data: MeasurementInput):
“”“Ingest a single power measurement”””
success = store_measurement(
power=data.power,
timestamp=data.timestamp,
temperature=data.temperature,
humidity=data.humidity,
source=data.source,
metadata=data.metadata
)

```
if success:
    return {
        "status": "stored",
        "timestamp": data.timestamp or datetime.utcnow().isoformat(),
        "power": data.power
    }
else:
    raise HTTPException(status_code=500, detail="Failed to store measurement")
```

@app.post(”/data/ingest-batch”, summary=“Ingest multiple measurements”)
def ingest_batch(data: BatchMeasurementInput):
“”“Ingest multiple measurements at once (for bulk imports)”””
readings = [r.dict() for r in data.readings]
success = store_batch_measurements(readings)

```
if success:
    return {
        "status": "stored",
        "count": len(readings),
        "first_timestamp": readings[0].get('timestamp'),
        "last_timestamp": readings[-1].get('timestamp')
    }
else:
    raise HTTPException(status_code=500, detail="Failed to store batch")
```

@app.get(”/data/recent”, summary=“Get recent measurements”)
def get_recent_data(
limit: int = Field(default=100, ge=1, le=10000),
start_time: Optional[str] = None,
end_time: Optional[str] = None
):
“”“Get recent measurements with optional time filtering”””
df = get_measurements(n_points=limit, start_time=start_time, end_time=end_time)

```
return {
    "count": len(df),
    "data": df.to_dict('records'),
    "summary": {
        "avg_power": df['power'].mean() if not df.empty else None,
        "min_power": df['power'].min() if not df.empty else None,
        "max_power": df['power'].max() if not df.empty else None,
        "earliest": df['timestamp'].min().isoformat() if not df.empty else None,
        "latest": df['timestamp'].max().isoformat() if not df.empty else None
    }
}
```

@app.post(”/predict”, response_model=PredictionResponse, summary=“Generate forecast”)
def predict(req: ForecastRequest):
“”“Generate energy consumption forecast”””
logger.info(f”Prediction request: horizon={req.horizon}”)

```
# Get data from database or client
if req.recent_window and req.recent_timestamps:
    df_live = pd.DataFrame({
        "timestamp": pd.to_datetime(req.recent_timestamps),
        "power": req.recent_window
    })
else:
    df_live = get_measurements(n_points=120)

if df_live.empty:
    raise HTTPException(
        status_code=404, 
        detail="No data available. Please ingest some measurements first."
    )

# Build features
X_xgb, X_lstm = build_features(df_live, req.horizon)

# Predictions
forecasts = {}

# ARIMA
if state.arima_model is not None:
    try:
        res = state.arima_model.forecast(steps=req.horizon)
        forecasts["arima"] = float(res[-1])
    except Exception as e:
        logger.error(f"ARIMA prediction error: {e}")
        forecasts["arima"] = None

# XGBoost
if state.xgb_model is not None and state.xgb_features is not None:
    try:
        dmat = xgb.DMatrix(X_xgb, feature_names=state.xgb_features)
        forecasts["xgb"] = float(state.xgb_model.predict(dmat)[0])
    except Exception as e:
        logger.error(f"XGBoost prediction error: {e}")
        forecasts["xgb"] = None

# LSTM
if state.lstm_model is not None:
    try:
        if state.lstm_scaler is not None:
            scaled = state.lstm_scaler.transform(
                df_live["power"].tail(60).to_numpy().reshape(-1, 1)
            )
            scaled = scaled.reshape(1, 60, 1)
        else:
            scaled = X_lstm
        
        p = state.lstm_model.predict(scaled, verbose=0)
        forecasts["lstm"] = float(p.flatten()[-1])
    except Exception as e:
        logger.error(f"LSTM prediction error: {e}")
        forecasts["lstm"] = None

# Ensemble (FIXED)
valid = [v for v in forecasts.values() if v is not None]
ensemble = float(np.mean(valid)) if valid else None

# Calculate confidence
confidence = float(1.0 - (np.std(valid) / np.mean(valid))) if len(valid) > 1 else None

return PredictionResponse(
    pred_arima=forecasts.get("arima"),
    pred_xgb=forecasts.get("xgb"),
    pred_lstm=forecasts.get("lstm"),
    ensemble=ensemble,
    confidence=confidence,
    models_used={
        "arima": forecasts.get("arima") is not None,
        "xgb": forecasts.get("xgb") is not None,
        "lstm": forecasts.get("lstm") is not None
    },
    metadata={
        "data_points_used": len(df_live),
        "horizon_minutes": req.horizon,
        "timestamp": datetime.utcnow().isoformat()
    }
)
```

@app.get(”/stats”, summary=“Database statistics”)
def get_stats():
“”“Get database statistics and insights”””
return get_database_stats()

@app.post(”/maintenance/cleanup”, summary=“Clean old data”)
def cleanup_data(days: int = Field(default=30, ge=1, le=365)):
“”“Delete measurements older than specified days”””
deleted = cleanup_old_data(days)
return {
“status”: “completed”,
“deleted_records”: deleted,
“cutoff_days”: days
}

@app.get(”/export/csv”, summary=“Export data to CSV”)
def export_csv(
start_time: Optional[str] = None,
end_time: Optional[str] = None,
limit: int = 10000
):
“”“Export measurements as CSV”””
from fastapi.responses import StreamingResponse
import io

```
df = get_measurements(n_points=limit, start_time=start_time, end_time=end_time)

if df.empty:
    raise HTTPException(status_code=404, detail="No data to export")

# Convert to CSV
stream = io.StringIO()
df.to_csv(stream, index=False)
response = StreamingResponse(
    iter([stream.getvalue()]),
    media_type="text/csv"
)
response.headers["Content-Disposition"] = "attachment; filename=energy_data.csv"

return response
```

# –– MAIN ––

if **name** == “**main**”:
uvicorn.run(app, host=“0.0.0.0”, port=8000, log_level=“info”)