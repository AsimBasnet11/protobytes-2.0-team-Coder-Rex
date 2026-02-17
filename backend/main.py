from fastapi import FastAPI, UploadFile, File, HTTPException, Depends, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.security import HTTPBasic, HTTPBasicCredentials
from fastapi.responses import JSONResponse
from pydantic import BaseModel
from typing import List, Dict, Optional, Any
import pandas as pd
import io
import torch
import torch.nn as nn
import numpy as np
from scipy import signal
from sklearn.preprocessing import StandardScaler
from datetime import datetime, timedelta
import json
import uuid
import logging
import os
import secrets

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = FastAPI(title="Clinical Dashboard API", version="1.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:3000", "http://localhost:3001", "*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
logger.info(f"Using device: {DEVICE}")

# Get current directory where main.py is located
CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
ENCODER_PATH = os.path.join(CURRENT_DIR, "encoder.pth")
CLASSIFIER_PATH = os.path.join(CURRENT_DIR, "multiclass_classifier.pth")

logger.info(f"Looking for encoder at: {ENCODER_PATH}")
logger.info(f"Looking for classifier at: {CLASSIFIER_PATH}")

# Basic Auth Security
security = HTTPBasic(auto_error=False)

# --- 1. PYDANTIC MODELS FOR API ---

class LoginRequest(BaseModel):
    username: str
    password: str

class LoginResponse(BaseModel):
    success: bool
    token: str
    user: Dict[str, Any]
    message: str

class Patient(BaseModel):
    id: Optional[str] = None
    name: str
    condition: str
    age: int
    gender: str
    notes: Optional[str] = ""
    lastVisit: Optional[str] = "New Patient"
    nextSession: Optional[str] = "Not Scheduled"
    status: Optional[str] = "active"
    phone: Optional[str] = ""
    email: Optional[str] = ""

class DashboardStats(BaseModel):
    fallAlerts: int
    seizureAlerts: int
    otherEmergency: int
    totalPatients: int
    activePatients: int
    sessionsToday: int

class AnalysisResponse(BaseModel):
    total_records: int
    total_columns: int
    missing_values: int
    data_quality: str
    prediction: str
    confidence: Optional[float] = None
    is_fall: bool
    is_critical: bool
    timestamp: str
    all_predictions: Optional[Dict[str, float]] = None
    preview: Optional[List[Dict]] = None

# --- 2. MODEL ARCHITECTURES ---

class IMUEncoder(nn.Module):
    def __init__(self, input_channels=3, embedding_dim=128):
        super(IMUEncoder, self).__init__()
        self.conv1 = nn.Conv1d(input_channels, 64, kernel_size=5, padding=2)
        self.bn1 = nn.BatchNorm1d(64)
        self.conv2 = nn.Conv1d(64, 128, kernel_size=5, padding=2)
        self.bn2 = nn.BatchNorm1d(128)
        self.conv3 = nn.Conv1d(128, 256, kernel_size=5, padding=2)
        self.bn3 = nn.BatchNorm1d(256)
        
        self.relu = nn.ReLU()
        self.pool = nn.AdaptiveAvgPool1d(1)
        
        self.projection = nn.Sequential(
            nn.Linear(256, 256),
            nn.ReLU(),
            nn.Linear(256, embedding_dim)
        )

    def forward(self, x):
        x = self.relu(self.bn1(self.conv1(x)))
        x = self.relu(self.bn2(self.conv2(x)))
        x = self.relu(self.bn3(self.conv3(x)))
        x = self.pool(x).squeeze(-1)
        x = self.projection(x)
        return x
    
    def get_embedding(self, x):
        return self.forward(x.transpose(1, 2))

class ActivityClassifier(nn.Module):
    def __init__(self, embedding_dim=128, num_classes=11):
        super(ActivityClassifier, self).__init__()
        self.classifier = nn.Sequential(
            nn.Linear(embedding_dim, 64),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Linear(32, num_classes)
        )
    
    def forward(self, x):
        return self.classifier(x)

# --- 3. IN-MEMORY DATABASE ---

class InMemoryDB:
    def __init__(self):
        self.patients: Dict[str, Dict] = {}
        self.alerts: List[Dict] = []
        self.analysis_history: List[Dict] = []
        self.patient_counter = 12345
        self.users = {
            "admin": {
                "password": "admin123",
                "name": "Dr. Carter",
                "role": "physician",
                "email": "dr.carter@clinic.com"
            }
        }
        self._init_sample_data()
    
    def _init_sample_data(self):
        """Initialize with sample patients"""
        sample_patients = [
            {
                "name": "Alice Brown",
                "condition": "Anxiety Disorder",
                "age": 34,
                "gender": "Female",
                "lastVisit": "2 days ago",
                "nextSession": "Tomorrow 2:00 PM",
                "status": "active"
            },
            {
                "name": "James Patel",
                "condition": "Depression",
                "age": 28,
                "gender": "Male",
                "lastVisit": "1 week ago",
                "nextSession": "Today 3:00 PM",
                "status": "active"
            },
            {
                "name": "Michael Lee",
                "condition": "PTSD",
                "age": 42,
                "gender": "Male",
                "lastVisit": "3 days ago",
                "nextSession": "Friday 10:00 AM",
                "status": "active"
            },
            {
                "name": "Sarah Johnson",
                "condition": "Bipolar Disorder",
                "age": 31,
                "gender": "Female",
                "lastVisit": "5 days ago",
                "nextSession": "Monday 1:30 PM",
                "status": "active"
            },
            {
                "name": "David Chen",
                "condition": "OCD",
                "age": 26,
                "gender": "Male",
                "lastVisit": "1 day ago",
                "nextSession": "Tomorrow 4:15 PM",
                "status": "active"
            }
        ]
        
        for patient_data in sample_patients:
            self.add_patient(patient_data)
    
    def generate_patient_id(self):
        self.patient_counter += 1
        return f"#{self.patient_counter}"
    
    def add_patient(self, patient_data: dict) -> dict:
        patient_id = patient_data.get('id') or self.generate_patient_id()
        patient = {
            "id": patient_id,
            "name": patient_data.get("name"),
            "condition": patient_data.get("condition"),
            "age": patient_data.get("age"),
            "gender": patient_data.get("gender"),
            "notes": patient_data.get("notes", ""),
            "lastVisit": patient_data.get("lastVisit", "New Patient"),
            "nextSession": patient_data.get("nextSession", "Not Scheduled"),
            "status": patient_data.get("status", "active"),
            "phone": patient_data.get("phone", ""),
            "email": patient_data.get("email", ""),
            "createdDate": datetime.now().isoformat()
        }
        self.patients[patient_id] = patient
        return patient
    
    def get_all_patients(self) -> List[dict]:
        return list(self.patients.values())
    
    def get_patient(self, patient_id: str) -> Optional[dict]:
        return self.patients.get(patient_id)
    
    def update_patient(self, patient_id: str, updates: dict) -> Optional[dict]:
        if patient_id in self.patients:
            self.patients[patient_id].update(updates)
            return self.patients[patient_id]
        return None
    
    def delete_patient(self, patient_id: str) -> bool:
        if patient_id in self.patients:
            del self.patients[patient_id]
            return True
        return False
    
    def add_alert(self, alert_type: str, details: dict):
        alert = {
            "id": str(uuid.uuid4()),
            "type": alert_type,
            "timestamp": datetime.now().isoformat(),
            "details": details
        }
        self.alerts.append(alert)
        return alert
    
    def get_today_alerts(self) -> dict:
        today = datetime.now().date()
        today_alerts = [a for a in self.alerts if 
                       datetime.fromisoformat(a['timestamp']).date() == today]
        
        fall_count = sum(1 for a in today_alerts if a['type'] == 'fall')
        seizure_count = sum(1 for a in today_alerts if a['type'] == 'seizure')
        other_count = sum(1 for a in today_alerts if a['type'] not in ['fall', 'seizure'])
        
        return {
            "fallAlerts": fall_count,
            "seizureAlerts": seizure_count,
            "otherEmergency": other_count
        }

# --- 4. GLOBAL INITIALIZATION ---

encoder = IMUEncoder(input_channels=3, embedding_dim=128).to(DEVICE)
classifier = ActivityClassifier(embedding_dim=128, num_classes=11).to(DEVICE)
db = InMemoryDB()

# Activity labels
LABEL_MAP = {
    0: 'Walking',
    1: 'Running',
    2: 'Sitting',
    3: 'Standing',
    4: 'Lying',
    5: 'Fall',
    6: 'Jumping',
    7: 'Cycling',
    8: 'Stairs_Up',
    9: 'Stairs_Down',
    10: 'Other'
}

def load_all_weights():
    """Load model weights from .pth files in the backend folder"""
    encoder_loaded = False
    classifier_loaded = False
    
    # Try to load encoder
    if os.path.exists(ENCODER_PATH):
        try:
            state_dict = torch.load(ENCODER_PATH, map_location=DEVICE)
            encoder.load_state_dict(state_dict)
            encoder.eval()
            encoder_loaded = True
            logger.info(f"✅ Encoder loaded successfully from {ENCODER_PATH}")
        except Exception as e:
            logger.error(f"❌ Failed to load encoder: {e}")
    else:
        logger.warning(f"⚠️ Encoder file not found at {ENCODER_PATH}")
    
    # Try to load classifier
    if os.path.exists(CLASSIFIER_PATH):
        try:
            state_dict = torch.load(CLASSIFIER_PATH, map_location=DEVICE)
            classifier.load_state_dict(state_dict)
            classifier.eval()
            classifier_loaded = True
            logger.info(f"✅ Classifier loaded successfully from {CLASSIFIER_PATH}")
        except Exception as e:
            logger.error(f"❌ Failed to load classifier: {e}")
    else:
        logger.warning(f"⚠️ Classifier file not found at {CLASSIFIER_PATH}")
    
    # Set models to eval mode even if weights weren't loaded
    encoder.eval()
    classifier.eval()
    
    return encoder_loaded and classifier_loaded

models_loaded = load_all_weights()
logger.info(f"Models initialization complete. Loaded from files: {models_loaded}")

# --- 5. PREDICTION LOGIC ---

def run_advanced_prediction(raw_data, input_hz=100):
    """Enhanced prediction with confidence scores and all predictions"""
    try:
        # Resample to 50Hz
        if input_hz != 50:
            target_len = int(len(raw_data) * 50 / input_hz)
            resampled = np.zeros((target_len, 3))
            for col in range(3):
                resampled[:, col] = signal.resample(raw_data[:, col], target_len)
            raw_data = resampled

        windows = []
        for start in range(0, len(raw_data) - 128, 64):
            window = raw_data[start:start + 128]
            scaler = StandardScaler()
            window = scaler.fit_transform(window)
            windows.append(window)

        if not windows:
            return {
                "activity": "Insufficient Data",
                "confidence": 0.0,
                "is_fall": False,
                "all_predictions": {}
            }

        windows_tensor = torch.tensor(np.array(windows), dtype=torch.float32).to(DEVICE)

        with torch.no_grad():
            embeddings = encoder.get_embedding(windows_tensor)
            outputs = classifier(embeddings)
            probs = torch.softmax(outputs, dim=1)
            avg_probs = probs.mean(dim=0)
            top_prob, top_idx = torch.max(avg_probs, dim=0)

        # Get all predictions with confidence
        all_predictions = {}
        for idx in range(len(LABEL_MAP)):
            activity_name = LABEL_MAP[idx]
            confidence = avg_probs[idx].item() * 100
            all_predictions[activity_name] = round(confidence, 2)
        
        # Sort predictions by confidence
        all_predictions = dict(sorted(all_predictions.items(), key=lambda x: -x[1]))
        
        activity = LABEL_MAP.get(top_idx.item(), "Unknown")
        confidence = top_prob.item() * 100
        is_fall = (activity == 'Fall' and confidence > 70)
        
        return {
            "activity": activity,
            "confidence": round(confidence, 2),
            "is_fall": is_fall,
            "all_predictions": all_predictions
        }
    
    except Exception as e:
        logger.error(f"Prediction error: {e}")
        return {
            "activity": "Error",
            "confidence": 0.0,
            "is_fall": False,
            "all_predictions": {}
        }

# --- 6. AUTHENTICATION ---

def verify_credentials(credentials: HTTPBasicCredentials = Depends(security)):
    if not credentials:
        return None
    
    user = db.users.get(credentials.username)
    if user and user['password'] == credentials.password:
        return credentials.username
    return None

def require_auth(username: str = Depends(verify_credentials)):
    if not username:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid authentication credentials",
            headers={"WWW-Authenticate": "Basic"},
        )
    return username

# --- 7. API ENDPOINTS ---

@app.get("/")
async def root():
    """Root endpoint with system status"""
    return {
        "message": "Clinical Dashboard API",
        "version": "1.0.0",
        "models_loaded": models_loaded,
        "device": str(DEVICE),
        "encoder_path": ENCODER_PATH,
        "classifier_path": CLASSIFIER_PATH,
        "encoder_exists": os.path.exists(ENCODER_PATH),
        "classifier_exists": os.path.exists(CLASSIFIER_PATH)
    }

@app.post("/api/auth/login", response_model=LoginResponse)
async def login(request: LoginRequest):
    """Login endpoint for React frontend"""
    user = db.users.get(request.username)
    
    if user and user['password'] == request.password:
        token = str(uuid.uuid4())
        return LoginResponse(
            success=True,
            token=token,
            user={
                "id": request.username,
                "name": user['name'],
                "role": user['role'],
                "email": user['email']
            },
            message="Login successful"
        )
    
    raise HTTPException(status_code=401, detail="Invalid credentials")

@app.get("/api/dashboard/stats", response_model=DashboardStats)
async def get_dashboard_stats(username: str = Depends(require_auth)):
    """Get dashboard statistics"""
    alerts = db.get_today_alerts()
    patients = db.get_all_patients()
    active_count = sum(1 for p in patients if p['status'] == 'active')
    
    return DashboardStats(
        fallAlerts=alerts['fallAlerts'],
        seizureAlerts=alerts['seizureAlerts'],
        otherEmergency=alerts['otherEmergency'],
        totalPatients=len(patients),
        activePatients=active_count,
        sessionsToday=0
    )

@app.get("/api/patients")
async def get_patients(username: str = Depends(require_auth)):
    """Get all patients"""
    return db.get_all_patients()

@app.get("/api/patients/{patient_id}")
async def get_patient(patient_id: str, username: str = Depends(require_auth)):
    """Get specific patient"""
    patient = db.get_patient(patient_id)
    if not patient:
        raise HTTPException(status_code=404, detail="Patient not found")
    return patient

@app.post("/api/patients")
async def create_patient(patient: Patient, username: str = Depends(require_auth)):
    """Create new patient"""
    return db.add_patient(patient.dict())

@app.put("/api/patients/{patient_id}")
async def update_patient(
    patient_id: str,
    patient: Patient,
    username: str = Depends(require_auth)
):
    """Update patient"""
    updated = db.update_patient(patient_id, patient.dict())
    if not updated:
        raise HTTPException(status_code=404, detail="Patient not found")
    return updated

@app.delete("/api/patients/{patient_id}")
async def delete_patient(patient_id: str, username: str = Depends(require_auth)):
    """Delete patient"""
    if db.delete_patient(patient_id):
        return {"success": True, "message": "Patient deleted"}
    raise HTTPException(status_code=404, detail="Patient not found")

@app.post("/analyze-csv")
async def analyze_csv(file: UploadFile = File(...), username: str = Depends(require_auth)):
    """Enhanced CSV analysis with fall detection and all predictions"""
    try:
        contents = await file.read()
        df = pd.read_csv(io.BytesIO(contents))
        
        # Get basic stats
        total_records = len(df)
        total_columns = len(df.columns)
        missing_values = int(df.isnull().sum().sum())
        data_quality = "High" if missing_values < total_records * 0.05 else "Medium" if missing_values < total_records * 0.15 else "Low"
        
        # Try to get sensor data
        numeric_data = df.select_dtypes(include=[np.number])
        if numeric_data.shape[1] < 3:
            raise HTTPException(status_code=400, detail="Requires at least 3 numeric columns for analysis")
        
        raw_values = numeric_data.iloc[:, :3].values
        
        # Default response
        prediction = "Insufficient Data"
        confidence = 0.0
        is_fall = False
        is_critical = False
        all_predictions = {}
        
        # Run prediction if enough data
        if len(raw_values) >= 128:
            pred_result = run_advanced_prediction(raw_values, input_hz=100)
            prediction = pred_result["activity"]
            confidence = pred_result["confidence"]
            is_fall = pred_result["is_fall"]
            all_predictions = pred_result["all_predictions"]
            is_critical = is_fall or (prediction in ["Seizure", "Emergency"])
            
            # Add alert if critical
            if is_critical:
                alert_type = 'fall' if is_fall else 'other'
                db.add_alert(alert_type, {
                    "activity": prediction,
                    "confidence": confidence,
                    "file": file.filename
                })
                logger.info(f"⚠️ Critical alert added: {prediction} with confidence {confidence}%")
        
        # Save to history
        db.analysis_history.append({
            "filename": file.filename,
            "timestamp": datetime.now().isoformat(),
            "prediction": prediction,
            "records": total_records
        })
        
        return AnalysisResponse(
            total_records=total_records,
            total_columns=total_columns,
            missing_values=missing_values,
            data_quality=data_quality,
            prediction=prediction,
            confidence=confidence,
            is_fall=is_fall,
            is_critical=is_critical,
            timestamp=datetime.now().isoformat(),
            all_predictions=all_predictions,
            preview=df.head(5).fillna("").to_dict(orient="records")
        )
        
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Analysis error: {e}")
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/api/alerts")
async def get_alerts(username: str = Depends(require_auth)):
    """Get all alerts"""
    return db.alerts

@app.get("/api/alerts/today")
async def get_today_alerts(username: str = Depends(require_auth)):
    """Get today's alerts"""
    return db.get_today_alerts()

@app.get("/api/analysis-history")
async def get_analysis_history(limit: int = 10, username: str = Depends(require_auth)):
    """Get analysis history"""
    return db.analysis_history[-limit:] if db.analysis_history else []

@app.get("/api/health")
async def health_check():
    """Health check endpoint"""
    return {
        "status": "healthy",
        "timestamp": datetime.now().isoformat(),
        "models_loaded": models_loaded,
        "device": str(DEVICE),
        "current_dir": CURRENT_DIR,
        "encoder_exists": os.path.exists(ENCODER_PATH),
        "classifier_exists": os.path.exists(CLASSIFIER_PATH)
    }

# --- 8. STARTUP EVENT ---

@app.on_event("startup")
async def startup_event():
    """Log startup information"""
    logger.info("="*50)
    logger.info("Clinical Dashboard API Starting...")
    logger.info(f"Current Directory: {CURRENT_DIR}")
    logger.info(f"Encoder Path: {ENCODER_PATH} (Exists: {os.path.exists(ENCODER_PATH)})")
    logger.info(f"Classifier Path: {CLASSIFIER_PATH} (Exists: {os.path.exists(CLASSIFIER_PATH)})")
    logger.info(f"Device: {DEVICE}")
    logger.info(f"Models Loaded: {models_loaded}")
    logger.info("API Ready at http://localhost:8000")
    logger.info("API Docs at http://localhost:8000/docs")
    logger.info("="*50)

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000, reload=True)