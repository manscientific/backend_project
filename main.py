import cv2
import face_recognition
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware  # Add this import
from pymongo import MongoClient
import numpy as np

app = FastAPI()

# Add CORS middleware to allow frontend connections
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:3000"],  # React default port
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# MongoDB connection
client = MongoClient("mongodb://localhost:27017/")
db = client["waiting_room"]
users = db["users"]

# ---- Root Route ----
@app.get("/")
def home():
    return {"message": "Clinic API running"}

# ---- Registration Endpoint ----
@app.post("/register/")
async def register_user():
    cap = cv2.VideoCapture(0)  # Laptop webcam
    ret, frame = cap.read()
    cap.release()

    if not ret:
        return {"status": "error", "message": "Camera error"}

    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    encodings = face_recognition.face_encodings(rgb_frame)

    if not encodings:
        return {"status": "error", "message": "No face found"}

    face_encoding = encodings[0].tolist()

    users.insert_one({
        "encoding": face_encoding,
        "status": "waiting"
    })

    waiting_count = users.count_documents({"status": "waiting"})
    return {"status": "success", "waiting_count": waiting_count}

# ---- Verification Endpoint ----
@app.post("/verify/")
async def verify_user():
    cap = cv2.VideoCapture(0)  # same webcam for testing
    ret, frame = cap.read()
    cap.release()

    if not ret:
        return {"status": "error", "message": "Camera error"}

    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    encodings = face_recognition.face_encodings(rgb_frame)

    if not encodings:
        return {"status": "error", "message": "No face found"}

    face_encoding = encodings[0]

    # Compare with DB
    for user in users.find({"status": "waiting"}):
        stored_enc = np.array(user["encoding"])
        match = face_recognition.compare_faces([stored_enc], face_encoding)[0]
        if match:
            users.update_one({"_id": user["_id"]}, {"$set": {"status": "verified"}})
            waiting_count = users.count_documents({"status": "waiting"})
            return {"status": "verified", "waiting_count": waiting_count}

    waiting_count = users.count_documents({"status": "waiting"})
    return {"status": "not_found", "waiting_count": waiting_count}

# ---- Count Endpoint ----
@app.get("/count/")
def get_count():
    waiting_count = users.count_documents({"status": "waiting"})
    return {"waiting_count": waiting_count}
    # python -m uvicorn main:app --reload
