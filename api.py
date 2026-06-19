from fastapi import FastAPI
from ultralytics import YOLO

app = FastAPI()

model = YOLO("yolov8n.pt")

@app.get("/")
def home():

    return {
        "message": "YOLO API Running"
    }

@app.get("/predict")
def predict():

    results = model(
        "test.jpg"
    )

    return {
        "status": "success"
    }