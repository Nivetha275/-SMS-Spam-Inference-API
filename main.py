
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from app.model import predict_message

app = FastAPI(
    title="SMS Spam Detection API",
    description="Real-Time ML Inference REST API",
    version="1.0.0"
)

class SMSRequest(BaseModel):
    message: str = Field(min_length=1, max_length=5000)

@app.get("/")
def home():
    return {"message": "SMS Spam Detection API is running"}

@app.get("/health")
def health():
    return {"status": "healthy"}

@app.post("/predict")
def predict(request: SMSRequest):
    try:
        return predict_message(request.message)
    except Exception:
        raise HTTPException(
            status_code=500,
            detail="Prediction failed. Check model files."
        )
