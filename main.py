import uuid

from fastapi import FastAPI
from pydantic import BaseModel

from classifier import classify
from log_config import configure_logging

configure_logging()

app = FastAPI(title="CIRM AI Classification Service")


class ServiceRequestClassificationRequest(BaseModel):
    text: str


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/classify")
def classify_service_request(request: ServiceRequestClassificationRequest):
    request_id = str(uuid.uuid4())
    return classify(request.text, request_id=request_id)
