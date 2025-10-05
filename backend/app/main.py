### FILE: backend/app/main.py
from fastapi import FastAPI

# This is the line that creates the 'app' variable uvicorn is looking for.
app = FastAPI(title="AI Tutor Orchestrator")

@app.get("/")
def read_root():
    return {"message": "Welcome to the AI Tutor Orchestrator!"}

@app.get("/health")
def health_check():
    return {"status": "ok"}