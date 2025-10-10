from fastapi import FastAPI
import uvicorn
from dotenv import load_dotenv

# Import the router from our mock server file
from tool_mock_server import router as mock_tools_router

# Load environment variables from .env file
load_dotenv()

# Create a FastAPI application instance
app = FastAPI(
    title="YoLearn.ai - AI Tutor Orchestrator",
    description="Intelligent middleware to connect a conversational AI tutor with educational tools.",
    version="0.1.0",
)

# Include the mock tool endpoints in our main application
app.include_router(mock_tools_router, prefix="/tools")

@app.get("/", tags=["Status"])
async def read_root():
    """
    Root endpoint to check the health of the service.
    """
    return {"status": "ok", "message": "Welcome to the YoLearn.ai AI Tutor Orchestrator!"}

# It's a good practice to run the server using a command-line tool like uvicorn,
# but this block allows for direct execution of the script for simple testing.
if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)