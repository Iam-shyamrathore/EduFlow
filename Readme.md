# YoLearn.ai - Autonomous AI Tutor Orchestrator

This project is an intelligent middleware orchestrator built for the **Yophoria Innovation Challenge**. It acts as the "brain" between a conversational AI tutor and a suite of educational tools, autonomously understanding student needs, extracting parameters from natural language, and executing the appropriate tools.

This MVP demonstrates a "Hybrid Agent System" architecture using Python, FastAPI, and LangGraph.

## Core Features

-   **Intelligent Tool Routing**: Analyzes conversation context to decide which educational tool to use (Note Maker, Flashcard Generator, Concept Explainer).
-   **Autonomous Parameter Extraction**: Uses a Large Language Model (Gemini 2.5 Flash) to intelligently extract and infer all required parameters for a tool's API call directly from the conversation.
-   **Stateful Agentic Workflow**: Leverages LangGraph to create a robust, multi-step agent that manages the entire process from request to response.
-   **Mock Tool Environment**: Includes a built-in mock server that simulates the educational tools, allowing for complete end-to-end testing.
-   **Scalable Architecture**: The LangGraph design allows for easy addition of new tools and more complex logic paths in the future.

## Tech Stack

-   **Backend**: Python with FastAPI
-   **AI Agent Framework**: LangGraph & LangChain
-   **LLM**: Google Gemini 2.5 Flash (via `gemini-1.5-flash-latest` API identifier)
-   **API Testing**: Uvicorn & FastAPI Swagger UI

## Project Structure

```
.
├── .env                  # For storing API keys
├── .gitignore            # Git ignore file
├── agent_orchestrator.py # The main LangGraph workflow assembly
├── agent_parameter_extractor.py # AI agent for extracting tool parameters
├── agent_router.py       # AI agent for selecting the correct tool
├── agent_state.py        # Defines the central data structure (AgentState)
├── agent_tool_executor.py # Node for calling the tool APIs
├── main.py               # Main FastAPI application and API endpoints
├── README.md             # This file
├── requirements.txt      # Python dependencies
└── tool_mock_server.py   # FastAPI router for the mock educational tools
```

## Setup and Installation

1.  **Clone the repository:**
    ```bash
    git clone <your-repo-url>
    cd <your-repo-folder>
    ```

2.  **Create a virtual environment:**
    ```bash
    python -m venv venv
    ```
    * On macOS/Linux: `source venv/bin/activate`
    * On Windows: `venv\Scripts\activate`

3.  **Install dependencies:**
    ```bash
    pip install -r requirements.txt
    ```

4.  **Set up your environment variables:**
    -   Create a file named `.env` in the root of the project.
    -   Add your Google Gemini API key to it:
        ```
        GOOGLE_API_KEY="YOUR_GEMINI_API_KEY_HERE"
        ```

## How to Run

1.  **Start the FastAPI server:**
    ```bash
    uvicorn main:app --reload
    ```
    The server will be running on `http://127.0.0.1:8000`.

2.  **Access the API Documentation:**
    -   Open your web browser and navigate to `http://127.0.0.1:8000/docs`.

3.  **Test the Orchestrator:**
    -   In the Swagger UI, find the `/invoke` endpoint under the "Orchestrator" tag.
    -   Click "Try it out".
    -   Use the JSON payload below to test the flashcard generator functionality. You can change the `current_user_message` to test other tools.
    -   Click "Execute". You will see the agent's final response in the response body.

    **Example Request Body:**
    ```json
    {
      "user_info": {
        "user_id": "student456",
        "name": "Priya",
        "grade_level": "9",
        "learning_style_summary": "Loves reading and making bullet-point lists.",
        "emotional_state_summary": "Curious and engaged.",
        "mastery_level_summary": "Level 4: Building foundational knowledge"
      },
      "chat_history": [
        {
          "role": "user",
          "content": "Hey there!"
        },
        {
          "role": "assistant",
          "content": "Hi! How can I help with your studies today?"
        }
      ],
      "current_user_message": "I need some flashcards to help me study photosynthesis for my biology class. Maybe 5 of them?"
    }
    ```

## Final Git Commit

After creating the README, this is your final commit before submission.

```bash
git add .
git commit -m "docs: create comprehensive README for project submission"
```