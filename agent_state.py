from typing import List, Literal, TypedDict, Optional, Dict, Any
from pydantic import BaseModel, Field

# --- Pydantic Models for Data Validation ---
# We reuse the models from the mock server to ensure consistency.

class UserInfo(BaseModel):
    user_id: str = Field(..., example="student123")
    name: str = Field(..., example="Harry")
    grade_level: str = Field(..., example="10")
    learning_style_summary: str = Field(..., example="Prefers outlines and structured notes")
    emotional_state_summary: str = Field(..., example="Relaxed and attentive")
    mastery_level_summary: str = Field(..., example="Level 7: Proficient")

class ChatMessage(BaseModel):
    role: Literal["user", "assistant"]
    content: str


# --- The Core Agent State ---

# A TypedDict is a standard Python way to define the shape of a dictionary.
# LangGraph uses this to define the structure of the data that flows through the graph.
# Each key in this dictionary represents a piece of information our agent can work with.

class AgentState(TypedDict):
    """
    Represents the state of our AI agent's workflow.
    This state is passed between different nodes in our LangGraph.
    """
    user_info: UserInfo
    chat_history: List[ChatMessage]
    current_user_message: str

    # The name of the tool selected by the router.
    selected_tool: Literal["note-maker", "flashcard-generator", "concept-explainer", "__END__"]

    # The parameters extracted by the AI to call the selected tool.
    extracted_parameters: Optional[Dict[str, Any]]

    # The output received after calling the tool.
    tool_output: Optional[Dict[str, Any]]

    # The final, formatted response to be sent back to the user.
    final_response: Optional[str]   