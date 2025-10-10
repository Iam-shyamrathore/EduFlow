from fastapi import APIRouter, Body
from pydantic import BaseModel, Field
from typing import List, Literal

# Create an APIRouter instance. This helps organize our endpoints.
# We will include this router in our main FastAPI app.
router = APIRouter()

# --- Pydantic Models for Input Validation ---
# These models ensure that any request sent to our mock tools
# matches the exact schema specified in the project documentation.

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

# --- Tool-Specific Input Models ---

class NoteMakerInput(BaseModel):
    user_info: UserInfo
    chat_history: List[ChatMessage]
    topic: str = Field(..., example="Water Cycle")
    subject: str = Field(..., example="Environmental Science")
    note_taking_style: Literal["outline", "bullet_points", "narrative", "structured"]
    include_examples: bool = Field(default=True)
    include_analogies: bool = Field(default=False)

class FlashcardGeneratorInput(BaseModel):
    user_info: UserInfo
    topic: str = Field(..., example="Photosynthesis")
    count: int = Field(..., ge=1, le=20, example=5)
    difficulty: Literal["easy", "medium", "hard"]
    subject: str = Field(..., example="Biology")
    include_examples: bool = Field(default=True)

class ConceptExplainerInput(BaseModel):
    user_info: UserInfo
    chat_history: List[ChatMessage]
    concept_to_explain: str = Field(..., example="photosynthesis")
    current_topic: str = Field(..., example="biology")
    desired_depth: Literal["basic", "intermediate", "advanced", "comprehensive"]


# --- Mock Tool Endpoints ---

@router.post("/note-maker", tags=["Mock Educational Tools"])
async def mock_note_maker(data: NoteMakerInput = Body(...)):
    """
    Mock endpoint for the Note Maker Tool.
    It validates the input against the NoteMakerInput model and returns a fixed successful response.
    """
    return {
        "topic": data.topic,
        "title": f"Comprehensive Notes on {data.topic}",
        "summary": "This is a brief overview of the generated notes content...",
        "note_sections": [
            {
                "title": "Introduction",
                "content": "Detailed content for the introduction section.",
                "key_points": ["Key point 1", "Key point 2"],
                "examples": ["Example illustrating the concept."],
                "analogies": []
            }
        ],
        "note_taking_style": data.note_taking_style
    }

@router.post("/flashcard-generator", tags=["Mock Educational Tools"])
async def mock_flashcard_generator(data: FlashcardGeneratorInput = Body(...)):
    """
    Mock endpoint for the Flashcard Generator Tool.
    Validates input and returns a fixed set of flashcards.
    """
    flashcards = []
    for i in range(data.count):
        flashcards.append({
            "title": f"Flashcard {i+1}",
            "question": f"What is a key aspect of {data.topic}?",
            "answer": f"This is the detailed answer for flashcard {i+1}.",
            "example": "An optional example to clarify the answer."
        })
    return {
        "flashcards": flashcards,
        "topic": data.topic,
        "difficulty": data.difficulty,
        "adaptation_details": f"Flashcards adapted for a student with {data.user_info.learning_style_summary}."
    }

@router.post("/concept-explainer", tags=["Mock Educational Tools"])
async def mock_concept_explainer(data: ConceptExplainerInput = Body(...)):
    """
    Mock endpoint for the Concept Explainer Tool.
    Validates input and returns a fixed explanation.
    """
    return {
        "explanation": f"This is a {data.desired_depth} explanation of {data.concept_to_explain} within the context of {data.current_topic}.",
        "examples": ["Here is a practical example.", "Here is another example."],
        "related_concepts": ["Related Concept A", "Related Concept B"],
        "practice_questions": ["What is...? How does...?"]
    }