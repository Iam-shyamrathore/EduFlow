# main.py
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from typing import List, Optional, Dict, Any
import json
import re

app = FastAPI(title="AI Tutor Orchestrator")

# ==================== MODELS ====================
class ChatMessage(BaseModel):
    role: str
    content: str

class UserInfo(BaseModel):
    user_id: str
    name: str
    grade_level: str
    learning_style_summary: str
    emotional_state_summary: str
    mastery_level_summary: str

class OrchestratorRequest(BaseModel):
    user_message: str
    user_info: UserInfo
    chat_history: List[ChatMessage] = []
    teaching_style: str = "direct"
    emotional_state: str = "focused"

class OrchestratorResponse(BaseModel):
    tool_selected: str
    tool_parameters: Dict[str, Any]
    extracted_context: Dict[str, Any]
    response_message: str
    confidence: float = 0.8

# ==================== TOOL SELECTOR ====================
class ToolSelector:
    def select_tool(self, message: str) -> str:
        msg = message.lower()
        
        # Pattern matching for tool selection
        if any(word in msg for word in ["note", "notes", "summarize", "summary", "outline"]):
            return "note_maker"
        elif any(word in msg for word in ["flashcard", "practice", "quiz", "test me", "memorize"]):
            return "flashcard_generator"
        elif any(word in msg for word in ["explain", "what is", "how does", "confused", "understand", "help"]):
            return "concept_explainer"
        
        # Default to explainer
        return "concept_explainer"

# ==================== PARAMETER EXTRACTOR ====================
class ParameterExtractor:
    def extract_parameters(self, tool_name: str, message: str, user_info: dict, 
                          chat_history: list, teaching_style: str, emotional_state: str) -> dict:
        msg = message.lower()
        params = {"user_info": user_info}
        
        # Extract topic and subject
        topic, subject = self._extract_topic_subject(message, chat_history)
        
        if tool_name == "note_maker":
            params.update({
                "chat_history": chat_history,
                "topic": topic or "general topic",
                "subject": subject or "general",
                "note_taking_style": self._get_note_style(teaching_style),
                "include_examples": teaching_style in ["visual", "direct"],
                "include_analogies": teaching_style == "visual"
            })
        
        elif tool_name == "flashcard_generator":
            params.update({
                "topic": topic or "general topic",
                "subject": subject or "general",
                "count": self._extract_count(message),
                "difficulty": self._infer_difficulty(message, emotional_state, user_info),
                "include_examples": True
            })
        
        elif tool_name == "concept_explainer":
            params.update({
                "chat_history": chat_history,
                "concept_to_explain": topic or "general concept",
                "current_topic": subject or "general",
                "desired_depth": self._infer_depth(user_info)
            })
        
        return params
    
    def _extract_topic_subject(self, message: str, history: list) -> tuple:
        # Simple extraction - look for key educational terms
        subjects = ["math", "calculus", "algebra", "biology", "chemistry", "physics", 
                   "history", "english", "science", "environmental science"]
        
        msg = message.lower()
        subject = next((s for s in subjects if s in msg), None)
        
        # Extract topic (words after key phrases)
        topic_patterns = [r"about (\w+)", r"with (\w+)", r"on (\w+)", r"explain (\w+)"]
        for pattern in topic_patterns:
            match = re.search(pattern, msg)
            if match:
                topic = match.group(1)
                return topic, subject
        
        # Look in chat history
        if history:
            last_msg = history[-1]["content"].lower() if history else ""
            for s in subjects:
                if s in last_msg:
                    subject = s
        
        # Extract first meaningful noun as topic
        words = msg.split()
        skip_words = ["the", "a", "an", "help", "with", "about", "explain", "need", "want", "can", "you"]
        topic = next((w for w in words if w not in skip_words and len(w) > 3), "topic")
        
        return topic, subject or "general"
    
    def _extract_count(self, message: str) -> int:
        # Look for numbers in message
        numbers = re.findall(r'\d+', message)
        if numbers:
            count = int(numbers[0])
            return min(max(count, 1), 20)  # Clamp between 1-20
        return 5  # Default
    
    def _infer_difficulty(self, message: str, emotional_state: str, user_info: dict) -> str:
        msg = message.lower()
        
        # Check for explicit difficulty
        if "easy" in msg or "simple" in msg or "basic" in msg:
            return "easy"
        if "hard" in msg or "difficult" in msg or "advanced" in msg:
            return "hard"
        if "medium" in msg:
            return "medium"
        
        # Infer from emotional state
        if emotional_state in ["anxious", "confused"]:
            return "easy"
        
        # Infer from message sentiment
        if any(word in msg for word in ["struggling", "don't understand", "confused", "help"]):
            return "easy"
        
        # Infer from mastery level
        mastery = user_info.get("mastery_level_summary", "").lower()
        if "level 1" in mastery or "level 2" in mastery or "level 3" in mastery:
            return "easy"
        elif "level 7" in mastery or "level 8" in mastery or "level 9" in mastery or "level 10" in mastery:
            return "hard"
        
        return "medium"
    
    def _infer_depth(self, user_info: dict) -> str:
        mastery = user_info.get("mastery_level_summary", "").lower()
        
        if any(f"level {i}" in mastery for i in [1, 2, 3]):
            return "basic"
        elif any(f"level {i}" in mastery for i in [4, 5, 6]):
            return "intermediate"
        elif any(f"level {i}" in mastery for i in [7, 8, 9]):
            return "advanced"
        elif "level 10" in mastery:
            return "comprehensive"
        
        return "intermediate"
    
    def _get_note_style(self, teaching_style: str) -> str:
        style_map = {
            "direct": "outline",
            "socratic": "bullet_points",
            "visual": "structured",
            "flipped_classroom": "narrative"
        }
        return style_map.get(teaching_style, "outline")

# ==================== TOOL EXECUTOR ====================
class ToolExecutor:
    def validate_and_execute(self, tool_name: str, params: dict) -> dict:
        # Basic validation
        required_fields = ["user_info"]
        
        if tool_name == "note_maker":
            required_fields.extend(["topic", "subject", "note_taking_style", "chat_history"])
        elif tool_name == "flashcard_generator":
            required_fields.extend(["topic", "subject", "count", "difficulty"])
        elif tool_name == "concept_explainer":
            required_fields.extend(["concept_to_explain", "current_topic", "desired_depth", "chat_history"])
        
        # Check required fields
        missing = [f for f in required_fields if f not in params]
        if missing:
            raise ValueError(f"Missing required parameters: {missing}")
        
        # Execute tool (mock responses)
        if tool_name == "note_maker":
            return self._mock_note_maker(params)
        elif tool_name == "flashcard_generator":
            return self._mock_flashcard_generator(params)
        elif tool_name == "concept_explainer":
            return self._mock_concept_explainer(params)
    
    def _mock_note_maker(self, params: dict) -> dict:
        topic = params["topic"]
        subject = params["subject"]
        style = params["note_taking_style"]
        
        return {
            "topic": topic,
            "title": f"Notes on {topic.title()}",
            "summary": f"Comprehensive {style} notes on {topic} in {subject}",
            "note_sections": [
                {
                    "title": "Introduction",
                    "content": f"Overview of {topic}",
                    "key_points": [f"Key concept 1", "Key concept 2", "Key concept 3"]
                },
                {
                    "title": "Main Concepts",
                    "content": f"Detailed explanation of {topic}",
                    "key_points": ["Concept A", "Concept B", "Concept C"]
                }
            ],
            "note_taking_style": style
        }
    
    def _mock_flashcard_generator(self, params: dict) -> dict:
        topic = params["topic"]
        count = params["count"]
        difficulty = params["difficulty"]
        
        flashcards = []
        for i in range(count):
            flashcards.append({
                "title": f"{topic.title()} - Card {i+1}",
                "question": f"Question {i+1} about {topic}?",
                "answer": f"Answer explaining concept {i+1}",
                "example": f"Example for concept {i+1}" if params.get("include_examples") else None
            })
        
        return {
            "flashcards": flashcards,
            "topic": topic,
            "difficulty": difficulty,
            "adaptation_details": f"Adapted for {difficulty} level"
        }
    
    def _mock_concept_explainer(self, params: dict) -> dict:
        concept = params["concept_to_explain"]
        depth = params["desired_depth"]
        
        explanations = {
            "basic": f"{concept.title()} is a fundamental concept...",
            "intermediate": f"{concept.title()} involves understanding the relationships...",
            "advanced": f"{concept.title()} represents a complex framework...",
            "comprehensive": f"{concept.title()} is a multifaceted topic requiring deep analysis..."
        }
        
        return {
            "explanation": explanations.get(depth, explanations["intermediate"]),
            "examples": [f"Example 1 of {concept}", f"Example 2 of {concept}"],
            "related_concepts": ["Related concept 1", "Related concept 2"],
            "practice_questions": [f"How does {concept} work?", f"What are the key components?"]
        }

# ==================== ORCHESTRATOR ====================
class Orchestrator:
    def __init__(self):
        self.tool_selector = ToolSelector()
        self.param_extractor = ParameterExtractor()
        self.tool_executor = ToolExecutor()
    
    def process(self, request: OrchestratorRequest) -> OrchestratorResponse:
        # Step 1: Select tool
        tool_name = self.tool_selector.select_tool(request.user_message)
        
        # Step 2: Extract parameters
        params = self.param_extractor.extract_parameters(
            tool_name=tool_name,
            message=request.user_message,
            user_info=request.user_info.dict(),
            chat_history=[msg.dict() for msg in request.chat_history],
            teaching_style=request.teaching_style,
            emotional_state=request.emotional_state
        )
        
        # Step 3: Validate and execute
        tool_response = self.tool_executor.validate_and_execute(tool_name, params)
        
        # Step 4: Format response
        response_msg = self._format_response(tool_name, tool_response)
        
        # Remove user_info and chat_history from display params
        display_params = {k: v for k, v in params.items() if k not in ["user_info", "chat_history"]}
        
        return OrchestratorResponse(
            tool_selected=tool_name,
            tool_parameters=display_params,
            extracted_context={
                "teaching_style": request.teaching_style,
                "emotional_state": request.emotional_state,
                "mastery_level": request.user_info.mastery_level_summary
            },
            response_message=response_msg,
            confidence=0.85
        )
    
    def _format_response(self, tool_name: str, tool_response: dict) -> str:
        if tool_name == "note_maker":
            sections = len(tool_response.get("note_sections", []))
            return f"✓ Created notes on '{tool_response.get('topic')}' with {sections} sections"
        elif tool_name == "flashcard_generator":
            count = len(tool_response.get("flashcards", []))
            return f"✓ Generated {count} flashcards for practice"
        elif tool_name == "concept_explainer":
            return f"✓ Explained the concept with examples and practice questions"
        return "✓ Task completed successfully"

# ==================== API ENDPOINTS ====================
orchestrator = Orchestrator()

@app.get("/")
def root():
    return {
        "message": "AI Tutor Orchestrator API",
        "version": "1.0.0",
        "endpoints": {
            "POST /orchestrate": "Main orchestration endpoint",
            "GET /health": "Health check"
        }
    }

@app.get("/health")
def health():
    return {"status": "healthy", "service": "orchestrator"}

@app.post("/orchestrate", response_model=OrchestratorResponse)
def orchestrate(request: OrchestratorRequest):
    try:
        result = orchestrator.process(request)
        return result
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

if __name__ == "__main__":
    import uvicorn
    print("🚀 Starting AI Tutor Orchestrator...")
    print("📝 API docs available at: http://localhost:8000/docs")
    uvicorn.run(app, host="0.0.0.0", port=8000)