import os
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import ChatPromptTemplate
from langchain.chains.openai_functions import create_structured_output_runnable

from tool_mock_server import NoteMakerInput, FlashcardGeneratorInput, ConceptExplainerInput
from agent_state import AgentState

TOOL_SCHEMAS = {
    "note-maker": NoteMakerInput,
    "flashcard-generator": FlashcardGeneratorInput,
    "concept-explainer": ConceptExplainerInput,
}

def get_llm():
    """Initializes and returns the Gemini LLM instance."""
    if not os.getenv("GOOGLE_API_KEY"):
        raise ValueError("GOOGLE_API_KEY not found. Please set it in your .env file.")
    return ChatGoogleGenerativeAI(model="gemini-1.5-flash-latest", temperature=0)

def create_parameter_extractor_runnable(tool_name: str):
    """
    Creates a runnable chain that extracts parameters for a given tool.
    """
    schema = TOOL_SCHEMAS[tool_name]
    llm = get_llm()

    # --- THIS IS THE UPGRADED PROMPT ---
    system_message = f"""You are an expert AI assistant acting as the brain for an autonomous tutor.
Your task is to analyze the student's request and profile to fill the parameters for the `{tool_name}` tool.

You MUST use the student's profile (`user_info`) to make intelligent, personalized decisions:
1.  **Mastery Level**: Use the `mastery_level_summary` to determine the `difficulty` or `desired_depth`. A "Level 1-3" implies 'easy' or 'basic'. "Level 4-6" implies 'medium' or 'intermediate'. "Level 7+" implies 'hard' or 'advanced'.
2.  **Learning Style**: Use the `learning_style_summary` to influence boolean flags. If a student is a "Visual learner", you should strongly consider setting `include_examples` or `include_analogies` to `true`. If they prefer "structured notes", the `note_taking_style` should be 'outline' or 'structured'.
3.  **Emotional State**: Use the `emotional_state_summary` to adapt the content. If the student is "Anxious" or "Confused", you MUST simplify the request (e.g., request 'easy' difficulty, 'basic' depth) to avoid overwhelming them. If they are "Focused", you can stick to the inferred difficulty or even increase it slightly.

You have been provided with the following context:
- The user's most recent message.
- The recent chat history.
- A JSON object with the student's profile information (`user_info`).

You must extract and infer all parameters for the tool and return them as a single, valid JSON object. The `user_info` and `chat_history` fields must be passed through directly.
"""

    prompt = ChatPromptTemplate.from_messages(
        [
            ("system", system_message),
            ("user", "User Message: {input}\n\nChat History:\n{chat_history}\n\nUser Info:\n{user_info_json}"),
        ]
    )
    
    extractor_runnable = create_structured_output_runnable(
        output_schema=schema, llm=llm, prompt=prompt
    )
    
    return extractor_runnable

def extract_tool_parameters(state: AgentState) -> dict:
    """
    Extracts parameters for the tool selected by the router.
    """
    print("---EXTRACTING & INFERRING TOOL PARAMETERS (ENHANCED)---")
    
    selected_tool = state.get("selected_tool")
    if not selected_tool or selected_tool == "__END__":
        print("No tool selected. Skipping parameter extraction.")
        return {}

    print(f"Tool selected: '{selected_tool}'. Preparing to extract parameters with educational context.")

    extractor = create_parameter_extractor_runnable(selected_tool)
    
    chat_history_formatted = "\n".join([f"{msg.role}: {msg.content}" for msg in state['chat_history']])
    user_info_json_str = state['user_info'].json()

    extracted_params_obj = extractor.invoke({
        "input": state['current_user_message'],
        "chat_history": chat_history_formatted,
        "user_info_json": user_info_json_str,
    })

    extracted_params_dict = extracted_params_obj.dict()
    
    print(f"Successfully extracted parameters with context: {extracted_params_dict}")

    return {"extracted_parameters": extracted_params_dict}