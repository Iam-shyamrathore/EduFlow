import os
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import ChatPromptTemplate
from langchain.chains.openai_functions import create_structured_output_runnable

# We can reuse the Pydantic models from our mock server definition for consistency.
from tool_mock_server import NoteMakerInput, FlashcardGeneratorInput, ConceptExplainerInput

from agent_state import AgentState

# A mapping from the tool names to their corresponding input schemas (Pydantic models).
# This allows us to dynamically select the correct schema for the chosen tool.
TOOL_SCHEMAS = {
    "note-maker": NoteMakerInput,
    "flashcard-generator": FlashcardGeneratorInput,
    "concept-explainer": ConceptExplainerInput,
}

def get_llm():
    """Initializes and returns the Gemini LLM instance."""
    if not os.getenv("GOOGLE_API_KEY"):
        raise ValueError("GOOGLE_API_KEY not found. Please set it in your .env file.")
    # We use a powerful model here as parameter extraction can be complex.
    return ChatGoogleGenerativeAI(model="gemini-1.5-pro-latest", temperature=0)

def create_parameter_extractor_runnable(tool_name: str):
    """
    Creates a runnable chain that extracts parameters for a given tool.

    Args:
        tool_name (str): The name of the tool to extract parameters for.

    Returns:
        A runnable chain that takes conversation context and returns structured parameters.
    """
    
    # Get the corresponding Pydantic schema for the tool.
    schema = TOOL_SCHEMAS[tool_name]
    llm = get_llm()

    # The system message is the instruction for the LLM.
    # It explains its role, the context it will receive, and the output format it MUST produce.
    system_message = f"""You are an expert AI assistant. Your task is to extract information from the user's message, chat history, and user profile to fill the parameters for the `{tool_name}` tool.

You have been provided with the following context:
- The user's most recent message.
- The recent chat history.
- A JSON object containing the student's profile information (`user_info`).

You must extract the parameters required by the tool's schema and return them as a single, valid JSON object.
The `user_info` and `chat_history` fields must be passed through directly from the input.
For other fields, infer values from the conversation if they are not explicitly mentioned. For example, if a user says they are "struggling", you can infer a "beginner" or "easy" difficulty.
If a required parameter is missing and cannot be inferred, ask a clarifying question. However, for this MVP, prioritize intelligent inference.
"""

    prompt = ChatPromptTemplate.from_messages(
        [
            ("system", system_message),
            ("user", "User Message: {input}\n\nChat History:\n{chat_history}\n\nUser Info:\n{user_info_json}"),
        ]
    )

    # This special function from LangChain creates a chain that forces the LLM's
    # output to conform to the provided Pydantic schema.
    extractor_runnable = create_structured_output_runnable(
        output_schema=schema, llm=llm, prompt=prompt
    )
    
    return extractor_runnable

def extract_tool_parameters(state: AgentState) -> dict:
    """
    Extracts parameters for the tool selected by the router.

    Args:
        state (AgentState): The current state of the agent's workflow.

    Returns:
        dict: A dictionary with an update for the 'extracted_parameters' key in the state.
    """
    print("---EXTRACTING TOOL PARAMETERS---")
    
    selected_tool = state.get("selected_tool")
    if not selected_tool or selected_tool == "__END__":
        print("No tool selected. Skipping parameter extraction.")
        return {}

    print(f"Tool selected: '{selected_tool}'. Preparing to extract parameters.")

    # Create the specific extractor for the selected tool.
    extractor = create_parameter_extractor_runnable(selected_tool)
    
    # Format the input for the extractor chain.
    chat_history_formatted = "\n".join([f"{msg.role}: {msg.content}" for msg in state['chat_history']])
    user_info_json_str = state['user_info'].json()

    # Invoke the chain to get the parameters.
    extracted_params_obj = extractor.invoke({
        "input": state['current_user_message'],
        "chat_history": chat_history_formatted,
        "user_info_json": user_info_json_str,
    })

    # The output of the chain is a Pydantic object. We convert it to a dict for our state.
    extracted_params_dict = extracted_params_obj.dict()
    
    print(f"Successfully extracted parameters: {extracted_params_dict}")

    return {"extracted_parameters": extracted_params_dict}