import os
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.pydantic_v1 import BaseModel, Field
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.messages import HumanMessage, AIMessage

from agent_state import AgentState

# --- Tool Definitions for the Router ---
class NoteMakerTool(BaseModel):
    """Call this tool to generate detailed notes on a specific topic for a student."""
    pass

class FlashcardGeneratorTool(BaseModel):
    """Call this tool to create a set of flashcards for studying a topic."""
    pass

class ConceptExplainerTool(BaseModel):
    """Call this tool to explain a specific concept, theory, or idea in simple terms."""
    pass

class NoTool(BaseModel):
    """Call this tool when no specific educational tool is needed and a simple chat response is sufficient."""
    pass

def get_llm():
    """Initializes and returns the Gemini LLM instance."""
    if not os.getenv("GOOGLE_API_KEY"):
        raise ValueError("GOOGLE_API_KEY not found in environment variables. Please set it in your .env file.")

    # Using Gemini 2.5 Flash - best balance of performance and speed
    # For maximum performance, use "gemini-2.5-pro-latest"
    # For fastest/lightest, use "gemini-2.5-flash-lite-latest"
    return ChatGoogleGenerativeAI(model="gemini-2.5-flash", temperature=0)

def create_router():
    """Creates the router logic as a runnable chain."""
    tools = [NoteMakerTool, FlashcardGeneratorTool, ConceptExplainerTool, NoTool]
    llm = get_llm()
    llm_with_tools = llm.bind_tools(tools)

    system_message = """You are an expert AI agent router for a student tutoring system.
Your job is to analyze the user's message and the conversation history to determine which educational tool is most appropriate.
Based on the user's intent, select one of the following tools.
Do not attempt to answer the user's question directly. Your sole responsibility is to route to the correct tool."""

    prompt = ChatPromptTemplate.from_messages(
        [
            ("system", system_message),
            ("placeholder", "{chat_history}"),
            ("user", "{input}"),
        ]
    )
    router_runnable = prompt | llm_with_tools
    return router_runnable


def route_tools(state: AgentState) -> dict:
    """
    Determines which tool to use based on the user's latest message and chat history.
    """
    print("---ROUTING TO TOOL---")
    
    router = create_router()
    
    chat_history_messages = []
    for msg in state['chat_history']:
        if msg.role == 'user':
            chat_history_messages.append(HumanMessage(content=msg.content))
        else:
            chat_history_messages.append(AIMessage(content=msg.content))
    
    tool_choice = router.invoke({
        "input": state['current_user_message'],
        "chat_history": chat_history_messages
    })
    
    selected_tool_name = "__END__"

    if tool_choice.tool_calls:
        first_tool_call = tool_choice.tool_calls[0]
        tool_name = first_tool_call['name']
        
        if tool_name == NoteMakerTool.__name__:
            selected_tool_name = "note-maker"
            print("Router conclusion: Select tool 'note-maker'.")
        elif tool_name == FlashcardGeneratorTool.__name__:
            selected_tool_name = "flashcard-generator"
            print("Router conclusion: Select tool 'flashcard-generator'.")
        elif tool_name == ConceptExplainerTool.__name__:
            selected_tool_name = "concept-explainer"
            print("Router conclusion: Select tool 'concept-explainer'.")
        else:
            print("Router conclusion: No specific tool needed. Ending.")
    else:
        print("Router conclusion: No tool call made by LLM. Ending.")

    return {"selected_tool": selected_tool_name}