import os
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.pydantic_v1 import BaseModel, Field
from langchain_core.prompts import ChatPromptTemplate
from langchain.chains.openai_functions import create_structured_output_runnable

from agent_state import AgentState, ChatMessage

# --- Tool Definitions for the Router ---
# These are not the full tool schemas, just simple descriptions for the router LLM.
# The purpose is to give the LLM enough information to make a choice.

class NoteMakerTool(BaseModel):
    """Call this tool to generate detailed notes on a specific topic for a student."""
    pass # No parameters needed for routing, just the decision to use it.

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
    # Ensure you have GOOGLE_API_KEY set in your .env file
    if not os.getenv("GOOGLE_API_KEY"):
        raise ValueError("GOOGLE_API_KEY not found in environment variables. Please set it in your .env file.")
    
    # We use gemini-1.5-flash as it's fast and capable for this routing task.
    return ChatGoogleGenerativeAI(model="gemini-1.5-flash", temperature=0)


def create_router():
    """Creates the router logic as a runnable chain."""
    
    # The list of tools the router can choose from.
    tools = [NoteMakerTool, FlashcardGeneratorTool, ConceptExplainerTool, NoTool]
    
    llm = get_llm()
    
    # Bind the tools to the LLM. This makes the LLM "tool-aware".
    llm_with_tools = llm.bind_tools(tools)

    # The system message primes the LLM to act as a router.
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

    # Create the runnable chain that will process the input and select a tool.
    router_runnable = prompt | llm_with_tools
    return router_runnable


# This is the function that will be called as a node in our LangGraph.
def route_tools(state: AgentState) -> dict:
    """
    Determines which tool to use based on the user's latest message and chat history.

    Args:
        state (AgentState): The current state of the agent's workflow.

    Returns:
        dict: A dictionary with an update for the 'selected_tool' key in the state.
    """
    print("---ROUTING TO TOOL---")
    
    router = create_router()
    
    # Format the chat history for the prompt
    chat_history_messages = [f"{msg.role}: {msg.content}" for msg in state['chat_history']]
    
    # Invoke the router with the current state.
    tool_choice = router.invoke({
        "input": state['current_user_message'],
        "chat_history": "\n".join(chat_history_messages)
    })
    
    selected_tool_name = "__END__" # Default to ending if no tool is chosen

    if tool_choice.tool_calls:
        # The LLM made a choice. Let's see what it was.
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
        # If 'NoTool' was selected, we stick with the default '__END__'
        else:
             print("Router conclusion: No specific tool needed. Ending.")

    else:
        # The LLM couldn't decide or no tool was appropriate.
        print("Router conclusion: No tool call made by LLM. Ending.")

    # Update the state with the router's decision.
    return {"selected_tool": selected_tool_name}