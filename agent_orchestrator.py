import json
from langgraph.graph import StateGraph, END
from agent_state import AgentState

# Import the node functions we've created
from agent_router import route_tools
from agent_parameter_extractor import extract_tool_parameters
from agent_tool_executor import execute_tool

def format_final_response(state: AgentState) -> dict:
    """
    Formats the final response into a clean, human-readable Markdown format.
    This is the last step before the workflow ends.
    """
    print("---FORMATTING DEMO-READY RESPONSE---")
    
    selected_tool = state.get("selected_tool")
    tool_output = state.get("tool_output")
    user_info = state.get("user_info")

    final_response = ""

    if selected_tool == "__END__":
        final_response = f"Hello {user_info.name}! It seems like you're just chatting. How can I help you with your studies today?"
    elif tool_output and "error" not in tool_output:
        final_response = f"Of course, {user_info.name}! I've used the {selected_tool.replace('_', ' ')} tool for you. Here are the results:\n\n"
        
        # --- Custom Formatting for Each Tool ---
        if selected_tool == "note-maker":
            final_response += f"### {tool_output.get('title', 'Notes')}\n\n"
            final_response += f"**Summary:** {tool_output.get('summary', '')}\n\n"
            for section in tool_output.get('note_sections', []):
                final_response += f"**{section.get('title', '')}**\n"
                final_response += f"{section.get('content', '')}\n"
                if section.get('key_points'):
                    final_response += "- **Key Points:**\n"
                    for point in section.get('key_points', []):
                        final_response += f"  - {point}\n"
                final_response += "\n"

        elif selected_tool == "flashcard-generator":
            final_response += f"### Flashcards for {tool_output.get('topic', '')} ({tool_output.get('difficulty')})\n\n"
            for i, card in enumerate(tool_output.get('flashcards', [])):
                final_response += f"**Flashcard {i+1} of {len(tool_output.get('flashcards', []))}**\n"
                final_response += f"- **Q:** {card.get('question', '')}\n"
                final_response += f"- **A:** {card.get('answer', '')}\n\n"
            final_response += f"_{tool_output.get('adaptation_details', '')}_"

        elif selected_tool == "concept-explainer":
            final_response += f"### Explanation\n\n"
            final_response += f"{tool_output.get('explanation', 'No explanation available.')}\n\n"
            if tool_output.get('examples'):
                final_response += "**Examples:**\n"
                for ex in tool_output.get('examples', []):
                    final_response += f"- {ex}\n"
        else:
             # Fallback for any other tool
             final_response += f"```json\n{json.dumps(tool_output, indent=2)}\n```"

    else:
        error_message = tool_output.get("error") if tool_output else "an unknown error occurred."
        final_response = (
            f"I'm sorry, {user_info.name}, I tried to use the {selected_tool.replace('_', ' ')} tool, but I encountered an error: {error_message}\n"
            "Could you please clarify your request?"
        )
    
    print(f"Final response for user:\n{final_response}")
    return {"final_response": final_response}


# --- Define the Graph (No changes here) ---

workflow = StateGraph(AgentState)
workflow.add_node("router", route_tools)
workflow.add_node("parameter_extractor", extract_tool_parameters)
workflow.add_node("tool_executor", execute_tool)
workflow.add_node("response_formatter", format_final_response)
workflow.set_entry_point("router")

def should_continue(state: AgentState) -> str:
    if state.get("selected_tool") == "__END__":
        return "end_conversation"
    else:
        return "extract_parameters"

workflow.add_conditional_edges(
    "router",
    should_continue,
    {
        "extract_parameters": "parameter_extractor",
        "end_conversation": "response_formatter",
    },
)

workflow.add_edge("parameter_extractor", "tool_executor")
workflow.add_edge("tool_executor", "response_formatter")
workflow.add_edge("response_formatter", END)
app = workflow.compile()
print("LangGraph orchestrator (ENHANCED) has been compiled successfully.")