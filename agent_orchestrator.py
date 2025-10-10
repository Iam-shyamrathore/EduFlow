import json
from langgraph.graph import StateGraph, END
from agent_state import AgentState

# Import the node functions we've created
from agent_router import route_tools
from agent_parameter_extractor import extract_tool_parameters
from agent_tool_executor import execute_tool

def format_final_response(state: AgentState) -> dict:
    """
    Formats the final response based on the tool output or lack thereof.
    This is the last step before the workflow ends.
    """
    print("---FORMATTING FINAL RESPONSE---")
    
    selected_tool = state.get("selected_tool")
    tool_output = state.get("tool_output")

    if selected_tool == "__END__":
        final_response = "It seems like you're just chatting. How can I help you with your studies today?"
    elif tool_output and "error" not in tool_output:
        # If there's a successful tool output, format it nicely.
        final_response = (
            f"I have successfully used the {selected_tool.replace('_', ' ')} tool for you.\n"
            "Here is the result:\n\n"
            f"{json.dumps(tool_output, indent=2)}"
        )
    else:
        # Handle cases where a tool was supposed to run but failed.
        error_message = tool_output.get("error") if tool_output else "an unknown error occurred."
        final_response = (
            f"I'm sorry, I tried to use the {selected_tool.replace('_', ' ')} tool, but I encountered an error: {error_message}\n"
            "Could you please clarify your request?"
        )
    
    print(f"Final response for user:\n{final_response}")
    return {"final_response": final_response}


# --- Define the Graph ---

# 1. Initialize the StateGraph with our AgentState structure.
workflow = StateGraph(AgentState)

# 2. Add the nodes to the graph. Each node is a function we've defined.
workflow.add_node("router", route_tools)
workflow.add_node("parameter_extractor", extract_tool_parameters)
workflow.add_node("tool_executor", execute_tool)
workflow.add_node("response_formatter", format_final_response)

# 3. Define the edges that connect the nodes.

# The entry point of our graph is the router.
workflow.set_entry_point("router")

# After the router, we have a conditional branch.
def should_continue(state: AgentState) -> str:
    """
    Conditional logic to decide the next step after the router.
    """
    if state.get("selected_tool") == "__END__":
        # If the router decided no tool is needed, we go directly to the formatter.
        return "end_conversation"
    else:
        # Otherwise, we proceed with parameter extraction.
        return "extract_parameters"

workflow.add_conditional_edges(
    "router",
    should_continue,
    {
        "extract_parameters": "parameter_extractor",
        "end_conversation": "response_formatter",
    },
)

# These are direct edges. After one node finishes, the next one starts.
workflow.add_edge("parameter_extractor", "tool_executor")
workflow.add_edge("tool_executor", "response_formatter")

# The final node connects to the special END state, terminating the graph execution.
workflow.add_edge("response_formatter", END)


# 4. Compile the graph into a runnable application.
app = workflow.compile()
print("LangGraph orchestrator has been compiled successfully.")