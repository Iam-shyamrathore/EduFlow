import httpx
from agent_state import AgentState

# The base URL for our locally running FastAPI mock server.
TOOL_SERVER_URL = "http://127.0.0.1:8000/tools"

async def execute_tool(state: AgentState) -> dict:
    """
    Executes the selected tool by making an API call to the mock server.

    Args:
        state (AgentState): The current state of the agent's workflow.

    Returns:
        dict: A dictionary with an update for the 'tool_output' key in the state.
    """
    print("---EXECUTING TOOL---")
    
    selected_tool = state.get("selected_tool")
    extracted_parameters = state.get("extracted_parameters")

    if not selected_tool or selected_tool == "__END__":
        print("No tool selected. Skipping execution.")
        return {}
    
    if not extracted_parameters:
        print("No parameters extracted. Cannot execute tool.")
        return {"tool_output": {"error": "Parameter extraction failed."}}

    tool_url = f"{TOOL_SERVER_URL}/{selected_tool}"
    print(f"Calling tool at URL: {tool_url}")
    print(f"With parameters: {extracted_parameters}")

    async with httpx.AsyncClient() as client:
        try:
            response = await client.post(
                tool_url,
                json=extracted_parameters,
                timeout=30.0 # Add a timeout for robustness
            )
            # Raise an exception for bad status codes (4xx or 5xx)
            response.raise_for_status()
            
            tool_output = response.json()
            print(f"Tool executed successfully. Response: {tool_output}")
            
            return {"tool_output": tool_output}

        except httpx.HTTPStatusError as e:
            # Handle HTTP errors (e.g., 400, 500)
            error_message = f"HTTP error occurred: {e.response.status_code} - {e.response.text}"
            print(error_message)
            return {"tool_output": {"error": error_message}}
        except httpx.RequestError as e:
            # Handle network errors (e.g., connection refused)
            error_message = f"An error occurred while requesting {e.request.url!r}: {e}"
            print(error_message)
            return {"tool_output": {"error": error_message}}