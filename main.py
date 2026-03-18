# Importing required modules
from langchain_core.messages import HumanMessage   # For handling user messages
from langchain_openai import ChatOpenAI           # OpenAI chat model
from langchain.tools import tool                  # Decorator to define tools
from langgraph.prebuilt import create_react_agent # To create ReAct agent
from dotenv import load_dotenv                    # To load environment variables

# Load environment variables from .env file (like API keys)
load_dotenv()

# Define a calculator tool
@tool
def calculator(a: float, b: float) -> str:
    """Useful for performing basic arithmetic calculations with numbers"""
    print("Tool has been called.")  # Debug message to check if tool is used
    return f"The sum of {a} and {b} is {a + b}"  # Return addition result

# Define a greeting tool
@tool
def say_hello(name: str) -> str:
    """Useful for greeting a user"""
    print("Tool has been called.")  # Debug message
    return f"Hello {name}, I hope you are well today"  # Return greeting message

# Main function where program execution starts
def main():
    model = ChatOpenAI(temperature=0)  # Initialize model (0 = more accurate, less random)
    tools = [calculator, say_hello]    # List of tools available to agent

    # Create agent that can think (ReAct) and use tools
    agent_executor = create_react_agent(model, tools)

    # Display welcome messages
    print("Welcome! I'm your PythonAI assistant. Type 'quit' to exit.")
    print("You can ask me to perform calculations or chat with me.")

    # Infinite loop for continuous interaction
    while True:
        user_input = input("\nYou: ").strip()  # Take input from user

        # Exit condition
        if user_input == "quit":
            break

        print("\nAssistant: ", end="")  # Print assistant label

        # Stream response from agent (chunk by chunk)
        for chunk in agent_executor.stream(
            {"messages": [HumanMessage(content=user_input)]}  # Send user input
        ):
            # Check if response contains agent messages
            if "agent" in chunk and "messages" in chunk["agent"]:
                for message in chunk["agent"]["messages"]:
                    print(message.content, end="")  # Print response in real-time

        print()  # Print newline after response

# Entry point of the program
if __name__ == "__main__":
    main()  # Call main function