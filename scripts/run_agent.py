"""
run_agent.py — Run the simple agent interactively.

Usage:
    python scripts/run_agent.py

This script:
  1. Loads environment variables from .env
  2. Builds the agent graph
  3. Lets you chat with it in a loop
  4. Every interaction is traced in LangSmith (if configured)

After running, go to https://smith.langchain.com to see the traces!
"""

import os
import sys

# Add the project root to Python's path so imports work
# (This lets us do `from agents.simple_agent import ...` from any directory)
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from dotenv import load_dotenv
from langchain_core.messages import HumanMessage

from agents.simple_agent import build_agent


def main():
    # Load .env — must happen before any LangChain/OpenAI imports use the keys
    load_dotenv()

    # Build the agent (this creates and compiles the graph)
    print("Building agent...")
    agent = build_agent()
    print("Agent ready!\n")

    # Print a quick reference
    print("=" * 50)
    print("Simple Agent — LangChain + LangGraph + LangSmith")
    print("=" * 50)
    print("Tools available: calculator")
    print("Try: 'What is 42 * 17?' or 'What's 15% of 230?'")
    print("Type 'quit' to exit.\n")

    # Check if LangSmith tracing is on
    if os.getenv("LANGSMITH_TRACING", "").lower() == "true":
        project = os.getenv("LANGSMITH_PROJECT", "default")
        print(f"LangSmith tracing: ON (project: {project})")
        print("View traces at: https://smith.langchain.com\n")
    else:
        print("LangSmith tracing: OFF (set LANGSMITH_TRACING=true in .env)\n")

    # Interactive loop
    while True:
        try:
            user_input = input("You: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nGoodbye!")
            break

        if not user_input:
            continue
        if user_input.lower() in ("quit", "exit", "q"):
            print("Goodbye!")
            break

        # Run the agent with the user's message
        # The agent expects a dict matching AgentState: {"messages": [...]}
        result = agent.invoke({"messages": [HumanMessage(content=user_input)]})

        # The result is the final state — get the last message (the agent's response)
        final_message = result["messages"][-1]
        print(f"\nAgent: {final_message.content}\n")


if __name__ == "__main__":
    main()
