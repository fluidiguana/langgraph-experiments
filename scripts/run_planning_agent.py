"""
run_planning_agent.py — Run the Plan → Act → Critique agent interactively.

Usage:
    python scripts/run_planning_agent.py

This agent works in three phases you can watch:
  [PLAN]     — breaks your question into steps
  [ACT]      — executes the plan (may use tools)
  [CRITIQUE] — reviews the answer, may ask for revisions

Compare to run_agent.py (simple ReAct) to see the difference.
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from dotenv import load_dotenv
from langchain_core.messages import HumanMessage, AIMessage

from agents.planning_agent import build_planning_agent, get_text


def main():
    load_dotenv()

    print("Building planning agent...")
    agent = build_planning_agent()
    print("Agent ready!\n")

    print("=" * 55)
    print("Planning Agent — Plan → Act → Critique")
    print("=" * 55)
    print("Tools available: calculator")
    print("Try: 'What is 15% tip on $85 split 3 ways?'")
    print("Type 'quit' to exit.\n")

    if os.getenv("LANGSMITH_TRACING", "").lower() == "true":
        project = os.getenv("LANGSMITH_PROJECT", "default")
        print(f"LangSmith tracing: ON (project: {project})")
        print("View traces at: https://smith.langchain.com\n")
    else:
        print("LangSmith tracing: OFF (set LANGSMITH_TRACING=true in .env)\n")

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

        # Run the agent
        result = agent.invoke({"messages": [HumanMessage(content=user_input)]})

        # Walk through all messages to show the agent's thinking process
        print()
        for msg in result["messages"]:
            if isinstance(msg, AIMessage) and msg.content:
                content = get_text(msg.content)

                # Labeled messages from our nodes show the phase
                if content.startswith("[PLAN]"):
                    print(f"--- PLAN ---\n{content[6:].strip()}\n")
                elif content.startswith("[CRITIQUE]"):
                    print(f"--- CRITIQUE ---\n{content[10:].strip()}\n")
                elif not content.startswith("["):
                    # This is the actor's final response
                    print(f"--- ANSWER ---\n{content}\n")

        print()


if __name__ == "__main__":
    main()
