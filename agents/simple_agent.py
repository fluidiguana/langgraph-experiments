"""
simple_agent.py — A minimal agent built with LangGraph.

THE BIG PICTURE:
This file defines an agent as a STATE GRAPH. If you've ever drawn a flowchart
for a process, that's exactly what this is — but in code.

The flow looks like this:

    START → [call_model] → should we use a tool? → YES → [call_tool] → back to [call_model]
                                                   → NO  → END

Each box is a "node" (a function that does something).
Each arrow is an "edge" (a transition rule).

The "state" is a dict that flows through the graph, accumulating messages
as the agent thinks, acts, and responds.

WHY LANGGRAPH?
LangChain gives you building blocks (LLMs, tools, prompts).
LangGraph gives you explicit control over HOW those blocks connect.
Instead of a magic "agent loop" you can't see inside, you define every
node and edge yourself. This makes the agent auditable and debuggable.
"""

from typing import Annotated
from typing_extensions import TypedDict

from langchain_anthropic import ChatAnthropic
from langchain_core.messages import SystemMessage, HumanMessage, BaseMessage
from langgraph.graph import StateGraph, END
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode

from tools.math_tool import calculator


# =============================================================
# STEP 1: Define the State
# =============================================================
# State is just a TypedDict — a dictionary with known keys.
# The "messages" key holds the conversation history.
#
# The `Annotated[..., add_messages]` part tells LangGraph:
#   "When a node returns new messages, APPEND them to the list
#    instead of replacing it."
#
# This is how the conversation accumulates over multiple turns.


class AgentState(TypedDict):
    messages: Annotated[list[BaseMessage], add_messages]


# =============================================================
# STEP 2: Configure the LLM + Tools
# =============================================================
# We create an LLM (Claude Haiku 3.5 — cheap and fast for learning)
# and "bind" our tools to it. Binding tells the LLM what tools
# exist and lets it output "tool calls" in its responses.

TOOLS = [calculator]

llm = ChatAnthropic(
    model="claude-haiku-4-5-20251001",  # Fast + cheap (~$0.80/1M input tokens)
    temperature=0,                       # Deterministic output — easier to test and debug
)

# bind_tools() gives the LLM the tool schemas so it knows what it can call
llm_with_tools = llm.bind_tools(TOOLS)

# The system prompt shapes the agent's personality and behavior.
# This is the single most important lever you have as a PM/builder.
SYSTEM_PROMPT = """You are a helpful assistant with access to a calculator tool.

When asked a math question, use the calculator tool to compute the answer.
Always show your reasoning, then give the final answer clearly.

Keep responses concise and direct."""


# =============================================================
# STEP 3: Define the Nodes (the "boxes" in the flowchart)
# =============================================================

def call_model(state: AgentState) -> dict:
    """
    Node: Ask the LLM what to do next.

    This is the "thinking" step. The LLM looks at the conversation so far
    and either:
      (a) decides to call a tool (returns a message with tool_calls), or
      (b) decides to respond to the user (returns a regular message)
    """
    messages = state["messages"]

    # Prepend the system prompt so the LLM always has its instructions
    full_messages = [SystemMessage(content=SYSTEM_PROMPT)] + messages

    # Call the LLM — this is where the actual API call happens
    response = llm_with_tools.invoke(full_messages)

    # Return the new message to be added to state
    return {"messages": [response]}


# For the tool-calling node, LangGraph has a built-in helper.
# ToolNode automatically looks at the last message's tool_calls,
# runs the matching tool functions, and returns the results.
tool_node = ToolNode(TOOLS)


# =============================================================
# STEP 4: Define the Edges (the "arrows" in the flowchart)
# =============================================================

def should_continue(state: AgentState) -> str:
    """
    Edge: Decide where to go after the model responds.

    This is a CONDITIONAL edge — it looks at the model's output and
    routes to either "tools" or END.

    If the model's last message has tool_calls → go to "tools" node
    If not → the model is done, go to END
    """
    last_message = state["messages"][-1]

    # Check if the LLM wants to call a tool
    if last_message.tool_calls:
        return "tools"  # Route to the tool node
    else:
        return END      # Done — return the response to the user


# =============================================================
# STEP 5: Assemble the Graph
# =============================================================

def build_agent() -> StateGraph:
    """
    Build and compile the agent graph.

    This is where we wire everything together:
      1. Create the graph with our State type
      2. Add nodes (functions)
      3. Add edges (transitions)
      4. Set the entry point
      5. Compile it into a runnable

    The compiled graph IS the agent. You can call it like a function.
    """
    # Create a new graph that uses our AgentState
    graph = StateGraph(AgentState)

    # Add the nodes — each node is a name + a function
    graph.add_node("model", call_model)
    graph.add_node("tools", tool_node)

    # Set where the graph starts
    graph.set_entry_point("model")

    # Add edges:
    # After "model" runs, use should_continue() to decide next step
    graph.add_conditional_edges("model", should_continue)

    # After "tools" runs, always go back to "model" (so it can see the result)
    graph.add_edge("tools", "model")

    # Compile the graph into a runnable agent
    # checkpointer=False means no persistence (we'll add that later)
    agent = graph.compile()

    return agent
