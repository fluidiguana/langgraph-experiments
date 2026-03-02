"""
planning_agent.py — An agent with Planning + Reflection (Actor-Critic).

WHAT'S DIFFERENT FROM simple_agent.py?
The simple agent is a ReAct loop: think → (maybe use tool) → respond.
This agent adds two new cognitive steps:

  1. PLANNER — before doing anything, write a step-by-step plan
  2. CRITIC  — after producing a response, evaluate it and maybe send it back

This is the "actor-critic" pattern from reinforcement learning, adapted for LLMs:
  - The ACTOR (planner + tool-using model) does the work
  - The CRITIC (a separate LLM call) judges the work
  - If the critic says "not good enough," the actor tries again

THE KEY INSIGHT:
All three roles (planner, actor, critic) use the SAME model (Claude Haiku).
The only difference is the system prompt. "Roles" in agent systems are just
different instructions to the same brain. This is like giving three different
job descriptions to the same employee — they behave differently based on
what you asked them to do.

THE FLOW:

    USER INPUT → [ planner ] → [ actor ] → tool calls? ─YES→ [ tools ] ─┐
                                    │                                     │
                                    │ ←───────────────────────────────────┘
                                    │
                                    NO (has response)
                                    │
                                    ▼
                               [ critic ] → good enough? ─YES→ END
                                    │
                                    NO (+ feedback)
                                    │
                                    ▼
                               back to [ actor ] (max 2 retries)
"""

from typing import Annotated
from typing_extensions import TypedDict

from langchain_anthropic import ChatAnthropic
from langchain_core.messages import SystemMessage, HumanMessage, AIMessage, BaseMessage
from langgraph.graph import StateGraph, END
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode

from tools.math_tool import calculator


def get_text(content) -> str:
    """Extract plain text from an LLM response's .content field.

    Anthropic returns content as a list of blocks like:
      [{"type": "text", "text": "PASS"}]
    OpenAI returns it as a plain string: "PASS"

    This helper handles both so the rest of our code can just work with strings.
    """
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        # Join all text blocks together
        return "".join(block.get("text", "") if isinstance(block, dict) else str(block) for block in content)
    return str(content)


# =============================================================
# STEP 1: Define the State (expanded from simple_agent)
# =============================================================
# Compare this to simple_agent's AgentState — we added three fields:
#   - plan:           the planner's step-by-step plan (a string)
#   - critique:       the critic's feedback (a string)
#   - revision_count: how many times the critic has sent work back (an int)
#
# These fields flow through the graph just like messages do.
# Each node can read them and return updates to them.


class PlanningAgentState(TypedDict):
    messages: Annotated[list[BaseMessage], add_messages]
    plan: str              # The planner's step-by-step plan
    critique: str          # The critic's latest feedback
    revision_count: int    # Safety cap — max revisions before we accept anyway


# =============================================================
# STEP 2: Configure the LLM (one model, three roles)
# =============================================================
# This is the big conceptual point: we create ONE model instance
# and use it three different ways by changing the system prompt.
#
# In a company, this is like having one versatile employee who:
#   - Plans the project (planner role)
#   - Executes the work (actor role)
#   - Reviews the deliverable (critic role)
#
# The "tools" are only given to the actor — the planner and critic
# don't need to call tools, they just reason.

TOOLS = [calculator]

# One model, used by all three roles
llm = ChatAnthropic(
    model="claude-haiku-4-5-20251001",
    temperature=0,
)

# Only the actor gets tools — planner and critic just think
actor_llm = llm.bind_tools(TOOLS)

# The planner, actor, and critic each get different "job descriptions"
PLANNER_PROMPT = """You are a planning assistant. Your job is to break down
the user's question into a clear, step-by-step plan.

Rules:
- Write 2-4 short steps, numbered
- Each step should be a concrete action (e.g., "Calculate X", "Look up Y")
- Don't actually solve the problem — just plan HOW to solve it
- Keep it concise — one line per step

Example:
User: "What is 15% tip on a $85 dinner for 3 people split evenly?"
Plan:
1. Calculate the total bill with 15% tip: 85 * 1.15
2. Divide the total by 3 to get each person's share
3. State the final per-person amount"""

ACTOR_PROMPT = """You are a helpful assistant that follows a plan to answer questions.
You have access to a calculator tool for math.

Your plan is:
{plan}

Follow the plan step by step. Use the calculator tool for any arithmetic.
Show your work, then give the final answer clearly.

If you received feedback from a reviewer, address their concerns:
{feedback}"""

CRITIC_PROMPT = """You are a quality reviewer. You evaluate whether an answer
is correct, complete, and clearly presented.

The user's original question was:
{question}

The plan was:
{plan}

Review the assistant's answer and respond with EXACTLY one of:
- "PASS" if the answer is correct, complete, and clear
- "REVISION: <your specific feedback>" if something needs fixing

Be strict but fair. Common issues to check:
- Did they actually compute the math (not just state it)?
- Is the final answer clearly stated?
- Did they follow the plan?
- Are there arithmetic errors?"""


# =============================================================
# STEP 3: Define the Nodes
# =============================================================
# Each node is a function that takes the state and returns updates.
# Compare these to simple_agent's single `call_model` node —
# we now have three specialized functions instead of one general one.


def plan_step(state: PlanningAgentState) -> dict:
    """
    Node: PLANNER — Break the question into steps.

    This runs FIRST, before any tool use. It reads the user's question
    and produces a numbered plan. The plan gets stored in state["plan"]
    so the actor can reference it.

    Think of this as the "strategy" phase before execution.
    """
    messages = state["messages"]

    # Ask the planner to create a plan
    planner_messages = [
        SystemMessage(content=PLANNER_PROMPT),
        messages[-1],  # The user's question (last message)
    ]

    response = llm.invoke(planner_messages)
    plan_text = get_text(response.content)

    # Store the plan in state AND add it to messages so it's visible in traces
    return {
        "plan": plan_text,
        "messages": [AIMessage(content=f"[PLAN]\n{plan_text}")],
        "revision_count": 0,  # Reset revision counter for new questions
    }


def act_step(state: PlanningAgentState) -> dict:
    """
    Node: ACTOR — Execute the plan using tools.

    This is similar to simple_agent's call_model, but with two differences:
      1. The system prompt includes the plan (so the actor knows what to do)
      2. If the critic sent feedback, that's included too

    The actor can call tools (calculator) just like the simple agent.
    """
    messages = state["messages"]
    plan = state.get("plan", "No plan available.")
    critique = state.get("critique", "")

    # Build the actor's prompt with the plan and any feedback
    feedback_text = f"Reviewer feedback: {critique}" if critique else "No feedback yet — first attempt."
    actor_prompt = ACTOR_PROMPT.format(plan=plan, feedback=feedback_text)

    full_messages = [SystemMessage(content=actor_prompt)] + messages

    response = actor_llm.invoke(full_messages)

    return {"messages": [response]}


def critique_step(state: PlanningAgentState) -> dict:
    """
    Node: CRITIC — Evaluate the actor's response.

    This is the "reflection" step. A separate LLM call looks at:
      - The original question
      - The plan
      - The actor's answer

    And decides: is this good enough, or should the actor try again?

    The critic has NO tools — it only reasons about quality.
    This separation is intentional: the critic shouldn't be able to
    "fix" the answer itself, only send feedback.
    """
    messages = state["messages"]
    plan = state.get("plan", "")

    # Find the original user question (first HumanMessage)
    question = "Unknown"
    for msg in messages:
        if isinstance(msg, HumanMessage):
            question = get_text(msg.content)
            break

    critic_prompt = CRITIC_PROMPT.format(question=question, plan=plan)

    # Send the full conversation to the critic so it can see the actor's work
    critic_messages = [SystemMessage(content=critic_prompt)] + messages

    response = llm.invoke(critic_messages)

    # Parse the critic's verdict
    verdict = get_text(response.content).strip()

    return {
        "critique": verdict,
        "revision_count": state.get("revision_count", 0) + 1,
        "messages": [AIMessage(content=f"[CRITIQUE]\n{verdict}")],
    }


# The tool node is the same as simple_agent — it just runs whatever tool
# the actor asked for
tool_node = ToolNode(TOOLS)


# =============================================================
# STEP 4: Define the Edges
# =============================================================
# These routing functions are the "arrows" in the flowchart.
# Compare to simple_agent's single `should_continue` — we now have
# two decision points instead of one.


def after_actor(state: PlanningAgentState) -> str:
    """
    Edge: After the actor responds, did it call a tool?

    Same logic as simple_agent's should_continue, but routes to
    "critic" instead of END when there are no tool calls.
    """
    last_message = state["messages"][-1]

    if last_message.tool_calls:
        return "tools"    # Actor wants to use a tool → run it
    else:
        return "critic"   # Actor gave a final answer → let the critic review it


def after_critic(state: PlanningAgentState) -> str:
    """
    Edge: After the critic reviews, is the answer good enough?

    Two conditions lead to END (accepting the answer):
      1. The critic said "PASS"
      2. We've hit the revision cap (max 2 retries)

    Otherwise, we send the actor back to try again with the critic's feedback.
    The revision_count prevents infinite loops — without it, a strict critic
    could keep rejecting forever.
    """
    critique = state.get("critique", "")
    revision_count = state.get("revision_count", 0)

    # Accept if critic passed or we've hit the retry limit
    if critique.upper().startswith("PASS") or revision_count >= 2:
        return END
    else:
        return "actor"  # Send it back with feedback


# =============================================================
# STEP 5: Assemble the Graph
# =============================================================

def build_planning_agent():
    """
    Build the Plan → Act → Critique agent graph.

    Compare this to simple_agent's build_agent():
      - simple_agent has 2 nodes and 1 conditional edge
      - this agent has 4 nodes and 2 conditional edges

    The graph is bigger, but each piece is simple. The complexity
    comes from how they're connected, not from any single node.
    """
    graph = StateGraph(PlanningAgentState)

    # Add all four nodes
    graph.add_node("planner", plan_step)
    graph.add_node("actor", act_step)
    graph.add_node("tools", tool_node)
    graph.add_node("critic", critique_step)

    # Wire the edges
    graph.set_entry_point("planner")          # Start with planning
    graph.add_edge("planner", "actor")        # Plan → Act
    graph.add_conditional_edges("actor", after_actor)   # Act → tools or critic
    graph.add_edge("tools", "actor")          # Tool result → back to actor
    graph.add_conditional_edges("critic", after_critic)  # Critic → END or actor

    # Compile and return
    agent = graph.compile()
    return agent
