"""
test_planning_agent.py — Tests for the planning agent graph structure.

These tests verify the ARCHITECTURE without calling any LLM.
No API keys needed, no cost, fully deterministic.

We're testing:
  1. Does the graph compile?
  2. Does the state have the right shape?
  3. Do the routing functions work correctly?

Run with:
    pytest tests/test_planning_agent.py -v
"""

import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from agents.planning_agent import (
    build_planning_agent,
    PlanningAgentState,
    after_actor,
    after_critic,
    get_text,
)
from langchain_core.messages import AIMessage, HumanMessage


class TestGraphCompiles:
    """The graph should compile without errors."""

    def test_build_returns_compiled_graph(self):
        """build_planning_agent() should return a compiled, callable graph."""
        agent = build_planning_agent()
        assert agent is not None
        # A compiled graph has an .invoke() method
        assert hasattr(agent, "invoke")


class TestStateShape:
    """The state should have all required fields."""

    def test_state_has_messages(self):
        """PlanningAgentState must have a messages field."""
        assert "messages" in PlanningAgentState.__annotations__

    def test_state_has_plan(self):
        """PlanningAgentState must have a plan field."""
        assert "plan" in PlanningAgentState.__annotations__

    def test_state_has_critique(self):
        """PlanningAgentState must have a critique field."""
        assert "critique" in PlanningAgentState.__annotations__

    def test_state_has_revision_count(self):
        """PlanningAgentState must have a revision_count field."""
        assert "revision_count" in PlanningAgentState.__annotations__


class TestActorRouting:
    """after_actor() should route based on tool_calls."""

    def test_routes_to_tools_when_tool_calls_present(self):
        """If the actor's message has tool_calls, route to 'tools'."""
        # Create a mock AIMessage with tool_calls
        msg = AIMessage(content="", tool_calls=[{"name": "calculator", "args": {"expression": "2+2"}, "id": "1"}])
        state = {"messages": [msg], "plan": "", "critique": "", "revision_count": 0}
        assert after_actor(state) == "tools"

    def test_routes_to_critic_when_no_tool_calls(self):
        """If the actor's message has no tool_calls, route to 'critic'."""
        msg = AIMessage(content="The answer is 42.")
        state = {"messages": [msg], "plan": "", "critique": "", "revision_count": 0}
        assert after_actor(state) == "critic"


class TestCriticRouting:
    """after_critic() should route based on verdict and revision count."""

    def test_pass_routes_to_end(self):
        """If the critic says PASS, route to END."""
        state = {"critique": "PASS", "revision_count": 1, "messages": [], "plan": ""}
        result = after_critic(state)
        assert result == "__end__"  # LangGraph's END constant

    def test_revision_routes_to_actor(self):
        """If the critic gives feedback and we're under the cap, route to actor."""
        state = {"critique": "REVISION: Missing final answer", "revision_count": 1, "messages": [], "plan": ""}
        result = after_critic(state)
        assert result == "actor"

    def test_revision_cap_routes_to_end(self):
        """If we've hit 2 revisions, accept anyway (prevent infinite loops)."""
        state = {"critique": "REVISION: Still not great", "revision_count": 2, "messages": [], "plan": ""}
        result = after_critic(state)
        assert result == "__end__"

    def test_revision_cap_at_exactly_two(self):
        """revision_count of 1 should still allow another revision."""
        state = {"critique": "REVISION: Needs work", "revision_count": 1, "messages": [], "plan": ""}
        result = after_critic(state)
        assert result == "actor"


class TestGetText:
    """get_text() must handle every content format without crashing.

    WHY THIS EXISTS:
    Anthropic returns content as a list of blocks: [{"type": "text", "text": "..."}]
    OpenAI returns content as a plain string: "..."
    If ANY code calls .strip() or .startswith() on content without normalizing
    first, it crashes. These tests guarantee get_text() handles all cases.
    """

    def test_plain_string(self):
        """Plain strings pass through unchanged."""
        assert get_text("hello") == "hello"

    def test_empty_string(self):
        """Empty strings pass through."""
        assert get_text("") == ""

    def test_anthropic_single_block(self):
        """Anthropic-style single text block → extracted string."""
        content = [{"type": "text", "text": "PASS"}]
        assert get_text(content) == "PASS"

    def test_anthropic_multiple_blocks(self):
        """Anthropic-style multiple text blocks → concatenated."""
        content = [
            {"type": "text", "text": "Step 1. "},
            {"type": "text", "text": "Step 2."},
        ]
        assert get_text(content) == "Step 1. Step 2."

    def test_empty_list(self):
        """Empty list → empty string."""
        assert get_text([]) == ""

    def test_result_is_always_a_string(self):
        """No matter the input, get_text() returns a str (never a list)."""
        inputs = [
            "plain string",
            [{"type": "text", "text": "block"}],
            [],
            42,
        ]
        for inp in inputs:
            result = get_text(inp)
            assert isinstance(result, str), f"get_text({inp!r}) returned {type(result)}, expected str"
