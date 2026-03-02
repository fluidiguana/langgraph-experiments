"""
test_tools.py — Tests for our custom tools.

WHY TEST TOOLS?
Tools are the most testable part of an agent system. They're just functions!
You can test them without calling any LLM, which means tests are:
  - Fast (no API calls)
  - Free (no token costs)
  - Deterministic (same input → same output every time)

Run with:
    pytest tests/test_tools.py -v
"""

import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from tools.math_tool import calculator


class TestCalculatorTool:
    """Tests for the calculator tool."""

    def test_addition(self):
        """Basic addition should work."""
        result = calculator.invoke("2 + 2")
        assert result == "4"

    def test_multiplication(self):
        """Multiplication should work."""
        result = calculator.invoke("6 * 7")
        assert result == "42"

    def test_division(self):
        """Division should return a float when needed."""
        result = calculator.invoke("10 / 3")
        assert result.startswith("3.333")

    def test_complex_expression(self):
        """Multi-operator expressions should work."""
        result = calculator.invoke("(100 + 50) * 0.15")
        assert result == "22.5"

    def test_invalid_expression(self):
        """Invalid expressions should return an error, not crash."""
        result = calculator.invoke("hello + world")
        assert "Error" in result

    def test_tool_has_description(self):
        """The tool should have a description (this is what the LLM reads)."""
        assert calculator.description is not None
        assert len(calculator.description) > 0
        assert "math" in calculator.description.lower() or "calcul" in calculator.description.lower()
