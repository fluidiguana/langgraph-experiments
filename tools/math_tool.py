"""
math_tool.py — A simple tool that does math.

WHAT'S A TOOL?
In agent terms, a "tool" is a function the LLM can choose to call.
The LLM sees the tool's name and description, decides when to use it,
and passes arguments to it. The tool runs, returns a result, and the
LLM uses that result to continue its reasoning.

Think of it like this:
  - The LLM is the "brain" (decides what to do)
  - The tool is the "hands" (actually does the thing)

This is the simplest possible tool: it takes a math expression as a string
and evaluates it. In a real system, tools might call APIs, query databases,
search the web, etc.
"""

from langchain_core.tools import tool


# The @tool decorator turns a regular Python function into a LangChain Tool.
# The docstring becomes the tool's description — this is what the LLM reads
# to decide when to use this tool. Write it clearly!
@tool
def calculator(expression: str) -> str:
    """Calculate the result of a math expression.

    Use this tool when you need to do arithmetic — addition, subtraction,
    multiplication, division, exponents, etc.

    Args:
        expression: A math expression like "2 + 2" or "15 * 3.14"

    Returns:
        The result as a string, or an error message if the expression is invalid.
    """
    try:
        # eval() is fine here for learning — in production you'd use a safer parser
        result = eval(expression)
        return str(result)
    except Exception as e:
        return f"Error evaluating '{expression}': {e}"
