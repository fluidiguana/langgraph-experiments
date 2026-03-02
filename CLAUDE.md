# LangChain Experiment — Project Context for Claude Code

## What This Project Is
A learning repo for building AI agents with LangChain, LangGraph, and LangSmith.
The user is a PM learning the code layer — prioritize clarity and teachability over cleverness.

## Code Style
- Python, heavily commented — explain *why*, not just *what*
- Every file should be readable top-to-bottom by someone who thinks in systems but is learning Python
- Use type hints for clarity but don't over-engineer
- Prefer explicit over implicit (no magic imports, no hidden state)

## Project Structure
```
langchain-experiment/
├── agents/
│   ├── simple_agent.py     # Basic ReAct loop (think → act → respond)
│   └── planning_agent.py   # Plan → Act → Critique (actor-critic pattern)
├── tools/
│   └── math_tool.py        # Calculator tool
├── tests/
│   ├── test_tools.py       # Tool unit tests (no API needed)
│   └── test_planning_agent.py  # Graph structure + routing tests (no API needed)
├── scripts/
│   ├── check_env.py        # Verify env vars and API connection
│   ├── run_agent.py        # Run simple agent interactively
│   └── run_planning_agent.py   # Run planning agent interactively
├── .env.example     # Template for required env vars
├── requirements.txt # Pinned dependencies
├── PROJECT-GOALS.md # Learning goals and progression plan
└── CLAUDE.md        # This file
```

## Key Commands
- Activate venv: `.venv\Scripts\activate` (Windows)
- Install deps: `pip install -r requirements.txt`
- Run simple agent: `python scripts/run_agent.py`
- Run planning agent: `python scripts/run_planning_agent.py`
- Check env setup: `python scripts/check_env.py`
- Run tests: `pytest tests/`

## Environment Variables (in .env)
- `ANTHROPIC_API_KEY` — for the LLM (Claude Haiku 3.5 — cheap and fast)
- `LANGSMITH_API_KEY` — for tracing and evaluation
- `LANGSMITH_PROJECT` — project name in LangSmith dashboard

## When Editing This Project
- Keep changes small and explain them
- If adding a new file, update the structure in this CLAUDE.md
- Always test that the agent still runs after changes
- LangSmith tracing should stay ON — it's the whole point of auditability
