# LangChain Agent Experiment — Project Goals

## Why This Exists

I'm a PM who thinks in systems — orchestration, feedback loops, state machines, decision trees.
I've worked with engineering teams building AI agents, but I want to **understand the code layer**
so I can reason about tradeoffs, debug issues, and prototype ideas myself.

LangChain is the de facto abstraction for agent orchestration. LangGraph gives you explicit
control over agent state and flow. LangSmith makes it all observable and testable. Together,
they map directly to concepts I already use: workflows, observability, and evaluation.

## What I'm Learning

| Concept (PM brain) | Code equivalent | Library |
|---|---|---|
| Workflow orchestration | State graphs with nodes and edges | **LangGraph** |
| Tool use / function calling | Tools bound to an LLM | **LangChain** |
| Agent memory & state | `State` dict passed through the graph | **LangGraph** |
| Observability / tracing | Trace runs, see every LLM call | **LangSmith** |
| Evaluation & testing | Datasets + evaluators | **LangSmith** |
| Prompt engineering | `ChatPromptTemplate` + system messages | **LangChain** |

## Success Criteria

1. **I can read agent code** and map it to the system I'd design on a whiteboard
2. **I can modify agent behavior** — add a tool, change the flow, adjust the prompt
3. **I can trace a run** end-to-end in LangSmith and explain what happened
4. **I can write a basic test** that asserts an agent behaves correctly
5. **I can explain the stack** to another PM or an engineer in a design review

## Principles

- **Simple over clever.** Every file should be readable top-to-bottom.
- **Auditable.** LangSmith tracing on by default so I can inspect every decision.
- **Incremental.** Start with one agent, one tool, one graph. Add complexity only when the simple version clicks.
- **Dual-mode editing.** The code should be easy to modify via Claude Code *or* by hand in an editor. Heavy comments, clear naming, no magic.

## Progression Plan

### Phase 1: Foundation (current)
- [x] Project structure, venv, env vars
- [ ] Minimal agent: one tool, one graph, LangSmith tracing
- [ ] Run it, read the trace, understand the loop

### Phase 2: Add Complexity
- [ ] Multiple tools (e.g., search + calculator)
- [ ] Conditional routing in the graph (if tool call → run tool, else → respond)
- [ ] Conversation memory across turns

### Phase 3: Evaluate & Test
- [ ] Create a LangSmith dataset of example inputs/outputs
- [ ] Write evaluators that check agent behavior
- [ ] Run evals, iterate on prompts/tools

### Phase 4: Build Something Real
- [ ] Pick a use case from my other projects (deal-scout, job hunt research)
- [ ] Build a purpose-built agent with custom tools
- [ ] Deploy it somewhere useful

## Non-Goals

- Production deployment (for now)
- Complex multi-agent architectures (premature)
- Framework comparisons (LangChain is the pick, let's go deep)
