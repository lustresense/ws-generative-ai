# Autonomous LLM Agents & Multi-Agent Workflows

## ReAct Loop Pattern
The ReAct (Reasoning + Acting) pattern interleaves model reasoning steps with external tool invocations. Rather than guessing calculations or fabricating up-to-date data, the agent emits structured tool calls, observes tool outputs, and iterates until a complete final answer can be returned or a maximum iteration guard is reached.

## LangGraph State Machines
LangGraph models agent execution as a directed state graph with typed state, explicit nodes (`llm` and `tools`), and conditional routing edges. Checkpointers such as `MemorySaver` associate state with a `thread_id` so multi-turn conversations retain prior context across separate requests.

## CrewAI Sequential Pipelines
CrewAI coordinates multiple specialized agents—such as a Researcher, Writer, Editor, and SEO Specialist—around tasks with explicit `context` dependencies. In a sequential process, upstream outputs flow directly into downstream tasks while each agent uses purpose-built Pydantic-validated `BaseTool` extensions.
