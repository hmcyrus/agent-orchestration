# LangChain in 1 Hour — Learning Plan

A hands-on, time-boxed path through LangChain's core concepts, then a few
real-world mini-apps. Every example runs against **both** a cloud model
(Anthropic Claude Sonnet 4.6) and a **local** model (Ollama `qwen3.5:4b`), so you
feel the tradeoff directly: smarter/cloud/paid vs. free/local/private. One
commented line switches providers.

A follow-up primer (**Part 3**) shows how to grow these LangChain examples into
**LangGraph** — read it after you've done Parts 1–2; it is *not* part of the
1-hour budget.

---

## Environment & status (verified 2026-06-28)

- ✅ Python 3.11.9, pip 24.0
- ✅ Ollama 0.30.11 daemon **running** and reachable at `http://localhost:11434`
- ✅ `qwen3.5:4b` pulled, capabilities **`['completion', 'vision', 'tools', 'thinking']`**
  → it covers chat, the **multimodal/vision** example, and tool calling. **No extra
  model pull needed.**
- ⚠️ `ANTHROPIC_API_KEY` not set yet → needed for the Claude examples
  (`export ANTHROPIC_API_KEY=sk-ant-...`). The Ollama half of every example runs without it.
- 🟢 **Nothing to start on the Ollama side** — the service is up and models load on
  first request. Run `python 00_check_setup.py` any time to re-verify.

## Setup (5 min)

```bash
pip install -r requirements.txt   # pinned, verified 2026-06-28 (LangChain 1.x GA)
# .env (or shell):  export ANTHROPIC_API_KEY=sk-ant-...
# Ollama needs no key — it serves locally on http://localhost:11434
```

`requirements.txt` covers Parts 1–3. The LangGraph packages are included up front
so a single install is enough; you just won't import them until Part 3.

> `00_check_setup.py` (stdlib only — runs before any install) verifies the daemon,
> the model, its capabilities, and the API key. Use it as your pre-flight check.

## Model configuration (applies to every example)

**Anthropic → Claude Sonnet 4.6 with _medium thinking_.** Sonnet 4.6 uses
*adaptive* thinking (the model decides how much to think) and the **effort**
parameter controls depth: `low | medium | high | max`. "Medium thinking" =
adaptive thinking + `effort="medium"`.

```python
from langchain_anthropic import ChatAnthropic

claude = ChatAnthropic(
    model="claude-sonnet-4-6",
    max_tokens=4096,
    thinking={"type": "adaptive"},                       # let Claude decide depth
    model_kwargs={"output_config": {"effort": "medium"}}, # cap that depth at "medium"
)
```

```python
from langchain_ollama import ChatOllama

qwen = ChatOllama(model="qwen3.5:4b", temperature=0)
```

> **Version note:** pinned to `langchain-anthropic==1.4.8` (LangChain 1.x). Adaptive
> thinking + `output_config.effort` is the current API (GA, no beta header). When we
> build the files we'll confirm `effort` reaches the API on 1.4.8 — if it doesn't pass
> cleanly via `model_kwargs`, the fallback that still works on Sonnet 4.6 is
> `thinking={"type": "enabled", "budget_tokens": 3072}` (a fixed budget instead of
> adaptive). Prefer the adaptive form.

The pattern in every file:

```python
llm = claude   # ← swap to `qwen` to run the exact same example locally
```

---

# Part 1 — Core Concepts (~37 min)

The 7 primitives everything else is built on. Each is a small runnable file.

| # | File | Concept | What you learn | Time |
|---|------|---------|----------------|------|
| 1 | `01_chat_models.py` | **Chat models** | The unified interface. Same code, swap `ChatAnthropic` ↔ `ChatOllama` by one line. `.invoke()`, messages in / message out. | 5m |
| 2 | `02_prompt_templates.py` | **Prompt templates** | Parameterized, reusable prompts (`ChatPromptTemplate`) with system/user roles and variables. | 4m |
| 3 | `03_lcel_chain.py` | **LCEL — the `\|` pipe** | The heart of LangChain: compose `prompt \| model \| parser` into one chain. This is what makes it "Lang**Chain**". | 7m |
| 4 | `04_structured_output.py` | **Output parsers & structured output** | Turn model text into clean strings, JSON, or validated Pydantic objects via `.with_structured_output()`. | 6m |
| 5 | `05_streaming.py` | **Streaming** | `.stream()` for token-by-token output — identical API for Claude and Ollama. | 4m |
| 6 | `06_tool_calling.py` | **Tool calling** | Let the model call your Python functions (`@tool`, `bind_tools`). The foundation for agents. | 6m |
| 7 | `07_multimodal_ollama.py` | **Multimodal (vision) input** | Send an image + text to `qwen3.5:4b` via Ollama and get a description. ✅ vision confirmed present locally — no extra pull. | 5m |

### Concept sketches

**1 — Chat models (unified interface)**
```python
from langchain_core.messages import HumanMessage, SystemMessage
resp = llm.invoke([
    SystemMessage("You are a terse assistant."),
    HumanMessage("Explain LangChain in one sentence."),
])
print(resp.content)
```

**3 — LCEL pipe (the key idea)**
```python
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

prompt = ChatPromptTemplate.from_template("Translate to {lang}: {text}")
chain = prompt | llm | StrOutputParser()          # compose with |
print(chain.invoke({"lang": "French", "text": "Good morning"}))
```

**4 — Structured output**
```python
from pydantic import BaseModel, Field

class Sentiment(BaseModel):
    label: str = Field(description="positive | negative | neutral")
    confidence: float

structured = llm.with_structured_output(Sentiment)
print(structured.invoke("The product broke on day two."))  # -> Sentiment(...)
```

**7 — Multimodal (Ollama vision)**
```python
import base64
from langchain_core.messages import HumanMessage

img = base64.b64encode(open("sample.jpg", "rb").read()).decode()
vision = ChatOllama(model="qwen3.5:4b")   # vision capability verified present
msg = HumanMessage(content=[
    {"type": "text", "text": "Describe this image in one sentence."},
    {"type": "image_url", "image_url": f"data:image/jpeg;base64,{img}"},
])
print(vision.invoke([msg]).content)
```
> Claude Sonnet 4.6 accepts images with the *same* message shape — so this concept
> transfers to the cloud model unchanged; only the model object differs.

---

# Part 2 — Real-World Use Cases (~21 min)

The patterns LangChain is actually used for in production, each a working mini-app.

| File | Use case | Why it matters | Time |
|------|----------|----------------|------|
| `08_usecase_tool_assistant.py` | **Tool-calling assistant** | A practical assistant that answers questions by *calling real functions* (calculator, unit converter, a fake "lookup" API). Shows the full loop: model picks a tool → you run it → feed the result back → model answers. This is how most "AI assistant" features actually ship. | 10m |
| `09_usecase_chatbot_memory.py` | **Conversational chatbot with memory** | Multi-turn chat that remembers context across turns (`RunnableWithMessageHistory`). The backbone of every chatbot. | 6m |
| `10_usecase_extraction.py` | **Structured data extraction** | Pull typed fields (name, date, amount, sentiment…) from messy free text into validated objects. Huge in data pipelines and back-office automation. | 5m |

### Use-case A — Tool-calling assistant (the loop)
```python
from langchain_core.tools import tool

@tool
def convert_temp(celsius: float) -> float:
    """Convert Celsius to Fahrenheit."""
    return celsius * 9 / 5 + 32

@tool
def add(a: float, b: float) -> float:
    """Add two numbers."""
    return a + b

tools = [convert_temp, add]
llm_with_tools = llm.bind_tools(tools)

messages = [HumanMessage("What is 21°C in Fahrenheit, plus 4?")]
ai = llm_with_tools.invoke(messages)          # model emits tool calls
messages.append(ai)

by_name = {t.name: t for t in tools}
for call in ai.tool_calls:                    # you execute each tool
    result = by_name[call["name"]].invoke(call["args"])
    messages.append(call_to_tool_message(result, call))  # feed results back

final = llm_with_tools.invoke(messages)       # model answers with the results
print(final.content)
```
*(This manual loop is exactly what LangGraph's prebuilt agent automates — see Part 3.)*

---

# Part 3 — From LangChain to LangGraph (primer, no time budget)

> Read this **after** Parts 1–2. It assumes you now understand chat models, LCEL,
> tool calling, and memory. Treat it as a standalone primer, not a timed exercise.

## Why move to LangGraph?

LCEL chains (`prompt | model | parser`) are **directed and acyclic** — data flows
one way, start to finish. That's perfect for the Part 1–2 examples. But real
agents need things a straight chain can't express:

- **Cycles** — "call a tool, look at the result, maybe call another tool, repeat
  until done." The manual `while`-loop you wrote in use-case A *is* a cycle; LangGraph
  makes it a first-class, debuggable construct instead of hand-rolled glue.
- **Shared, evolving state** — a typed object every step can read and update
  (messages, scratchpad, retrieved docs, counters), instead of threading values
  through pipe operators.
- **Persistence & memory** — a **checkpointer** saves state after every step, so a
  conversation (or a long task) can pause, resume, survive a crash, and support
  multiple threads. This replaces `RunnableWithMessageHistory` with something
  durable.
- **Human-in-the-loop** — pause the graph, ask a human to approve a tool call or
  edit state, then continue.
- **Branching & multi-agent** — conditional edges route between nodes; multiple
  agents become multiple nodes in one graph.

**Mental model shift:** LangChain composes *functions* (a pipeline). LangGraph
composes *a state machine* — **nodes** (functions that read/update state) connected
by **edges** (which node runs next, possibly conditionally, possibly in a loop).

## Concept mapping (what you already know → its LangGraph form)

| LangChain (Parts 1–2) | LangGraph equivalent |
|---|---|
| `prompt \| llm \| parser` (LCEL chain) | A **node** (or a few nodes) in a `StateGraph`; the model call is just one node's body |
| The chat model object (`claude` / `qwen`) | Used *inside* a node — unchanged; LangGraph wraps orchestration, not the model |
| Manual tool-call `while` loop (use-case A) | A **`ToolNode`** + a **conditional edge** that loops back to the model until there are no more tool calls |
| Whole tool-calling assistant | `langgraph.prebuilt.create_react_agent(llm, tools)` — the loop, prebuilt |
| `RunnableWithMessageHistory` (use-case B) | A **checkpointer** (`MemorySaver`, or SQLite/Postgres) + a `thread_id`; memory becomes durable graph state |
| Structured output / parsers | Still used inside nodes; the parsed object is written into graph **state** |
| Streaming (`.stream()`) | `graph.stream(...)` streams **state updates / node outputs / tokens**, not just text |
| Multimodal message | Unchanged — same message shape, passed through a node |

## The smallest LangGraph that replaces use-case A

```python
from typing import Annotated, TypedDict
from langgraph.graph import StateGraph, START, END
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode, tools_condition

class State(TypedDict):
    messages: Annotated[list, add_messages]   # reducer appends instead of overwriting

llm_with_tools = llm.bind_tools(tools)        # `tools` from use-case A

def call_model(state: State):
    return {"messages": [llm_with_tools.invoke(state["messages"])]}

g = StateGraph(State)
g.add_node("model", call_model)
g.add_node("tools", ToolNode(tools))
g.add_edge(START, "model")
g.add_conditional_edges("model", tools_condition)  # tool calls? -> "tools", else -> END
g.add_edge("tools", "model")                       # loop back (the cycle!)
app = g.compile()

app.invoke({"messages": [("user", "What is 21°C in Fahrenheit, plus 4?")]})
```

Compare to use-case A: the hand-written loop is now `add_conditional_edges` +
`add_edge("tools", "model")`. The cycle is explicit and inspectable.

## Adding durable memory (replaces use-case B)

```python
from langgraph.checkpoint.memory import MemorySaver

app = g.compile(checkpointer=MemorySaver())
cfg = {"configurable": {"thread_id": "user-123"}}
app.invoke({"messages": [("user", "My name is Sam.")]}, cfg)
app.invoke({"messages": [("user", "What's my name?")]}, cfg)  # remembers across calls
```

Swap `MemorySaver` for the SQLite/Postgres checkpointer to persist across process
restarts — something `RunnableWithMessageHistory` doesn't give you.

## Suggested progression (future files)

1. `11_langgraph_basics.py` — a 2-node `StateGraph`, `START`/`END`, typed state,
   the `add_messages` reducer.
2. `12_langgraph_tool_agent.py` — rebuild use-case A as a graph (the snippet above).
3. `13_langgraph_prebuilt_react.py` — collapse it to `create_react_agent`; compare.
4. `14_langgraph_memory_checkpointer.py` — rebuild use-case B with a checkpointer +
   `thread_id`; then swap in SQLite persistence.
5. `15_langgraph_human_in_the_loop.py` — `interrupt_before` a tool node to require
   approval before a side-effecting action.
6. `16_langgraph_streaming.py` — `graph.stream(..., stream_mode="values"|"updates"|"messages")`.
7. *(stretch)* `17_langgraph_multi_agent.py` — two specialist nodes + a supervisor
   that routes between them.

**Install when you get here:**
```bash
pip install langgraph langgraph-checkpoint-sqlite
```

**One-line summary:** LangChain teaches you to *call* a model and *compose* steps;
LangGraph teaches you to *orchestrate* those steps as a stateful, cyclic, durable,
inspectable graph — which is what production agents actually are.

---

## File map

```
langchain-pocs/
├─ LANGCHAIN_LEARNING_PLAN.md   ← this file
├─ 00_check_setup.py           ← pre-flight check (stdlib only)
├─ 01_chat_models.py
├─ 02_prompt_templates.py
├─ 03_lcel_chain.py
├─ 04_structured_output.py
├─ 05_streaming.py
├─ 06_tool_calling.py
├─ 07_multimodal_ollama.py
├─ 08_usecase_tool_assistant.py
├─ 09_usecase_chatbot_memory.py
├─ 10_usecase_extraction.py
└─ (Part 3 / LangGraph) 11_… → 17_…
```
