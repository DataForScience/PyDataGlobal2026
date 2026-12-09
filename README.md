![GitHub](https://img.shields.io/github/license/DataForScience/PyDataGlobal2026)
[![Twitter @data4sci](https://img.shields.io/twitter/follow/data4sci)](https://twitter.com/intent/follow?screen_name=data4sci)
![GitHub top language](https://img.shields.io/github/languages/top/DataForScience/PyDataGlobal2026)
![GitHub repo size](https://img.shields.io/github/repo-size/DataForScience/PyDataGlobal2026)
![GitHub last commit](https://img.shields.io/github/last-commit/DataForScience/PyDataGlobal2026)

[![Data For Science Substack](https://img.shields.io/badge/Data_For_Science-Subscribe-blue)](https://data4sci.substack.com/)
[![Data Science Briefing](https://img.shields.io/badge/Data_Science_Briefing-Subscribe-blue)](https://data4sci.com/newsletter)
[![AI Engineering Cookbook](https://img.shields.io/badge/AI_Engineering_Cookbook-Coming_2027-orange)](https://www.data4sci.com/book/)

# From Loop to Harness: Building Reliable LLM Agents in Pure Python

### Notebooks and slides for the [PyData Global 2026 session](https://pretalx.com/pydata-global-2026/talk/AZGH7L/) by Data For Science.

Bare bones agents are just a short loop around one LLM API call. That loop works in a demo and breaks in predictable ways everywhere else: tools get invalid arguments, context grows without bound, costs spike, and bad outputs ship unchecked.

These notebooks build a complete agentic harness from scratch in pure Python, one testable step at a time. There is no framework underneath. By the end you have a compact codebase, [`harness.py`](./harness.py), and three patterns you can carry into your own projects: schema-validated tools, budget-aware degradation, and trace-first debugging.

## Go deeper: the AI Engineering Cookbook

<a href="https://www.data4sci.com/book/"><img src="https://data4sci.com/assets/book/ai-engineering-cookbook-cover.jpg" alt="Cover of AI Engineering Cookbook by Bruno Gonçalves" width="200" align="right"></a>

The ideas in this session are developed at length in the [**AI Engineering Cookbook**](https://www.data4sci.com/book/) (Pearson, coming 2027): eighteen end-to-end recipes for building AI systems that hold up in production.

Each chapter takes one real problem and builds a working solution in Python, with real data, code and an evaluation harness. The eight parts go from a single structured LLM call through RAG, pipelines, tool-using agents and multi-agent systems to self-hosting and fine-tuning. The book is framework-agnostic and everything runs on a laptop.

If you enjoyed this hour, start with the parts on tool-using agents and multi-agent systems, where the harness built here is taken further.

[**Get notified at launch**](https://www.data4sci.com/book/). Pre-order links go out through the [Data Science Briefing](https://data4sci.com/newsletter) newsletter.

## Contents

| Notebook | Failure it removes | What it builds |
| :-- | :-- | :-- |
| **[01 - The Bare Loop](./01%20-%20The%20Bare%20Loop.ipynb)** | (shows all four) | The whole agent in about a dozen lines, a live run that works, and four scripted failures |
| **[02 - Typed Tools](./02%20-%20Typed%20Tools.ipynb)** | Tools get invalid arguments | Pydantic models that validate every call at runtime, generate provider-ready JSON schemas, and return errors the model can act on |
| **[03 - Plans as Graphs](./03%20-%20Plans%20as%20Graphs.ipynb)** | One step per call, each paying for the whole history | A plan emitted as a DAG, validated up front, and a small asyncio scheduler that runs independent steps concurrently under a semaphore cap |
| **[04 - Tiered Memory](./04%20-%20Tiered%20Memory.ipynb)** | Context grows without bound | Working, episodic and semantic memory, with similarity retrieval under a strict character budget |
| **[05 - Planner, Worker, Critic](./05%20-%20Planner%2C%20Worker%2C%20Critic.ipynb)** | Bad output ships unchecked | Three roles with narrow prompts and testable contracts; cheap deterministic checks first, an LLM judge only for the survivors; re-planning |
| **[06 - Budgets and Tracing](./06%20-%20Budgets%20and%20Tracing.ipynb)** | Costs spike and nothing stops the loop | One tracker for tokens, tool calls, time and cost that degrades the pipeline under pressure; an append-only event log; the full orchestrator |

The slide deck for the session is in [`slides/`](./slides/).

## Schedule

The six notebooks are paced for a one-hour session.

| Time | Notebook |
| :--: | :-- |
| 0:00 | 01 - The Bare Loop |
| 0:08 | 02 - Typed Tools |
| 0:18 | 03 - Plans as Graphs |
| 0:29 | 04 - Tiered Memory |
| 0:38 | 05 - Planner, Worker, Critic |
| 0:48 | 06 - Budgets and Tracing |
| 0:58 | Q&A |

## Key Features

- **Pure Python.** Pydantic is the only dependency beyond the standard library and the model SDK. When something goes wrong, the code you read is the code that ran.
- **Live by default, offline with one line.** The notebooks call Claude out of the box. Set `BACKEND = "mock"` and they run against a deterministic, rule-based stand-in with no API key.
- **One piece per notebook.** Each notebook builds its piece inline, in full, and ends with a **Tests** section that checks that piece's contract without needing a model.
- **Run them in any order.** The finished pieces live in `harness.py`, and each notebook imports the earlier ones from there, so no notebook depends on another having been run.
- **Failures on demand.** The ways the bare loop breaks are replayed from scripts, so every failure happens every time you run the cell.

## What You'll Learn

### Notebook 1: The Bare Loop

The starting point: an agent that asks the model what to do, does it, shows it the result, and repeats.

**Core concepts:**
- The whole agent loop, and the single `complete(system, user)` call that everything in the series wraps
- A live run against Claude where the loop works
- **Failure 1:** four replies a model will eventually send (prose around the JSON, an unknown tool, a wrong argument name, a wrong argument value), each one a different exception
- **Failures 2 and 3:** a model that keeps searching; the prompt grows linearly, the bill grows quadratically, and nothing in the loop stops it
- **Failure 4:** a wrong final answer returned without any check

**What you'll see:** a transcript grow from 121 to 10,885 tokens over 25 calls, for a question whose answer is one number.

### Notebook 2: Typed Tools

One Pydantic model per tool does three jobs: it validates, it generates the schema, and it explains what went wrong.

**Core concepts:**
- Argument models with `extra="forbid"`, length limits and patterns
- `TypedTool`: the entire tool layer in one small dataclass (`schema()`, `validate()`, `run()`)
- Schemas in the shape the Anthropic and OpenAI tool-use APIs expect, generated from the same class that does the validation
- Errors returned to the model as observations instead of raised, so it can correct itself on the next turn

**What you'll build:** a guarded version of the loop that takes every bad reply from notebook 1 in a single run and still finishes, plus the four-tool registry used for the rest of the series.

### Notebook 3: Plans as Graphs

Ask the model once, for the whole plan, then run every step whose dependencies are met.

**Core concepts:**
- `PlanDAG`: nodes are tool calls, edges mean "needs the result of"
- Validation before anything runs: shape, dependencies, cycles, tool names, and every argument against its Pydantic model
- `execute_dag`: about forty lines of asyncio with `gather`, a `Semaphore` cap and `to_thread`
- An error taxonomy (`transient`, `tool_misuse`, `missing_info`, `budget`, `fatal`), because each kind of failure has a different remedy
- Failure isolation: a failed node blocks only what depends on it; transient errors are retried in place

**What you'll build:** a scheduler you can time at different concurrency caps, and a plan that survives a missing city without losing the rest of its work.

### Notebook 4: Tiered Memory

The model stops seeing everything and starts seeing what is relevant.

**Core concepts:**
- Three tiers: **working** (the goal, the plan, the last few results), **episodic** (what happened in past runs), **semantic** (facts)
- `MemoryStore` with similarity retrieval: Jaccard word overlap by default, any embedding function behind one argument
- `build_context`: working memory first, then the best memories that fit, never longer than the character budget

**What you'll see:** the 25-step experiment from notebook 1 again, with the prompt flat at about 300 tokens instead of climbing past 10,000.

### Notebook 5: Planner, Worker, Critic

The component that produces the report is not the one that grades it.

**Core concepts:**
- Verification in two tiers: free deterministic checks first, an LLM judge only for reports that survive them
- `PlannerAgent`: context in, a *valid* plan out, with one chance to repair a rejected plan
- `WorkerAgent`: executes the plan it is given and never improvises
- `CriticAgent`: a report in, a verdict out
- Re-planning: when lookups fail for lack of information, the planner is handed the errors and routes around them

**What you'll build:** the plan, execute, verify pipeline by hand in three lines, then a re-plan driven by a city the tools have no data for.

### Notebook 6: Budgets and Tracing

One number for how close the run is to any limit, and one list of everything that happened.

**Core concepts:**
- `Budget`: tokens, tool calls, wall time and cost behind a single `pressure()` value
- Degradation in steps: optional work is shed at 0.5, the LLM judge is skipped at 0.8, nothing new starts at 1.0
- `Tracer`: flat, append-only events, in memory and as JSON lines on disk, that load straight into a DataFrame
- `Orchestrator`: memory, planner, worker, critic, budget and trace wired into one object
- A usage hook on the provider, so every LLM call is accounted for, including the ones made inside tools

**What you'll build:** the complete harness, run under a comfortable, a tight and a starved budget, with the trace to show exactly what each run gave up.

## The harness as a module

Everything the notebooks build also lives in [`harness.py`](./harness.py) as an importable module:

```python
from harness import MemoryStore, Orchestrator, Budget, make_city_tools, make_provider

llm = make_provider("anthropic")          # or "mock" for offline runs
tools = make_city_tools(llm)
orchestrator = Orchestrator(llm, tools, MemoryStore(), trace_path="outputs/trace.jsonl")

result = await orchestrator.run(
    "Compare Paris and Tokyo on population and timezone.",
    required_terms=["Paris", "Tokyo"],
    budget=Budget(max_tool_calls=12),
)
print(result.status, result.verdict.tier, result.budget.pressure(), result.degraded)
```

| Subsystem | Built in | Key names |
| :-- | :--: | :-- |
| LLM providers | 01 | `LLMProvider`, `AnthropicProvider`, `MockProvider`, `ScriptedProvider`, `make_provider` |
| Typed tools | 02 | `TypedTool`, `ToolArgsError`, `CityArgs`, `AggregateArgs`, `make_city_tools` |
| Plan as a DAG | 03 | `PlanDAG`, `PlanNode`, `NodeStatus`, `PlanError`, `plot_dag` |
| Execution and errors | 03 | `execute_dag`, `SkipNode`, `ErrorClass`, `classify_error` |
| Memory | 04 | `MemoryStore`, `WorkingMemory`, `build_context`, `jaccard` |
| Verification | 05 | `Verdict`, `not_empty`, `has_numbers`, `mentions_all`, `run_checks`, `llm_judge`, `verify` |
| Agent roles | 05 | `PlannerAgent`, `WorkerAgent`, `CriticAgent` |
| Budget | 06 | `Budget`, `BudgetExceeded`, `PRICES_PER_MTOK` |
| Tracing | 06 | `TraceEvent`, `Tracer` |
| Composition root | 06 | `Orchestrator`, `RunResult`, `SHED_AT`, `CHEAP_VERIFY_AT` |

Three things worth knowing before you extend it:

- **Backends are a one-line swap.** Every model call goes through `LLMProvider.complete(system, user, role)`. Subclass it to add another provider.
- **Checks are plain functions.** A check takes the report and returns `None` or the reason it fails. Adding your own is one function.
- **The scheduler has two hooks.** `before_node` can veto a step and `on_step` observes it. The budget and the trace are both attached through them, and so can anything else be.

Each notebook defines its piece inline and the same code appears in `harness.py`. If you change one, change the other.

## Repository Structure

```
PyDataGlobal2026/
├── 01 - The Bare Loop.ipynb              # The loop and its four failures
├── 02 - Typed Tools.ipynb                # Pydantic-validated tools
├── 03 - Plans as Graphs.ipynb            # Plan DAG and asyncio scheduler
├── 04 - Tiered Memory.ipynb              # Working, episodic and semantic memory
├── 05 - Planner, Worker, Critic.ipynb    # Roles and two-tier verification
├── 06 - Budgets and Tracing.ipynb        # Budget, trace and the orchestrator
├── harness.py                            # Everything the notebooks build, importable
├── slides/
│   └── From Loop to Harness.pdf          # The session's slide deck
├── data/                                 # Logos and author photo
├── outputs/
│   └── trace.jsonl                       # Event log written by notebook 6
├── d4sci.mplstyle                        # Custom matplotlib style
├── pyproject.toml                        # Dependency manifest (for `uv sync`)
├── uv.lock                               # Lock file for reproducible builds
└── LICENSE                               # MIT License
```

## Setup

### 1) Install dependencies (recommended: `uv`)

1. Install `uv` (if needed):

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
```

2. Clone the repository and install dependencies:

```bash
git clone https://github.com/DataForScience/PyDataGlobal2026.git
cd PyDataGlobal2026
uv sync
```

The project requires Python 3.12 or newer; `uv` picks a matching interpreter and downloads one if needed.

### 2) API key

The notebooks ship with `BACKEND = "anthropic"` and call Claude (`claude-haiku-5-5`) through the official SDK. Export your Anthropic API key in the shell you launch Jupyter from:

```bash
export ANTHROPIC_API_KEY=sk-ant-...
```

A full pass through all six notebooks costs a fraction of a cent.

To run without a key, set this in the "Pick a backend" cell of notebooks 02, 03, 05 and 06:

```python
BACKEND = "mock"
```

Notebook 04 makes no model calls. Notebook 01 uses Claude for its one working run; its failure demos are scripted and need no key.

To use a different model, pass it to the provider, for example `make_provider("anthropic", model="claude-sonnet-5-5")`. Prices for cost accounting are in `PRICES_PER_MTOK` in `harness.py`.

### 3) Launch notebooks

```bash
uv run jupyter notebook
```

### Live runs vary

Mock mode is deterministic, which makes it the right choice for following along. Live runs are not: plans, reports, timings and token counts differ from run to run, and an LLM judge may accept a report on one run and reject it on the next. The **Tests** sections check the harness's contracts (a bad call never reaches its function, a run never exceeds its tool-call limit, every charged token appears in the trace), not the model's exact wording.

## Going further

The material here is condensed from the [LLMs for Science](https://github.com/DataForScience/LLMs) series, which goes deeper into each topic and adds evaluation, MCP servers and local inference:

- [Building a Basic Agentic Harness](https://data4sci.substack.com/p/building-a-basic-agentic-harness)
- [Building an Advanced Agentic Harness](https://data4sci.substack.com/p/building-an-advanced-agentic-harness)
- [Evaluating Your Agentic Harness](https://data4sci.substack.com/p/evaluating-your-agentic-harnesses)
- [An MCP Server from Scratch](https://data4sci.substack.com/p/an-mcp-server-from-scratch)

---

## Questions?

Reach out at <a href="mailto:info@data4sci.com">info@data4sci.com</a> or open an issue if something isn't working.

## Author

<table border="0">
 <tr>
	<td>
	  <img src="data/bgoncalves.png" alt="Bruno Gonçalves" width="150" height="150" style="border-radius: 50%; object-fit: cover;">
	</td>
	<td>
	  <h2>Bruno Gonçalves</h2>
	  <h3>Data For Science, Inc.</h3>
	  <p>
			Web: <a href="http://www.data4sci.com/">www.data4sci.com</a><br>
			Twitter/X: <a href="https://twitter.com/bgoncalves">@bgoncalves</a><br>
			LinkedIn: <a href="https://www.linkedin.com/in/bmtgoncalves/">@bmtgoncalves</a><br>
			Email: <a href="info@data4sci.com">info@data4sci.com</a><br>
			Schedule a Call: <a href="https://data4sci.com/call">https://data4sci.com/call</a>
	  </p>
	</td>
 </tr>
</table>
