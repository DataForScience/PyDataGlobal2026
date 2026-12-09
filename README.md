# From Loop to Harness: Building Reliable LLM Agents in Pure Python

![GitHub](https://img.shields.io/github/license/DataForScience/PyDataGlobal2026)
[![Twitter @data4sci](https://img.shields.io/twitter/follow/data4sci)](https://twitter.com/intent/follow?screen_name=data4sci)
![GitHub top language](https://img.shields.io/github/languages/top/DataForScience/PyDataGlobal2026)
![GitHub repo size](https://img.shields.io/github/repo-size/DataForScience/PyDataGlobal2026)
![GitHub last commit](https://img.shields.io/github/last-commit/DataForScience/PyDataGlobal2026)

[![Data For Science Substack](https://img.shields.io/badge/Data_For_Science-Subscribe-blue)](https://data4sci.substack.com/)
[![Data Science Briefing](https://img.shields.io/badge/Sunday_Briefing-Subscribe-blue)](https://data4science.ck.page/a63d4cc8d9)

### Code to accompany the [PyData Global 2026 session](https://pretalx.com/pydata-global-2026/talk/AZGH7L/) by Data For Science.

Bare bones agents are just a short loop around one LLM API call, and they break in predictable ways: tools get invalid arguments, context grows without bound, costs spike, and bad outputs ship unchecked. These notebooks build a complete agentic harness from scratch in pure Python, one testable step at a time: typed tools, parallel plan execution, tiered memory, output verification, and hard budgets.

The notebooks run against live Claude by default. Each one also runs offline, with no API key, against a rule-based mock model: a one-line change at the top.

## Setup

Install [uv](https://docs.astral.sh/uv/) if you don't have it yet:

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
```

Install dependencies and launch Jupyter:

```bash
uv sync
uv run jupyter notebook
```

## Schedule

The six notebooks are paced for a one-hour session.

| Time | Notebook | What it covers |
| :--: | :-- | :-- |
| 0:00 | **[01 - The Bare Loop](./01%20-%20The%20Bare%20Loop.ipynb)** | The whole agent in about a dozen lines, and the four ways it fails |
| 0:08 | **[02 - Typed Tools](./02%20-%20Typed%20Tools.ipynb)** | Pydantic models that validate arguments at runtime and generate provider-ready JSON schemas |
| 0:18 | **[03 - Plans as Graphs](./03%20-%20Plans%20as%20Graphs.ipynb)** | The planner emits a DAG; a small asyncio scheduler runs independent steps concurrently under a semaphore cap |
| 0:29 | **[04 - Tiered Memory](./04%20-%20Tiered%20Memory.ipynb)** | Working, episodic and semantic memory, with similarity retrieval under a strict character budget |
| 0:38 | **[05 - Planner, Worker, Critic](./05%20-%20Planner%2C%20Worker%2C%20Critic.ipynb)** | Three roles with narrow prompts and testable contracts; cheap deterministic checks first, LLM judge for the survivors |
| 0:48 | **[06 - Budgets and Tracing](./06%20-%20Budgets%20and%20Tracing.ipynb)** | One tracker for tokens, tool calls, time and cost that degrades the pipeline under pressure; an append-only event log; the full harness assembled |
| 0:58 | Q&A | |

Each notebook builds one piece inline and ends with a **Tests** section that checks that piece's contract without a model. The finished pieces live in [`harness.py`](./harness.py), which later notebooks import from, so any notebook can be run on its own.

## Live model or mock

By default the notebooks call Claude (`claude-haiku-5-5`) through the official SDK, so you need `ANTHROPIC_API_KEY` set in the environment Jupyter is launched from. A full pass through all six notebooks costs a fraction of a cent.

To run offline instead, set `BACKEND = "mock"` in the "Pick a backend" cell of notebooks 02, 03, 05 and 06. Notebook 04 makes no model calls. Notebook 01 always uses Claude for its one working run; its failure demos are scripted so that they happen on demand.

With a live model, plans, reports, timings and token counts differ from run to run. The Tests sections check the harness's contracts, not the model's exact wording.

## Going further

The material here is condensed from the [LLMs for Science](https://github.com/DataForScience/LLMs) series, which goes deeper:

- [Building a Basic Agentic Harness](https://data4sci.substack.com/p/building-a-basic-agentic-harness)
- [Building an Advanced Agentic Harness](https://data4sci.substack.com/p/building-an-advanced-agentic-harness)
- [Evaluating Your Agentic Harness](https://data4sci.substack.com/p/evaluating-your-agentic-harnesses)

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
