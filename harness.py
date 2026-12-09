"""From Loop to Harness: a compact, framework-free agentic harness.

Companion module for the PyData Global 2026 talk. Each section below is built
step by step in one of the notebooks; later notebooks import the earlier
sections from here.

    01 - The Bare Loop            providers (the one LLM call everything wraps)
    02 - Typed Tools              TypedTool, the demo tool registry
    03 - Plans as Graphs          PlanDAG, execute_dag, error classes
    04 - Tiered Memory            MemoryStore, WorkingMemory, build_context
    05 - Planner, Worker, Critic  verification tiers and the three roles
    06 - Budgets and Tracing      Budget, Tracer, Orchestrator
"""
from __future__ import annotations

import asyncio
import json
import math
import random
import re
import threading
import time
import uuid
from collections import deque
from dataclasses import asdict, dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any, Callable, Optional

from pydantic import BaseModel, ConfigDict, Field, ValidationError


# ============================================================================
# 01 - Providers: the one LLM call everything else wraps
# ============================================================================

# Roles whose replies are parsed as JSON by the code that asked for them.
STRUCTURED_ROLES = {"planner", "replanner", "summarizer", "aggregator", "critic"}


class LLMProvider:
    """The whole LLM interface: two strings in, one string out.

    `role` says who is asking (planner, critic, ...). `on_usage` is an optional
    hook that receives (role, input_tokens, output_tokens) after every call;
    the budget tracker of notebook 06 plugs in there.
    """

    model: str = "unknown"
    on_usage: Optional[Callable[[str, int, int], None]] = None

    def complete(self, system: str, user: str, role: str = "default") -> str:
        raise NotImplementedError

    def _report(self, role: str, tokens_in: int, tokens_out: int) -> None:
        if self.on_usage is not None:
            self.on_usage(role, tokens_in, tokens_out)


def extract_json_text(text: str) -> str:
    """Pull a JSON payload out of a reply that may wrap it in fences or prose."""
    s = (text or "").strip()
    fence = re.match(r"^```(?:json)?\s*(.*?)\s*```$", s, flags=re.DOTALL | re.IGNORECASE)
    if fence:
        s = fence.group(1).strip()
    if s.startswith(("{", "[")):
        return s
    m = re.search(r"(\{.*\}|\[.*\])", s, flags=re.DOTALL)
    return m.group(1).strip() if m else s


def safe_json_loads(raw: str) -> Any:
    """Tolerant JSON parse. Raises ValueError (never a bare JSONDecodeError)."""
    try:
        return json.loads(extract_json_text(raw))
    except (json.JSONDecodeError, TypeError) as exc:
        raise ValueError(f"Reply is not valid JSON ({exc}). Reply was: {raw!r}") from exc


class AnthropicProvider(LLMProvider):
    """Claude through the official SDK. Needs credentials in the environment."""

    def __init__(self, model: str = "claude-haiku-5-5", max_tokens: int = 16000,
                 effort: str = "low"):
        import anthropic  # imported here so the mock backends need no SDK

        self._client = anthropic.Anthropic()
        self.model = model
        self.max_tokens = max_tokens
        self.effort = effort          # low | medium | high: low keeps a live demo quick

    def complete(self, system: str, user: str, role: str = "default") -> str:
        if role in STRUCTURED_ROLES:
            system += "\n\nRespond with ONLY a single JSON value. No prose, no markdown fences."
        response = self._client.messages.create(
            model=self.model,
            max_tokens=self.max_tokens,
            system=system,
            messages=[{"role": "user", "content": user}],
            output_config={"effort": self.effort},
        )
        self._report(role, response.usage.input_tokens, response.usage.output_tokens)
        if response.stop_reason == "refusal":
            raise RuntimeError("The model declined this request.")
        text = "".join(block.text for block in response.content if block.type == "text")
        return extract_json_text(text) if role in STRUCTURED_ROLES else text


class ScriptExhausted(RuntimeError):
    """The scripted replies ran out before the agent stopped asking."""


class ScriptedProvider(LLMProvider):
    """Replays a fixed list of replies, so a failure can be reproduced on demand."""

    model = "mock"

    def __init__(self, replies: list[str]):
        self._replies = list(replies)
        self.calls: list[int] = []          # prompt size (characters) of each call

    def complete(self, system: str, user: str, role: str = "default") -> str:
        if not self._replies:
            raise ScriptExhausted(f"No scripted reply left after {len(self.calls)} calls.")
        self.calls.append(len(system) + len(user))
        reply = self._replies.pop(0)
        self._report(role, (len(system) + len(user)) // 4, len(reply) // 4)
        return reply

# Mock knowledge shared by the demo tools and the mock model.
CITY_FACTS = {
    "paris":    {"population": 2_100_000,  "timezone": "CET",  "country": "France"},
    "tokyo":    {"population": 13_960_000, "timezone": "JST",  "country": "Japan"},
    "new york": {"population": 8_335_000,  "timezone": "EST",  "country": "USA"},
    "london":   {"population": 8_982_000,  "timezone": "GMT",  "country": "UK"},
    "sydney":   {"population": 5_312_000,  "timezone": "AEDT", "country": "Australia"},
}
_NOT_IN_KB = ["lisbon", "atlantis", "narnia"]   # places a planner will ask about anyway


class MockProvider(LLMProvider):
    """Rule-based stand-in for a model: deterministic, offline, free.

    It answers each role the way a well-behaved model would, with a small
    simulated latency so that parallelism is visible on the clock. Token usage
    is estimated as characters // 4.
    """

    model = "mock"

    def __init__(self, latency: float = 0.3):
        self.latency = latency

    def complete(self, system: str, user: str, role: str = "default") -> str:
        time.sleep(self.latency)
        reply = json.dumps(self._reply(user, role))
        self._report(role, (len(system) + len(user)) // 4, len(reply) // 4)
        return reply

    def _reply(self, user: str, role: str) -> dict:
        if role in ("planner", "replanner"):
            goal = self._goal(user)
            cities = self._cities(goal, include_unknown=True)
            if role == "replanner":      # drop whatever the failure report names
                failures = user.split("Failures:", 1)[-1].lower()
                cities = [c for c in cities if c not in failures]
            return self._plan(cities)
        if role == "summarizer":
            city = user.split("City:", 1)[-1].strip()
            facts = CITY_FACTS.get(city.lower(), {})
            return {"summary": f"{city.title()} is a major city in "
                               f"{facts.get('country', 'its country')}."}
        if role == "aggregator":
            facts = json.loads(user.split("FACTS:", 1)[1])
            lines = ["# City comparison", ""]
            for city, f in facts.items():
                pop = f"{f['population']:,} people" if "population" in f else "population n/a"
                tz = f"timezone {f['timezone']}" if "timezone" in f else "timezone n/a"
                lines.append(f"- **{city.title()}**: {pop}, {tz}. {f.get('summary', '')}".rstrip())
            return {"report": "\n".join(lines)}
        if role == "critic":
            goal, report = user.split("REPORT:", 1)
            missing = [c for c in self._cities(goal) if c not in report.lower()]
            ok = not missing and bool(re.search(r"\d", report))
            return {"pass": ok, "reason": "Covers every requested city with figures." if ok
                    else f"Missing cities or figures: {missing}"}
        return {"error": f"unknown role {role!r}"}

    @staticmethod
    def _goal(user: str) -> str:
        m = re.search(r"^Goal:\s*(.+)$", user, flags=re.MULTILINE | re.IGNORECASE)
        return m.group(1) if m else user

    @staticmethod
    def _cities(text: str, include_unknown: bool = False) -> list[str]:
        names = list(CITY_FACTS) + (_NOT_IN_KB if include_unknown else [])
        low = text.lower()
        return [c for _, c in sorted((low.find(c), c) for c in names if c in low)]

    @staticmethod
    def _plan(cities: list[str]) -> dict:
        nodes, upstream = [], []
        for city in cities:
            slug = city.replace(" ", "_")
            for prefix, tool in (("pop", "get_population"), ("tz", "get_timezone"),
                                 ("sum", "summarize_city")):
                nodes.append({"id": f"{prefix}_{slug}", "tool": tool,
                              "args": {"city": city}, "deps": []})
                upstream.append(f"{prefix}_{slug}")
        nodes.append({"id": "aggregate", "tool": "aggregate_report",
                      "args": {"cities": cities}, "deps": upstream})
        return {"nodes": nodes}


def make_provider(backend: str = "anthropic", **kwargs: Any) -> LLMProvider:
    """'anthropic' for live Claude, 'mock' for the offline rule-based stand-in."""
    if backend == "anthropic":
        return AnthropicProvider(**kwargs)
    if backend == "mock":
        return MockProvider(**kwargs)
    raise ValueError(f"Unknown backend {backend!r}: use 'anthropic' or 'mock'.")


# ============================================================================
# 02 - Typed tools
# ============================================================================

class ToolArgsError(ValueError):
    """The arguments failed schema validation, so the tool never ran."""


@dataclass
class TypedTool:
    name: str
    description: str
    args_model: type[BaseModel]       # Pydantic model: the single source of truth
    fn: Callable[..., Any]
    optional: bool = False            # nice-to-have: may be shed under budget pressure
    takes_inputs: bool = False        # receives the results of its dependencies

    def schema(self, provider: str = "anthropic") -> dict:
        """The tool definition, in the shape the provider's API expects."""
        params = self.args_model.model_json_schema()
        if provider == "openai":
            return {"type": "function",
                    "function": {"name": self.name, "description": self.description,
                                 "parameters": params}}
        return {"name": self.name, "description": self.description, "input_schema": params}

    def validate(self, raw_args: dict) -> BaseModel:
        """Return the validated arguments, or raise an error the model can act on."""
        try:
            return self.args_model.model_validate(raw_args)
        except ValidationError as exc:
            problems = "; ".join(
                f"{'.'.join(str(p) for p in e['loc']) or 'args'}: {e['msg']}"
                for e in exc.errors())
            raise ToolArgsError(f"Bad arguments for {self.name}: {problems}") from exc

    def run(self, raw_args: dict, inputs: Optional[dict] = None) -> Any:
        kwargs = self.validate(raw_args).model_dump()
        if self.takes_inputs:
            kwargs["inputs"] = inputs or {}
        return self.fn(**kwargs)

class CityArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")
    city: str = Field(min_length=1, description="Name of the city, e.g. 'Paris'.")


class AggregateArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")
    cities: list[str] = Field(min_length=1, description="Cities to include in the report.")


_FIELD_BY_TOOL = {"get_population": "population", "get_timezone": "timezone",
                  "summarize_city": "summary"}


def make_city_tools(llm: LLMProvider, latency: float = 0.2) -> dict[str, TypedTool]:
    """The demo registry: two lookups and two tools that call the LLM themselves."""

    def _fact(city: str, key: str) -> Any:
        time.sleep(latency)                       # stand-in for a network round trip
        facts = CITY_FACTS.get(city.lower().strip())
        if facts is None:
            raise KeyError(f"Unknown city: {city!r}")
        return facts[key]

    def get_population(city: str) -> int:
        return _fact(city, "population")

    def get_timezone(city: str) -> str:
        return _fact(city, "timezone")

    def summarize_city(city: str) -> str:
        raw = llm.complete(
            system='You summarize a city in one sentence. Return JSON: {"summary": "..."}',
            user=f"City: {city}", role="summarizer")
        return safe_json_loads(raw)["summary"]

    def aggregate_report(cities: list[str], inputs: dict) -> str:
        # Build the report from what the upstream nodes actually returned.
        facts: dict[str, dict] = {c: {} for c in cities}
        by_lower = {c.lower(): c for c in cities}
        for dep in inputs.values():
            city = by_lower.get(str(dep["args"].get("city", "")).lower())
            if city and dep["tool"] in _FIELD_BY_TOOL:
                facts[city][_FIELD_BY_TOOL[dep["tool"]]] = dep["result"]
        raw = llm.complete(
            system='Compose a markdown comparison report using only the FACTS given. '
                   'Return JSON: {"report": "..."}',
            user=f"FACTS: {json.dumps(facts)}", role="aggregator")
        return safe_json_loads(raw)["report"]

    return {
        "get_population": TypedTool("get_population", "Look up a city's population.",
                                    CityArgs, get_population),
        "get_timezone": TypedTool("get_timezone", "Look up a city's timezone.",
                                  CityArgs, get_timezone),
        "summarize_city": TypedTool("summarize_city",
                                    "Write a one-sentence narrative summary of a city.",
                                    CityArgs, summarize_city, optional=True),
        "aggregate_report": TypedTool("aggregate_report",
                                      "Compose the final markdown comparison report.",
                                      AggregateArgs, aggregate_report, takes_inputs=True),
    }


# ============================================================================
# 03 - Plans as graphs
# ============================================================================

class ErrorClass(str, Enum):
    TRANSIENT = "transient"         # timeout, rate limit    -> retry in place
    TOOL_MISUSE = "tool_misuse"     # bad arguments          -> tell the model
    MISSING_INFO = "missing_info"   # the thing isn't there  -> re-plan
    BUDGET = "budget"               # out of budget          -> stop
    FATAL = "fatal"                 # anything else          -> stop


def classify_error(exc: BaseException) -> ErrorClass:
    """Decide what kind of failure this is, because each kind has a different remedy."""
    declared = getattr(exc, "error_class", None)
    if isinstance(declared, ErrorClass):
        return declared
    name = type(exc).__name__.lower()
    if isinstance(exc, (TimeoutError, ConnectionError)) or any(
            s in name for s in ("timeout", "ratelimit", "connection", "overloaded")):
        return ErrorClass.TRANSIENT
    if isinstance(exc, ToolArgsError):
        return ErrorClass.TOOL_MISUSE
    if isinstance(exc, LookupError):
        return ErrorClass.MISSING_INFO
    return ErrorClass.FATAL

class PlanError(ValueError):
    """The plan is malformed: unknown tool, bad arguments, missing dependency, cycle."""


class SkipNode(Exception):
    """Raised by a `before_node` hook to skip a node without failing it."""


class NodeStatus(str, Enum):
    PENDING = "pending"
    RUNNING = "running"
    DONE = "done"
    FAILED = "failed"
    SKIPPED = "skipped"


@dataclass
class PlanNode:
    id: str
    tool: str
    args: dict
    deps: list[str] = field(default_factory=list)
    status: NodeStatus = NodeStatus.PENDING
    result: Any = None
    error: Optional[str] = None
    error_class: Optional[ErrorClass] = None
    attempts: int = 0
    started: float = 0.0            # seconds since the executor started
    ended: float = 0.0


@dataclass
class PlanDAG:
    nodes: dict[str, PlanNode] = field(default_factory=dict)

    @classmethod
    def from_json(cls, data: Any, tools: Optional[dict[str, TypedTool]] = None) -> "PlanDAG":
        """Parse planner output. Everything is checked here, before any tool runs."""
        if not isinstance(data, dict) or not isinstance(data.get("nodes"), list):
            raise PlanError('A plan must be an object of the form {"nodes": [...]}.')
        dag = cls()
        for n in data["nodes"]:
            try:
                node = PlanNode(id=n["id"], tool=n["tool"], args=n.get("args", {}),
                                deps=list(n.get("deps", [])))
            except (KeyError, TypeError) as exc:
                raise PlanError(f"Malformed node {n!r}: {exc}") from exc
            if node.id in dag.nodes:
                raise PlanError(f"Duplicate node id {node.id!r}.")
            dag.nodes[node.id] = node
        dag.validate(tools)
        return dag

    def validate(self, tools: Optional[dict[str, TypedTool]] = None) -> None:
        for n in self.nodes.values():
            for d in n.deps:
                if d not in self.nodes:
                    raise PlanError(f"Node {n.id!r} depends on missing node {d!r}.")
            if tools is not None:
                if n.tool not in tools:
                    raise PlanError(f"Node {n.id!r} uses unknown tool {n.tool!r}. "
                                    f"Known tools: {sorted(tools)}")
                try:
                    tools[n.tool].validate(n.args)
                except ToolArgsError as exc:
                    raise PlanError(f"Node {n.id!r}: {exc}") from exc
        self.waves()                                  # raises on a cycle

    def waves(self) -> list[list[str]]:
        """Group node ids by depth: wave k can run once waves 0..k-1 are finished."""
        depth: dict[str, int] = {}
        visiting: set[str] = set()

        def visit(nid: str) -> int:
            if nid in visiting:
                raise PlanError(f"Cycle detected at {nid!r}.")
            if nid not in depth:
                visiting.add(nid)
                depth[nid] = 1 + max((visit(d) for d in self.nodes[nid].deps), default=-1)
                visiting.discard(nid)
            return depth[nid]

        for nid in self.nodes:
            visit(nid)
        out: list[list[str]] = [[] for _ in range(max(depth.values(), default=-1) + 1)]
        for nid, d in depth.items():
            out[d].append(nid)
        return out

    def ready_nodes(self) -> list[PlanNode]:
        """PENDING nodes whose dependencies have all finished (done or skipped)."""
        finished = (NodeStatus.DONE, NodeStatus.SKIPPED)
        return [n for n in self.nodes.values()
                if n.status is NodeStatus.PENDING
                and all(self.nodes[d].status in finished for d in n.deps)]

    def is_done(self) -> bool:
        return all(n.status not in (NodeStatus.PENDING, NodeStatus.RUNNING)
                   for n in self.nodes.values())

    def failed(self) -> list[PlanNode]:
        return [n for n in self.nodes.values() if n.status is NodeStatus.FAILED]

    def sink(self) -> Optional[PlanNode]:
        """The one node nothing else depends on: where the final answer lands."""
        depended_on = {d for n in self.nodes.values() for d in n.deps}
        sinks = [n for n in self.nodes.values() if n.id not in depended_on]
        return sinks[0] if len(sinks) == 1 else None

async def execute_dag(dag: PlanDAG, tools: dict[str, TypedTool], *,
                      max_concurrent: int = 5, max_retries: int = 2,
                      before_node: Optional[Callable[[PlanNode], None]] = None,
                      on_step: Optional[Callable[[PlanNode], None]] = None) -> None:
    """Run the plan wave by wave; every ready node of a wave runs concurrently.

    A failure is recorded on its node and never raised, so one bad node cannot
    take its wave down. TRANSIENT failures are retried with backoff; anything
    else is recorded on the first attempt. `before_node` may veto a node by
    raising (SkipNode skips it, any other exception fails it).
    """
    semaphore = asyncio.Semaphore(max_concurrent)
    t0 = time.perf_counter()

    async def call_with_retries(node: PlanNode) -> Any:
        inputs = {d: {"tool": dag.nodes[d].tool, "args": dag.nodes[d].args,
                      "result": dag.nodes[d].result}
                  for d in node.deps if dag.nodes[d].status is NodeStatus.DONE}
        for attempt in range(max_retries + 1):
            node.attempts += 1
            try:
                # Tools are plain sync functions: run them in a thread so that
                # the event loop stays free for the other nodes of the wave.
                return await asyncio.to_thread(tools[node.tool].run, node.args, inputs)
            except Exception as exc:
                if classify_error(exc) is not ErrorClass.TRANSIENT or attempt == max_retries:
                    raise
                await asyncio.sleep(min(0.1 * 2 ** attempt + random.uniform(0, 0.05), 2.0))

    async def run_node(node: PlanNode) -> None:
        async with semaphore:
            node.status = NodeStatus.RUNNING
            node.started = time.perf_counter() - t0
            try:
                if before_node is not None:
                    before_node(node)
                node.result = await call_with_retries(node)
                node.status = NodeStatus.DONE
            except SkipNode as skip:
                node.status, node.error = NodeStatus.SKIPPED, str(skip)
            except Exception as exc:
                node.status = NodeStatus.FAILED
                node.error = f"{type(exc).__name__}: {exc}"
                node.error_class = classify_error(exc)
            finally:
                node.ended = time.perf_counter() - t0
                if on_step is not None:
                    on_step(node)

    while not dag.is_done():
        ready = dag.ready_nodes()
        if not ready:           # what is left depends on a failed node
            break
        await asyncio.gather(*(run_node(n) for n in ready))


# ============================================================================
# 04 - Tiered memory
# ============================================================================

_STOPWORDS = {"a", "an", "and", "the", "is", "in", "of", "on", "to", "for", "with", "each"}


def _bag(text: str) -> set[str]:
    return set(re.findall(r"\w+", text.lower())) - _STOPWORDS


def jaccard(a: str, b: str) -> float:
    """Word-overlap similarity: crude, dependency-free, good enough to teach with."""
    ba, bb = _bag(a), _bag(b)
    return len(ba & bb) / len(ba | bb) if ba and bb else 0.0


def _cosine(u: list[float], v: list[float]) -> float:
    norm = math.sqrt(sum(x * x for x in u)) * math.sqrt(sum(x * x for x in v))
    return sum(x * y for x, y in zip(u, v)) / norm if norm else 0.0


@dataclass
class Memory:
    content: str
    kind: str                         # "episodic" (what happened) | "semantic" (facts)
    meta: dict = field(default_factory=dict)
    vector: Optional[list[float]] = None


class MemoryStore:
    """Long-term memory with similarity retrieval.

    Uses Jaccard word overlap by default. Pass `embed` (text -> vector) to rank
    by cosine similarity instead; any embedding model fits behind that function.
    """

    def __init__(self, embed: Optional[Callable[[str], list[float]]] = None):
        self._items: list[Memory] = []
        self._embed = embed

    def __len__(self) -> int:
        return len(self._items)

    def add(self, content: str, kind: str, **meta: Any) -> None:
        if any(m.content == content and m.kind == kind for m in self._items):
            return                    # already known
        vector = self._embed(content) if self._embed else None
        self._items.append(Memory(content, kind, meta, vector))

    def retrieve(self, query: str, k: int = 3, kind: Optional[str] = None,
                 min_score: float = 0.0) -> list[tuple[float, Memory]]:
        pool = [m for m in self._items if kind is None or m.kind == kind]
        if self._embed:
            q = self._embed(query)
            scored = [(_cosine(q, m.vector), m) for m in pool]
        else:
            scored = [(jaccard(query, m.content), m) for m in pool]
        scored = [(s, m) for s, m in scored if s > min_score]
        return sorted(scored, key=lambda sm: sm[0], reverse=True)[:k]


@dataclass
class WorkingMemory:
    """What stays in the prompt for the current task: small and bounded."""
    goal: str
    plan_summary: str = ""
    recent: deque = field(default_factory=lambda: deque(maxlen=5))

    def note(self, text: str, max_chars: int = 160) -> None:
        text = str(text)
        self.recent.append(text if len(text) <= max_chars else text[:max_chars - 3] + "...")

    def to_prompt(self) -> str:
        parts = [f"Goal: {self.goal}"]
        if self.plan_summary:
            parts.append(f"Plan: {self.plan_summary}")
        if self.recent:
            parts.append("Recent results:")
            parts.extend(f"  - {r}" for r in self.recent)
        return "\n".join(parts)


def build_context(working: WorkingMemory, store: MemoryStore,
                  budget_chars: int = 1200, k: int = 3) -> str:
    """Working memory first, then the best episodic and semantic memories that fit.

    The result is never longer than `budget_chars`, whatever is in the store.
    """
    pieces = [working.to_prompt()]
    used = len(pieces[0])
    for kind in ("episodic", "semantic"):
        for _, memory in store.retrieve(working.goal, k=k, kind=kind):
            snippet = f"[{kind}] {memory.content}"
            if used + 1 + len(snippet) > budget_chars:
                continue              # does not fit; a shorter one still might
            pieces.append(snippet)
            used += 1 + len(snippet)
    return "\n".join(pieces)[:budget_chars]


# ============================================================================
# 05 - Planner, worker, critic
# ============================================================================

@dataclass
class Verdict:
    passed: bool
    tier: str                         # "deterministic" | "llm_judge"
    reason: str = ""


# A check looks at the report and returns None (fine) or the reason it fails.
Check = Callable[[str], Optional[str]]


def not_empty(report: str) -> Optional[str]:
    return None if report and report.strip() else "The report is empty."


def has_numbers(report: str) -> Optional[str]:
    return None if re.search(r"\d", report) else "The report contains no figures."


def mentions_all(terms: list[str]) -> Check:
    def check(report: str) -> Optional[str]:
        missing = [t for t in terms if t.lower() not in report.lower()]
        return f"Missing required terms: {missing}" if missing else None
    return check


def run_checks(report: str, checks: list[Check]) -> Verdict:
    """Tier 1: free, instant, deterministic. Stops at the first failure."""
    for check in checks:
        reason = check(report or "")
        if reason:
            return Verdict(False, "deterministic", reason)
    return Verdict(True, "deterministic", "All deterministic checks passed.")


def llm_judge(report: str, goal: str, llm: LLMProvider) -> Verdict:
    """Tier 2: a model grades the report. Slower and costs tokens."""
    raw = llm.complete(
        system="You are a strict grader. Given a GOAL and a REPORT, decide whether the "
               'report satisfies the goal. Return JSON: {"pass": true|false, "reason": "..."}',
        user=f"GOAL:\n{goal}\n\nREPORT:\n{report}", role="critic")
    try:
        data = safe_json_loads(raw)
        return Verdict(bool(data["pass"]), "llm_judge", str(data.get("reason", "")))
    except (ValueError, KeyError, TypeError) as exc:
        return Verdict(False, "llm_judge", f"Judge reply was malformed: {exc}")


def verify(report: str, goal: str, checks: list[Check], llm: LLMProvider,
           use_judge: bool = True) -> Verdict:
    """Cheap checks first; only a report that survives them reaches the LLM judge."""
    verdict = run_checks(report, checks)
    if not verdict.passed or not use_judge:
        return verdict
    return llm_judge(report, goal, llm)

PLANNER_SYSTEM = """You are a Planner. Given a goal and some context, produce a dependency
graph of tool calls that satisfies the goal.

Return ONLY JSON of this shape:
{"nodes": [{"id": "...", "tool": "...", "args": {...}, "deps": ["..."]}, ...]}

Nodes with no unmet deps run in parallel. Exactly one final node must depend on
every other node and produce the answer. Use only these tools:
<<TOOLS_JSON>>
"""


class PlannerAgent:
    """Contract: context in, a *valid* PlanDAG out, or PlanError."""

    def __init__(self, llm: LLMProvider, tools: dict[str, TypedTool], max_repairs: int = 1):
        self._llm, self._tools, self._max_repairs = llm, tools, max_repairs
        self.attempts = 0             # LLM calls used by the last plan

    def _ask(self, user: str, role: str) -> PlanDAG:
        schemas = json.dumps([t.schema() for t in self._tools.values()], indent=2)
        system = PLANNER_SYSTEM.replace("<<TOOLS_JSON>>", schemas)
        self.attempts = 0
        while True:
            self.attempts += 1
            raw = self._llm.complete(system=system, user=user, role=role)
            try:
                dag = PlanDAG.from_json(safe_json_loads(raw), self._tools)
                if dag.sink() is None:
                    raise PlanError("A plan needs exactly one final node that nothing depends on.")
                return dag
            except ValueError as exc:             # includes PlanError
                if self.attempts > self._max_repairs:
                    raise PlanError(f"No valid plan after {self.attempts} attempts: {exc}") from exc
                user += f"\n\nYour previous plan was rejected: {exc}\nReturn a corrected plan."

    def plan(self, context: str) -> PlanDAG:
        return self._ask(context, role="planner")

    def replan(self, context: str, failed_dag: PlanDAG) -> PlanDAG:
        failures = "\n".join(f"- node {n.id} ({n.tool} {n.args}): {n.error}"
                             for n in failed_dag.failed())
        return self._ask(f"{context}\n\nThe previous plan did not complete.\n"
                         f"Failures:\n{failures}\n"
                         "The tools have no data for those inputs, so repeating a failed call, "
                         "or trying another spelling, will fail again. Return an amended plan "
                         "that leaves the failed steps out and still produces a final answer "
                         "from what is available.", role="replanner")


class WorkerAgent:
    """Contract: executes the plan it is given; every node ends in a recorded state.
    It never plans and never judges."""

    def __init__(self, tools: dict[str, TypedTool], max_concurrent: int = 5):
        self._tools, self._max_concurrent = tools, max_concurrent

    async def execute(self, dag: PlanDAG, **hooks: Any) -> None:
        await execute_dag(dag, self._tools, max_concurrent=self._max_concurrent, **hooks)


class CriticAgent:
    """Contract: a report in, a Verdict out. It never edits the report."""

    def __init__(self, llm: LLMProvider):
        self._llm = llm

    def judge(self, report: str, goal: str, checks: list[Check],
              use_judge: bool = True) -> Verdict:
        return verify(report, goal, checks, self._llm, use_judge=use_judge)


# ============================================================================
# 06 - Budgets and tracing
# ============================================================================

# USD per million tokens (input, output). Checked 2026-11; update before trusting.
PRICES_PER_MTOK = {
    "claude-haiku-5-5": (0.10, 0.50),
    "claude-sonnet-5-5": (2.00, 10.00),
    "claude-opus-5-5": (4.00, 20.00),
    "mock": (0.10, 0.50),             # the mock is billed like Haiku, for illustration
}


class BudgetExceeded(RuntimeError):
    error_class = ErrorClass.BUDGET


@dataclass
class Budget:
    """One tracker for the four things an agent can run out of."""
    max_tokens: int = 50_000
    max_tool_calls: int = 30
    max_seconds: float = 120.0
    max_cost_usd: float = 0.05

    tokens_in: int = 0
    tokens_out: int = 0
    tool_calls: int = 0
    cost_usd: float = 0.0
    started: float = field(default_factory=time.perf_counter)
    _lock: threading.Lock = field(default_factory=threading.Lock, repr=False)

    def charge(self, *, tokens_in: int = 0, tokens_out: int = 0,
               cost_usd: float = 0.0, tool_calls: int = 0) -> None:
        with self._lock:              # tools run in threads
            self.tokens_in += tokens_in
            self.tokens_out += tokens_out
            self.cost_usd += cost_usd
            self.tool_calls += tool_calls

    def usage(self) -> dict[str, float]:
        """Fraction of each limit used so far."""
        return {
            "tokens": (self.tokens_in + self.tokens_out) / self.max_tokens,
            "tool_calls": self.tool_calls / self.max_tool_calls,
            "seconds": (time.perf_counter() - self.started) / self.max_seconds,
            "cost_usd": self.cost_usd / self.max_cost_usd,
        }

    def pressure(self) -> float:
        """How close the tightest limit is: 0 = untouched, 1 = exhausted."""
        return max(self.usage().values())

    def binding(self) -> str:
        """Name of the limit that is currently tightest."""
        usage = self.usage()
        return max(usage, key=usage.get)

    def has_room(self) -> bool:
        return self.pressure() < 1.0

@dataclass
class TraceEvent:
    run_id: str
    seq: int
    t: float                          # seconds since the run started
    kind: str                         # plan | llm | tool | skip | verify
    name: str
    status: str = "ok"
    duration_ms: int = 0
    tokens_in: int = 0
    tokens_out: int = 0
    cost_usd: float = 0.0
    pressure: float = 0.0
    detail: str = ""


class Tracer:
    """Append-only event log: events are added, never edited or removed.
    With a `path`, each event is also written as one JSON line as it happens."""

    def __init__(self, path: Optional[Path | str] = None):
        self.run_id = uuid.uuid4().hex[:8]
        self.events: list[TraceEvent] = []
        self._path = Path(path) if path else None
        self._t0 = time.perf_counter()
        self._lock = threading.Lock()

    def record(self, kind: str, name: str, **fields: Any) -> TraceEvent:
        with self._lock:
            if "detail" in fields:
                fields["detail"] = str(fields["detail"])[:200]
            event = TraceEvent(run_id=self.run_id, seq=len(self.events),
                               t=round(time.perf_counter() - self._t0, 4),
                               kind=kind, name=name, **fields)
            self.events.append(event)
            if self._path:
                self._path.parent.mkdir(parents=True, exist_ok=True)
                with self._path.open("a") as fh:
                    fh.write(json.dumps(asdict(event)) + "\n")
            return event

    def dump(self) -> list[dict]:
        return [asdict(e) for e in self.events]

SHED_AT = 0.5             # pressure at which optional nodes are skipped
CHEAP_VERIFY_AT = 0.8     # pressure at which the LLM judge is skipped


@dataclass
class RunResult:
    goal: str
    status: str                       # ok | failed_verify | failed_execute | failed_plan | budget
    report: Optional[str]
    verdict: Optional[Verdict]
    dag: Optional[PlanDAG]
    budget: Budget
    tracer: Tracer
    replans: int = 0
    degraded: list[str] = field(default_factory=list)


class Orchestrator:
    """Wires the pieces together: memory -> plan -> execute -> verify -> remember.
    It owns no domain logic; it routes, charges the budget and writes the trace."""

    def __init__(self, llm: LLMProvider, tools: dict[str, TypedTool], memory: MemoryStore,
                 *, max_replans: int = 1, max_concurrent: int = 5,
                 context_chars: int = 1200, trace_path: Optional[Path | str] = None):
        self.llm, self.tools, self.memory = llm, tools, memory
        self.max_replans, self.context_chars, self.trace_path = max_replans, context_chars, trace_path
        self.planner = PlannerAgent(llm, tools)
        self.worker = WorkerAgent(tools, max_concurrent)
        self.critic = CriticAgent(llm)

    async def run(self, goal: str, required_terms: list[str],
                  budget: Optional[Budget] = None) -> RunResult:
        budget = budget or Budget()
        budget.started = time.perf_counter()
        tracer = Tracer(self.trace_path)
        working = WorkingMemory(goal)
        degraded: list[str] = []
        dag: Optional[PlanDAG] = None
        replans = 0
        price_in, price_out = PRICES_PER_MTOK.get(self.llm.model, PRICES_PER_MTOK["mock"])

        def on_usage(role: str, tokens_in: int, tokens_out: int) -> None:
            # Every LLM call, wherever it happens, lands here.
            cost = (tokens_in * price_in + tokens_out * price_out) / 1e6
            budget.charge(tokens_in=tokens_in, tokens_out=tokens_out, cost_usd=cost)
            tracer.record("llm", role, tokens_in=tokens_in, tokens_out=tokens_out,
                          cost_usd=cost, pressure=budget.pressure())

        def before_node(node: PlanNode) -> None:
            # The gate every tool call passes through.
            if self.tools[node.tool].optional and budget.pressure() >= SHED_AT:
                raise SkipNode(f"optional step shed at pressure {budget.pressure():.2f}")
            if not budget.has_room():
                raise BudgetExceeded(f"{budget.binding()} limit reached")
            budget.charge(tool_calls=1)

        def on_step(node: PlanNode) -> None:
            budget.charge(tool_calls=max(0, node.attempts - 1))      # retries are calls too
            skipped = node.status is NodeStatus.SKIPPED
            if skipped:
                degraded.append(f"shed {node.id}")
            tracer.record("skip" if skipped else "tool", node.id, status=node.status.value,
                          duration_ms=int((node.ended - node.started) * 1000),
                          pressure=budget.pressure(),
                          detail=node.result if node.status is NodeStatus.DONE else node.error)
            if node.status is NodeStatus.DONE:
                working.note(f"{node.id} = {node.result}")

        def finish(status: str, report: Optional[str] = None,
                   verdict: Optional[Verdict] = None) -> RunResult:
            outcome = f"{verdict.tier}: {verdict.reason}" if verdict else "no report produced"
            self.memory.add(f"Task: {goal[:100]} -> {status} ({outcome})", kind="episodic")
            return RunResult(goal, status, report, verdict, dag, budget, tracer, replans, degraded)

        self.llm.on_usage = on_usage
        try:
            # --- 1. plan, 2. execute; re-plan when information turns out to be missing ---
            while True:
                if not budget.has_room():
                    return finish("budget")
                context = build_context(working, self.memory, self.context_chars)
                t0 = time.perf_counter()
                try:
                    dag = self.planner.replan(context, dag) if dag else self.planner.plan(context)
                except PlanError as exc:
                    tracer.record("plan", "planner", status="failed", detail=exc,
                                  pressure=budget.pressure())
                    return finish("failed_plan")
                tracer.record("plan", "replan" if replans else "plan",
                              duration_ms=int((time.perf_counter() - t0) * 1000),
                              pressure=budget.pressure(), detail=f"{len(dag.nodes)} nodes")
                working.plan_summary = f"{len(dag.nodes)} nodes in {len(dag.waves())} waves"

                await self.worker.execute(dag, before_node=before_node, on_step=on_step)

                classes = {n.error_class for n in dag.failed()}
                if not classes:
                    break
                if ErrorClass.BUDGET in classes:
                    return finish("budget")
                if ErrorClass.MISSING_INFO in classes and replans < self.max_replans:
                    replans += 1
                    continue
                return finish("failed_execute")

            sink = dag.sink()
            if sink is None or sink.status is not NodeStatus.DONE:
                return finish("failed_execute")
            report = str(sink.result)

            # --- 3. verify, with the cheap tier only when the budget is tight ---
            use_judge = budget.pressure() < CHEAP_VERIFY_AT
            if not use_judge:
                degraded.append("skipped LLM judge")
            t0 = time.perf_counter()
            checks = [not_empty, mentions_all(required_terms), has_numbers]
            verdict = self.critic.judge(report, goal, checks, use_judge=use_judge)
            tracer.record("verify", verdict.tier, status="ok" if verdict.passed else "failed",
                          duration_ms=int((time.perf_counter() - t0) * 1000),
                          pressure=budget.pressure(), detail=verdict.reason)

            # --- 4. remember what was learned ---
            for node in dag.nodes.values():
                if node.status is NodeStatus.DONE and node is not sink \
                        and not self.tools[node.tool].optional:
                    self.memory.add(f"{node.tool} {json.dumps(node.args)} -> {node.result}",
                                    kind="semantic")
            return finish("ok" if verdict.passed else "failed_verify", report, verdict)
        finally:
            self.llm.on_usage = None


# ============================================================================
# Plotting
# ============================================================================

# --- plotting helper (not part of the harness proper) ---

_STATUS_STYLE = {
    "pending": ("#898781", "○"), "running": ("#2a78d6", "▶"), "done": ("#0ca30c", "✓"),
    "failed": ("#d03b3b", "✕"), "skipped": ("#c98a00", "–"),
}


def plot_dag(dag: PlanDAG, title: str = "Plan DAG") -> None:
    """Draw the plan left to right, one column per wave, cards tinted by status."""
    import matplotlib.pyplot as plt
    from matplotlib.colors import to_rgb
    from matplotlib.lines import Line2D
    from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
    from matplotlib.path import Path as MplPath

    def tint(color: str, strength: float = 0.12) -> tuple:
        return tuple(1 - strength * (1 - c) for c in to_rgb(color))

    columns = dag.waves()
    card_w, card_h, dx, dy = 3.0, 0.78, 4.2, 1.05
    pos = {}
    for w, col in enumerate(columns):
        top = (len(col) - 1) * dy / 2
        for k, nid in enumerate(col):
            pos[nid] = (w * dx, top - k * dy)
    tallest = max(len(col) for col in columns)
    y_top = (tallest - 1) * dy / 2 + card_h / 2

    with plt.style.context("default"):
        fig, ax = plt.subplots(
            figsize=(2 + (len(columns) - 1) * dx * 0.7 + card_w * 0.7,
                     1.8 + (tallest - 1) * dy * 0.7 + card_h * 0.7), dpi=110)
        ax.set_aspect("equal")
        ax.axis("off")
        for node in dag.nodes.values():
            x1, y1 = pos[node.id]
            for dep in node.deps:
                x0, y0 = pos[dep]
                p0, p3 = (x0 + card_w / 2, y0), (x1 - card_w / 2 - 0.1, y1)
                xm = (p0[0] + p3[0]) / 2
                path = MplPath([p0, (xm, y0), (xm, y1), p3],
                               [MplPath.MOVETO, MplPath.CURVE4, MplPath.CURVE4, MplPath.CURVE4])
                ax.add_patch(FancyArrowPatch(path=path, arrowstyle="-|>", mutation_scale=10,
                                             lw=1.0, color="#b3b2ab", zorder=1))
        for nid, (x, y) in pos.items():
            node = dag.nodes[nid]
            color, glyph = _STATUS_STYLE[node.status.value]
            ax.add_patch(FancyBboxPatch((x - card_w / 2, y - card_h / 2), card_w, card_h,
                                        boxstyle="round,pad=0.04,rounding_size=0.16",
                                        facecolor=tint(color), edgecolor=color, lw=1.4, zorder=2))
            ax.text(x - card_w / 2 + 0.3, y, glyph, ha="center", va="center", fontsize=11,
                    color=color, fontweight="bold", zorder=3)
            ax.text(x - card_w / 2 + 0.6, y + 0.15, node.id, ha="left", va="center",
                    fontsize=10, fontweight="bold", color="#0b0b0b", zorder=3)
            ax.text(x - card_w / 2 + 0.6, y - 0.18, node.tool, ha="left", va="center",
                    fontsize=8, family="monospace", color="#52514e", zorder=3)
        for w in range(len(columns)):
            ax.text(w * dx, y_top + 0.3, f"wave {w}", ha="center", va="bottom",
                    fontsize=9, color="#898781")
        ax.text(-card_w / 2, y_top + 0.85, title, ha="left", va="bottom",
                fontsize=13, fontweight="bold")
        present = [s for s in _STATUS_STYLE
                   if any(n.status.value == s for n in dag.nodes.values())]
        fig.legend(handles=[Line2D([], [], marker="o", linestyle="", markersize=8,
                                   markerfacecolor=_STATUS_STYLE[s][0], markeredgecolor="none",
                                   label=f"{_STATUS_STYLE[s][1]} {s}") for s in present],
                   loc="lower center", ncol=len(present), frameon=False, fontsize=9)
        ax.set_xlim(-card_w / 2 - 0.4, (len(columns) - 1) * dx + card_w / 2 + 0.4)
        ax.set_ylim(-y_top - 0.6, y_top + 1.4)
        plt.show()
