# rota

Declarative networks of LLM agents over a guarded workspace.

A rota network is a `rota.yaml` file: agents with prompt files and models,
wired together with `from`/`to` links. Agents run as tool-using
[OpenCode](https://opencode.ai) sessions inside strict guardrails - they read
the input workspace, edit the output workspace, and gate agents decide
`valid`/`invalid` on the work. rota is domain-agnostic: nothing in the core
knows or cares what the workspaces contain. Documentation pipelines are one use case; code review,
configuration rewrites, and any tree-of-work transformation fit the same model.

## Install

```sh
uv add rota        # or: pip install rota
```

Requires Python >= 3.11 and a running OpenCode background service for real
runs (`opencode service status` to check).

## Quickstart

For instance, a network that refines a body of documentation until a reviewer
approves it:

```yaml
name: doc-refine

harness: opencode
prompts: prompts/
input: docs/          # the read surface - agents may read here and in output/
output: dist/         # the write surface - materialized from input at run start

agents:
  surveyor:
    model: openrouter/z-ai/glm-5.3
    prompt: surveyor.md
    to:
      - agent: polisher

  polisher:
    model: openrouter/z-ai/glm-5.3
    prompt: polisher.md
    from:
      - agent: surveyor
      - agent: reviewer      # invalid verdicts come back here
    to:
      - agent: reviewer

  reviewer:                   # gate: read-only session + constrained decision
    model: openrouter/openai/gpt-5.2
    prompt: reviewer.md
    decision: [valid, invalid]
    from:
      - agent: polisher
    to:
      - agent: polisher
        when: invalid
      - agent: auditor
        when: valid

  auditor:
    model: openrouter/z-ai/glm-5.3
    prompt: auditor.md
    from:
      - agent: reviewer
    # no `to`: sink - its report rides in context and the run result
```

Run it from the directory containing `rota.yaml`:

```sh
rota run
```

Or embed it:

```python
import rota

net = rota.load("rota.yaml")
result = net.run()
print(result.status)        # 'completed'
print(result.diff())       # input vs output - the deliverable
```

## The model in one page

**Workspace.** `input:` and `output:` are access guardrails, not just paths.
Each agent activation receives its own independent workspace copy (seeded from
`input:` for entry agents, from its predecessor, or joined when multiple `from`
branches converge); agents may read under `input:` and their own copy and write
only to their own copy. Gates get no write tools at all - read-only is enforced
structurally by the harness, not by prompt discipline. `input:` stays pristine;
at run completion the final deliverable is materialized at `output:`.
`diff input output` at run end is the deliverable; delete `output:` to roll
back. Rota refuses to overwrite an existing output path.

**Agents.** Each agent runs as a fresh OpenCode session (tool-using,
multi-step) with permissions derived from those guardrails. Prompt files are
plain text or Markdown with no special template syntax (safe for prompts
containing code snippets with `{{ }}` or `{% %}`). The engine appends the
workspace paths (`input` and `output`) and prior agent context from agents that
handled the content prior automatically when invoking each session.

**Gates.** An agent with a `decision:` list is a gate. It runs a read-only
session that reports findings, then commits a verdict through a constrained
decision call - the answer must be one of the declared values or the run
fails closed with a structured error. Gates pass the workspace through
untouched; only routing changes. Their report is the verdict's reason.

**Wiring.** `from` is a list of `{agent}` entries and `to` is a list of
`{agent, when?}` links, mirrored on both ends (a `to: X` requires X's `from`
to list me, and vice versa - the loader validates it). `when` is only allowed on
`to` links and is either a declared decision value of the sender (`when: invalid`)
or a text predicate against the sender's last response: `{contains: ...}`,
`{equals: ...}`, `{matches: <regex>}`, `{not: ...}`, `{all: [...]}`,
`{any: [...]}`. Agents with no `from` are entries; agents with no `to` are
sinks. A link without `when` always fires.

**Implicit context.** Each branch carries its own lineage of prior agent
contributions - producers contribute their response text, gates contribute their
decision and reason - and latest-wins bounds cycles within that lineage. When
upstream agents have handled the content prior, the engine attaches a
`## Prior agent context` section to the prompt so downstream agents (and retried
producers after an `invalid` gate verdict) see what happened along that path
without seeing unrelated branches.

**Execution.** Parallel and deterministic: independent ready agents run
concurrently on isolated workspace copies, and results fold in definition order.
When multiple `from` agents feed into an agent, it waits until every active
upstream `from` branch has finished, then merges their workspace edits (failing
cleanly on overlapping/conflicting edits) and prior contexts into one hand-off
before running. Multiple terminal branches also merge at finalization. The run
completes when nothing remains to run and the final output is materialized.
Failures are statuses, not exceptions: a failed run returns a `RunResult` with a
structured error (agent, action, cause) and a full trace, and leaves the partial
output workspace in place.

**Cost.** Harnesses report per-step usage; OpenCode sessions carry cost and
token counts natively. `RunResult` exposes `cost`, `usage`, `cost_by_agent`,
and per-step figures in the trace. Unpriceable steps contribute zero - the
run cost is what was measured, never a guess.

## Python API

```python
import rota

net = rota.load("rota.yaml")            # or rota.load(dict)

result = net.run()                       # uses the YAML's environment
result = net.run(                        # every YAML key has a run() keyword;
    input="docs/",                       # run() > YAML > precise error
    output="dist/",
    harness=rota.OpenCodeHarness(url=None, retries=2),
    prompts="prompts/",
)

result.name              # 'doc-refine'
result.status            # 'completed' | 'failed'
result.error             # structured failure, or None
result.output            # the output workspace path
result.diff()            # unified diff, input vs output
result.context           # final context map
result.trace             # per-step records: agent, action, text/decision, cost, usage
result.cost              # total USD spent
result.cost_by_agent     # per-agent spend
result.to_json()

print(net.inspect())     # ASCII rendering of the graph
```

### Harnesses

All model access goes through the `Harness` interface (`run_session`,
`decide`, `validate_models`) - the engine never touches the network itself.
Harnesses are built-ins, added by the maintainer as time permits; there is no
user registration mechanism. The scalar `harness:` key (or `run(harness=...)`,
or `--harness`) selects from the fixed built-in list; Python callers may also
pass any object implementing the Harness protocol directly via
`run(harness=...)`, which is how test suites and embedding pipelines stub
model access.

- `opencode` - the real thing: sessions with guardrail permissions, constrained
  gate decisions, model validation, discovery, retries. Things it resolves for
  you:
  - **Service URL and password**: explicit `url=`/`password=` >
    `OPENCODE_SERVICE_URL`/`OPENCODE_URL` and
    `OPENCODE_SERVICE_PASSWORD`/`OPENCODE_PASSWORD` > `opencode service status`
    and OpenCode's registration file (`~/.config/opencode/service-prod.json`) >
    default port.
  - **Gate verdicts**: when a workspace `location` is present (all `Network.run`
    calls), verdicts run inside a short-lived, deny-all session at that
    location via `/api/session/{id}/generate`, ensuring models resolve at the
    same location as the sessions themselves and reporting token/cost usage.
    When `location` is omitted on a standalone `DecisionRequest`, rota tries
    `generate/decisions` first and falls back to `generate/text` on
    `UnsupportedModelError` (cached per model). Either way, the answer is
    validated against the declared vocabulary fail-closed, and gate prompt files
    never carry verdict instructions.
  - **Deny-all permission ruleset**: every session's rules begin with
    `{"action": "*", "resource": "*", "effect": "deny"}` before the
    workspace-shaped allows (`read` on input and output, `glob`/`grep` for
    workspace discovery, `edit` on output only). Because OpenCode evaluates
    rules last-match-wins, the catch-all deny acts as the floor and anything
    not explicitly granted - shell, automations, session management, MCP, code
    mode - falls through to deny: never an unanswered `ask`, and never the
    default allow-everything policy. (OpenCode V2 has no per-agent tool
    allowlist, so the deny-first ruleset is the structural control.)
  - **Headless permission answering**: OpenCode sessions pause when a tool use
    resolves to `ask`, and a paused session waits for a client - rota is the
    client. During a run it answers every pending request itself: grant only
    what the guardrails already allow, reject everything else with a reason,
    and bound the whole wait by the harness timeout. A rota run cannot hang
    on a permission ask.
  - **Failure forensics**: a failed session is kept on the service for
    inspection (its ID is in the error), and the error carries a digest of its
    recent messages and tool calls.

- `openrouter` - direct OpenRouter Chat Completions harness for remote/CI
  environments (such as GitHub Actions) where no OpenCode server is running:
  - **Authentication**: reads `OPENROUTER_API_KEY` from the environment (or
    explicit `OpenRouterHarness(api_key=...)`) and `OPENROUTER_BASE_URL` if
    overriding the API endpoint. Missing or unauthorized keys fail fast before
    any agent runs.
  - **Model refs**: accepts both OpenRouter IDs (`z-ai/glm-5.3`) and
    OpenCode-style `openrouter/` prefixes (`openrouter/z-ai/glm-5.3`), plus
    optional `#variant` reasoning-effort suffixes.
  - **Workspace guardrails**: runs an in-process tool loop (`read_file`,
    `list_files`, `grep`, plus `write_file`/`edit_file`/`delete_file` for
    producers) strictly jailed to `input`/`output`; read-only gates receive no
    write tools at all. Gate verdicts use a single-turn completion validated
    fail-closed against the declared vocabulary.

One deployment note (for `opencode`): OpenCode resolves models **per location**, and a run's
sessions execute at the common parent of `input:` and `output:`. Locations
resolve lazily - a directory the service has never served may return an
empty model list on first contact (rota polls briefly to let it warm up), and
a workspace parent outside any OpenCode-served tree may resolve no models at
all. rota's run-start validation reports the enabled models it resolved for
the actual location, so a misplaced workspace fails fast with an actionable
message rather than a confusing session error.

### The step protocol (durable execution)

`net.run()` is just a loop over a pure transition function. The same two
functions can run as Temporal workflow code, with actions as activities -
identical semantics, no rewrite:

```python
state = rota.RunState.begin(net, env)          # small, JSON-serializable
while actions := rota.next_actions(net, state):
    results = execute_in_parallel(actions)      # YOUR side effects:
    for result in results:                      #   Materialize / Session / Decide / Finalize
        state = rota.apply(net, state, result)
```

`next_actions`/`apply` do no I/O, read no clock, roll no dice: replay-safe by
construction (`next_action` is also available when single-stepping).
`RunEnv.build(...)` is the driver-side setup step (paths, prompt files,
validation).

## CLI

```
rota run [--input PATH] [--output PATH] [--prompts DIR] [--harness NAME]
```

Runs `./rota.yaml`. Flags mirror the `run()` keywords; resolution is flag >
YAML key > error. Exit codes: `0` completed, `1` failed, `2` startup error.

## Layout

```
rota.yaml          the network
prompts/           one prompt file per agent
docs/              input workspace (any file or directory)
dist/              output workspace (created at run start)
```

Relative paths inside `rota.yaml` resolve relative to `rota.yaml`'s directory,
so `rota.load("path/to/rota.yaml").run()` is portable across working
directories. Paths passed via `net.run(...)` overrides or CLI flags
(`--input`, `--output`, `--prompts`) resolve relative to the current working
directory. A network may omit `harness`/`prompts`/`input`/`output` entirely and
supply them per run - the same network definition can serve many input/output
pairs.

## Testing your networks

The library ships no fake harness - stub model access belongs to your test
suite, and the `Harness` protocol makes that a few lines:

```python
from rota import Harness, SessionRequest, SessionResult, DecisionRequest, DecisionResult


class StubHarness(Harness):
    def __init__(self, script):
        self.script = script
        self.calls = []

    def run_session(self, request: SessionRequest) -> SessionResult:
        self.calls.append(request)
        return SessionResult(text=self.script.get(request.agent, "done"))

    def decide(self, request: DecisionRequest) -> DecisionResult:
        self.calls.append(request)
        return DecisionResult(decision=self.script.get(request.agent, "valid"))


stub = StubHarness({
    "surveyor": "Plan: standardize terminology.",
    "reviewer": "invalid",
})
result = net.run(input=..., output=tmp, harness=stub)
```

Because the engine is deterministic, a scripted run replays byte-identically -
a lightweight golden-test mechanism. (rota's own suite carries a fuller
scripted harness in `tests/conftest.py`, including loop-iteration scripting
and usage recording; copy it if that's useful.)

## Not in v1 (by design)

Session-less one-shot generation, prompt-injection fencing of workspace
content, staging/promote atomic output, per-agent budgets, additional
harnesses, caching, richer `when` subjects, error-link routing, deterministic
script agents, iteration history in context. The design document
(`~/.opencode/plan/rota.md`) records the rationale and the deferred list.
