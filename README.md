# CroweAgents

A small Python framework for tool-using language model agents, held only on an unmerged branch; the default branch has no code.

## Status

experimental

The default branch (`main`) holds one commit from 2025-08-18: an MIT LICENSE file and nothing else. The code lives on the branch `claude/implement-feature-mkhp0rxj5e09mm0f-9rMO7`, one commit dated 2026-01-17, never merged and never reviewed. No commits since. It has not been published to PyPI (checked 2026-09-10: no `crowe-agents` package exists).

## Install and first run

Checked out and run on 2026-09-10 from the branch above, using only its own `pyproject.toml`:

```
git fetch origin claude/implement-feature-mkhp0rxj5e09mm0f-9rMO7
git checkout claude/implement-feature-mkhp0rxj5e09mm0f-9rMO7
uv venv .venv
uv pip install --python .venv/bin/python -e ".[dev]"
.venv/bin/python -m pytest -q
```

Output:

```
...................................                                      [100%]
35 passed in 0.66s
```

The tests use a built-in mock provider (`MockLLMProvider`). No network call was made.

## What runs today

On the branch only:

- `src/crowe_agents/agent.py`: an `Agent` class that loops between a provider and tools, bounded by `max_iterations`.
- `src/crowe_agents/tools.py`: a `@tool` decorator that turns a plain or async function into a tool with a JSON schema.
- `src/crowe_agents/memory.py`: conversation, sliding window, and summary memory classes.
- `src/crowe_agents/providers/openai.py` and `providers/anthropic.py`: adapters for the OpenAI and Anthropic SDKs. Not exercised against a real endpoint here.
- `tests/`: 35 unit tests, all passing with the mock provider.
- `examples/`: two scripts that need a provider key. Not run.

On `main`: nothing.

## Roadmap

No roadmap is committed. The one open decision is whether to merge the branch into `main` or delete it.

## Limits

This is a skeleton, not a product. It has no persistence beyond process memory, no retry or rate-limit handling, no cost tracking, and no evaluation. The provider adapters have not been verified against live services in this repository. The `calculate` example in the branch README uses `eval`; do not run it on untrusted input. Do not use it for anything where a wrong tool call has a cost.

## License and contact

MIT (see LICENSE).

Contact: michael@crowelogic.com
