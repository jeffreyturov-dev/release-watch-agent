# Release Watch Agent — Sentry Agent Tracing

A small, real AI agent that reads the public Apify engineering blog, calls an RSS tool, and produces a two-turn release briefing. It exists to demonstrate **Sentry Agent Tracing end to end**: agent spans, automatically instrumented OpenAI-compatible model calls, tool spans, token/cost accounting, and multi-turn Conversations.

No canned model output is used. The checked-in run report is generated from real RSS and real OpenRouter responses; run timestamps, tokens and costs come from the provider responses and monotonic timings.

## Trace shape

```text
Conversation: shared UUID across two turns
├── invoke_agent Release Watch Agent       gen_ai.invoke_agent
│   ├── chat liquid/lfm-3-1.7b:free            gen_ai.chat (automatic)
│   ├── execute_tool get_apify_blog        gen_ai.execute_tool (manual)
│   └── chat liquid/lfm-3-1.7b:free            gen_ai.chat (automatic)
└── invoke_agent Release Watch Agent       gen_ai.invoke_agent (turn 2)
    └── chat liquid/lfm-3-1.7b:free            gen_ai.chat (automatic)
```

The OpenAI SDK is auto-instrumented by Sentry. The agent and tool boundaries use Sentry's documented GenAI span attributes so the waterfall, Agents dashboard, token usage and Conversations view all have the right context.

## Quick start

Requirements: Python 3.10+, an OpenRouter API key, and a Sentry DSN with Tracing enabled.

```bash
python -m venv .venv
. .venv/bin/activate
pip install -r requirements.txt
export OPENROUTER_API_KEY='...'
export SENTRY_DSN='https://...@o....ingest.de.sentry.io/...'
python src/agent.py --hours 168 --output artifacts/run.json
```

The command runs two turns in one Conversation, flushes Sentry, and writes a local JSON report with trace IDs, real model text, latency, token totals and estimated cost. Public RSS content is the only tool input; do not put private prompts in this demo.

## Why these spans matter

- **`invoke_agent`**: total turn latency and final output, rather than a disconnected list of LLM calls.
- **automatic `gen_ai.chat`**: provider/model, prompt and response, finish reason and token usage from the OpenAI SDK integration.
- **`execute_tool`**: isolates RSS/network time from model time and makes tool failures visible.
- **shared Conversation ID**: groups the initial investigation and follow-up planning turn without inventing an ID from a trace.
- **local metrics**: monotonic per-call latency plus provider token counts; the selected free OpenRouter model has a `$0` estimate, while `estimated_cost` accepts published per-token rates when a paid model is configured.

## Privacy

The example sets `data_collection={"gen_ai": {"inputs": True, "outputs": True}}` so prompts and outputs are visible in Sentry, as the challenge requires. It uses public blog content and a synthetic user ID only. For a production agent, disable input/output collection where appropriate and never paste secrets or personal data into prompts.

## Evidence guards

Transport success is not treated as a successful turn. The agent now:

- rejects malformed RSS, zero-entry feeds and off-host redirects before another model call;
- distinguishes a valid empty time window (`no_matching_posts`) from a broken feed;
- records both original and final URLs, with conservative canonicalization that preserves identifying query parameters;
- requires item-level citations to belong to the fetched payload and the requested window;
- records visible characters, reasoning tokens, finish reason and the actual response model on every model call.

## Tests

```bash
pytest -q
```

The 21 tests cover RSS filtering, valid-empty versus broken feeds, redirect receipts, model-call stopping points, citation grounding/window eligibility (including follow-up turns), URL canonicalization, empty/truncated visible-output metrics, tool argument validation and cost aggregation. The integration run is separate and requires the two environment variables above.

## References

- [Sentry Python Agent Tracing](https://docs.sentry.io/platforms/python/agent-tracing/)
- [OpenAI integration](https://docs.sentry.io/platforms/python/agent-tracing/openai/)
- [Manual GenAI instrumentation](https://docs.sentry.io/platforms/python/agent-tracing/manual-instrumentation/)
- [OpenRouter Free Model Router](https://openrouter.ai/docs/guides/routing/free-model-router)
