---
title: I Traced a Two-Turn AI Agent with Sentry — the Empty Response Was the Useful Signal
published: true
description: A real Python agent, three LLM calls, one RSS tool, and the Sentry trace that exposed rate limits, reasoning-token exhaustion, and a model-routing gotcha.
tags: sentrychallenge, sentry, ai, python
cover_image: https://raw.githubusercontent.com/jeffreyturov-dev/release-watch-agent/main/artifacts/sentry-trace-final.png
---

## What I Built

**Release Watch Agent** is a small Python agent that investigates the live Apify blog and then answers a follow-up question in the same conversation. It uses a real RSS tool and real OpenRouter responses—there is no canned completion hiding behind the demo.

I built it to test a question I have had with agent debugging: when an answer goes wrong, can I see whether the model, the tool, or my orchestration caused it without adding a separate observability stack?

The answer was yes, and the most useful trace came from a response that looked “successful” at the HTTP layer but contained no visible answer.

{% embed https://github.com/jeffreyturov-dev/release-watch-agent %}

**Working demo:** the [public Release Watch Agent repository](https://github.com/jeffreyturov-dev/release-watch-agent) contains the runnable agent, one-command setup, tests, real run report, and Sentry screenshots. It calls live RSS and a live model; no login or test credentials are needed to inspect the code and evidence.

The successful run produced:

| Measurement | Real result |
|---|---:|
| Conversation turns | 2 |
| LLM calls | 3 |
| RSS tool calls | 1 |
| Input tokens | 4,228 |
| Output tokens | 1,556 |
| Sum of model-call latency | 10.45 s |
| RSS tool latency | 115.7 ms |
| Estimated model cost | $0.00 (free models) |
| Unit tests | 4 passed |

The raw provider usage, timings, trace ID, conversation ID, and both answers are checked into [`artifacts/run-20261210.json`](https://github.com/jeffreyturov-dev/release-watch-agent/blob/main/artifacts/run-20261210.json).

## How I Used Sentry

I initialized Sentry before importing the OpenAI client, enabled tracing, and explicitly allowed GenAI inputs and outputs for this public-data demo:

```python
import sentry_sdk

sentry_sdk.init(
    dsn=os.environ["SENTRY_DSN"],
    traces_sample_rate=1.0,
    environment="demo",
    data_collection={
        "gen_ai": {"inputs": True, "outputs": True},
    },
)
```

The OpenAI integration automatically created the `gen_ai.chat` spans. I added two manual boundaries using Sentry's documented GenAI conventions:

- `gen_ai.invoke_agent` around each complete agent turn;
- `gen_ai.execute_tool` around the RSS fetch, with its arguments, result, and error status.

That produced a useful hierarchy instead of three unrelated API requests:

```text
invoke_agent Release Watch Agent
├── chat …                         3.67 s
├── execute_tool get_apify_blog  115.70 ms
│   └── GET blog.apify.com/rss/   106.27 ms
└── chat …                         2.67 s

invoke_agent Release Watch Agent  # follow-up turn
└── chat …                         4.11 s
```

I also called `sentry_sdk.ai.set_conversation_id()` once and reused the UUID across both turns. Sentry's **Conversations** view then showed the full transcript, three LLM calls, 5.7K tokens, one tool, and zero errors. This is much closer to how I debug an agent than reading isolated stdout lines.

![The two-turn Sentry conversation, including the real tool call and both answers](https://raw.githubusercontent.com/jeffreyturov-dev/release-watch-agent/main/artifacts/sentry-conversation.png)

The full waterfall made the timing split explicit: the RSS tool was not the bottleneck; model generation was.

![Sentry trace with agent, model, tool, and HTTP spans](https://raw.githubusercontent.com/jeffreyturov-dev/release-watch-agent/main/artifacts/sentry-trace-final.png)

## The Debugging Part: Three Failures, Three Different Causes

### 1. The paid model failed before generating anything

My first configuration used `openai/gpt-4o-mini` through an OpenRouter account without purchased credits. The trace showed a fast failed model request and the application recorded the provider's HTTP 402. I did not buy credits for the demo; I changed the route to free models only.

### 2. A free model was upstream rate-limited

A specific free Gemma route then returned HTTP 429 from the shared upstream pool. Sentry preserved the failed model call beside the agent invocation, so this was visibly a provider/routing problem—not an RSS parsing bug.

I added OpenRouter's documented `models` fallback array, restricted to `:free` routes so failover cannot unexpectedly introduce a paid request:

```python
response = client.chat.completions.create(
    model=MODEL,
    messages=messages,
    tools=TOOLS,
    max_tokens=1200,
    extra_body={
        "models": [
            MODEL,
            "google/gemma-4-26b-a4b-it:free",
            "openrouter/free",
        ],
        "reasoning": {"effort": "low"},
    },
)
```

### 3. The empty response was the interesting bug

One run completed its HTTP requests but returned an empty second answer. The Sentry trace showed a **24.53-second** model call with **900 output tokens** and a `length` finish reason. That pointed to output-token exhaustion, including reasoning, rather than a network timeout.

I lowered requested reasoning effort, increased the visible-output budget, and added an explicit guard against accepting an empty final completion. The next run returned both answers normally with `stop` finish reasons.

The important lesson: **HTTP 200 plus a trace is not the same as a useful agent answer.** Token usage, finish reason, latency, and the final message need to be inspected together.

## A Model-Routing Gotcha

The successful request asked for `liquid/lfm-3-1.7b:free`, but OpenRouter's fallback selected `meta/muse-ember-1.1:free`.

Sentry kept the requested model in the chat span while the provider response and my local report retained the actual response model. That distinction matters for debugging and cost: if I priced every call using only the originally requested model, my accounting could be wrong.

My cost estimate is intentionally boring in this run: all selected routes were free, so it is `$0.00`. Tokens and latency are measured; the cost line is not presented as a billing statement.

## What I Learned

1. **Name the agent span.** `gen_ai.agent.name` makes the Agents dashboard filterable and turns anonymous LLM calls into an inspectable agent run.
2. **End the model span before executing its tool.** Model latency and tool latency then remain separate instead of hiding one inside the other.
3. **Keep requested and actual models.** Automatic routing makes this essential for both debugging and cost analysis.
4. **Treat empty visible output as a failure mode.** A completed request can still be an unsuccessful turn.
5. **Conversation IDs and trace IDs solve different problems.** My two turns share one trace here, but the conversation UUID is what makes the transcript semantics explicit and would also group turns across separate traces.
6. **Prompt capture is a deliberate privacy choice.** I enabled it because the only tool input is a public blog feed. A production agent should disable input/output collection wherever prompts can contain secrets or personal data.

## Bonus: Conversations and Wasted Tokens

The **Conversations** view was the bonus feature that made the debugging story click. It grouped the initial investigation, the real `get_apify_blog` call, and the follow-up planning answer into one transcript. The failing free-router attempt also made wasted output visible: one turn spent 900 output tokens and 24.53 seconds without producing a usable visible answer. Seeing that beside the successful `stop` responses gave me a concrete regression check, not just a vague sense that the model was “being weird.”

## Try It

The repository includes the agent, tool parser, tests, environment template, real run report, and screenshots:

```bash
python -m venv .venv
. .venv/bin/activate
pip install -r requirements.txt
export OPENROUTER_API_KEY='...'
export SENTRY_DSN='...'
python src/agent.py --hours 168 --output artifacts/run.json
```

The implementation is small enough to read in one sitting, but the instrumentation is the same structure I would use for a larger tool-using agent: agent → model → tool → model → answer, with the whole conversation available when the answer needs debugging.

*Built for the Sentry Agent Tracing Challenge using Sentry's Python SDK 3.0.2 and OpenAI SDK integration.*
