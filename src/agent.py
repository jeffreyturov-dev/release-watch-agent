#!/usr/bin/env python3
"""Release Watch Agent with real tools, model calls and Sentry Agent Tracing."""
from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import re
import time
import uuid
import urllib.request
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any

import sentry_sdk
import sentry_sdk.ai

AGENT_NAME = 'Release Watch Agent'
MODEL = os.getenv('OPENROUTER_MODEL', 'liquid/lfm-3-1.7b:free')
BASE_URL = os.getenv('OPENROUTER_BASE_URL', 'https://openrouter.ai/api/v1')
RSS_URL = 'https://blog.apify.com/rss/'
INPUT_RATE_PER_MILLION = 0.0
OUTPUT_RATE_PER_MILLION = 0.0
SYSTEM = (
    'You are Release Watch Agent. Investigate the live Apify blog with the provided tool. '
    'Use only fetched evidence, preserve source links, and clearly separate facts from recommendations. '
    'Keep the final briefing under 350 words. Do not claim to have deployed anything.'
)
TOOLS = [{
    'type': 'function',
    'function': {
        'name': 'get_apify_blog',
        'description': 'Fetch and parse the live public Apify blog RSS feed, returning recent entries.',
        'parameters': {
            'type': 'object',
            'properties': {
                'hours': {'type': 'integer', 'minimum': 1, 'maximum': 720, 'description': 'Lookback window, allowed range 1–720 hours.'},
                'limit': {'type': 'integer', 'minimum': 1, 'maximum': 15, 'description': 'Maximum entries, allowed range 1–15.'},
            },
            'required': ['hours', 'limit'], 'additionalProperties': False,
        },
    },
}]


def parse_rss(xml_text: str, hours: int, limit: int, now: dt.datetime | None = None) -> list[dict[str, str]]:
    if not 1 <= hours <= 720:
        raise ValueError('hours must be between 1 and 720')
    if not 1 <= limit <= 15:
        raise ValueError('limit must be between 1 and 15')
    now = now or dt.datetime.now(dt.UTC)
    cutoff = now - dt.timedelta(hours=hours)
    root = ET.fromstring(xml_text)
    entries = []
    for item in root.findall('.//item'):
        published_raw = item.findtext('pubDate', '')
        from email.utils import parsedate_to_datetime
        published = parsedate_to_datetime(published_raw)
        if published.tzinfo is None:
            published = published.replace(tzinfo=dt.UTC)
        if published < cutoff:
            continue
        description = item.findtext('description', '') or ''
        entries.append({
            'title': (item.findtext('title', '') or '').strip(),
            'url': (item.findtext('link', '') or '').strip(),
            'published': published.isoformat(),
            'summary': re.sub(r'\s+', ' ', re.sub(r'<[^>]+>', ' ', description)).strip()[:700],
        })
        if len(entries) >= limit:
            break
    return entries


def get_apify_blog(hours: int, limit: int) -> dict[str, Any]:
    started = time.monotonic()
    request = urllib.request.Request(RSS_URL, headers={'User-Agent': 'ReleaseWatchAgent/1.0 (+public demo)'})
    with urllib.request.urlopen(request, timeout=30) as response:
        xml_text = response.read().decode('utf-8')
    entries = parse_rss(xml_text, hours, limit)
    return {'source': RSS_URL, 'hours': hours, 'count': len(entries), 'entries': entries, 'tool_latency_ms': round((time.monotonic() - started) * 1000, 1)}


def execute_tool(name: str, arguments: dict[str, Any]) -> dict[str, Any]:
    if name != 'get_apify_blog':
        raise ValueError(f'Unknown tool: {name}')
    hours, limit = arguments.get('hours'), arguments.get('limit')
    if not isinstance(hours, int) or isinstance(hours, bool) or not isinstance(limit, int) or isinstance(limit, bool):
        raise ValueError('hours and limit must be integers')
    return get_apify_blog(hours=hours, limit=limit)


def traced_tool(name: str, arguments: dict[str, Any], metrics: dict[str, Any]) -> str:
    with sentry_sdk.start_span(name=f'execute_tool {name}', attributes={
        'sentry.op': 'gen_ai.execute_tool', 'gen_ai.operation.name': 'execute_tool',
        'gen_ai.agent.name': AGENT_NAME, 'gen_ai.tool.name': name,
        'gen_ai.tool.description': TOOLS[0]['function']['description'],
        'gen_ai.tool.call.arguments': json.dumps(arguments),
    }) as span:
        started = time.monotonic()
        try:
            result = execute_tool(name, arguments)
            output = json.dumps(result, ensure_ascii=False)
            span.set_attribute('gen_ai.tool.call.result', output[:10000])
            metrics['tools'].append({'name': name, 'latency_ms': round((time.monotonic() - started) * 1000, 1), 'status': 'ok'})
            return output
        except Exception as exc:
            span.status = 'error'
            span.set_attribute('error.type', type(exc).__name__)
            span.set_attribute('sentry.status.message', str(exc)[:500])
            metrics['tools'].append({'name': name, 'latency_ms': round((time.monotonic() - started) * 1000, 1), 'status': 'error', 'error': type(exc).__name__})
            sentry_sdk.capture_exception(exc)
            return json.dumps({'error': type(exc).__name__, 'message': str(exc)[:500]})


def estimated_cost(input_tokens: int, output_tokens: int, input_rate: float = INPUT_RATE_PER_MILLION, output_rate: float = OUTPUT_RATE_PER_MILLION) -> float:
    return (input_tokens * input_rate + output_tokens * output_rate) / 1_000_000


def run_turn(client: Any, messages: list[dict[str, Any]], user_text: str, metrics: dict[str, Any]) -> dict[str, Any]:
    messages.append({'role': 'user', 'content': user_text})
    turn_started = time.monotonic()
    with sentry_sdk.start_span(name=f'invoke_agent {AGENT_NAME}', attributes={
        'sentry.op': 'gen_ai.invoke_agent', 'gen_ai.operation.name': 'invoke_agent',
        'gen_ai.agent.name': AGENT_NAME, 'gen_ai.pipeline.name': 'release-watch',
        'gen_ai.request.model': MODEL, 'gen_ai.system_instructions': SYSTEM,
        'gen_ai.input.messages': json.dumps([{'role': 'user', 'parts': [{'type': 'text', 'content': user_text}]}]),
        'gen_ai.tool.definitions': json.dumps([tool['function'] for tool in TOOLS]),
    }) as agent_span:
        trace_id = agent_span.trace_id
        final_text = ''
        call_start_index = len(metrics['model_calls'])
        for _step in range(5):
            call_started = time.monotonic()
            response = client.chat.completions.create(
                model=MODEL, messages=messages, tools=TOOLS, tool_choice='auto',
                temperature=0.2, max_tokens=1200,
                extra_body={
                    'models': [MODEL, 'google/gemma-4-26b-a4b-it:free', 'openrouter/free'],
                    'reasoning': {'effort': 'low'},
                },
            )
            latency_ms = round((time.monotonic() - call_started) * 1000, 1)
            message = response.choices[0].message
            usage = response.usage
            input_tokens = usage.prompt_tokens if usage else 0
            output_tokens = usage.completion_tokens if usage else 0
            metrics['model_calls'].append({
                'response_id': response.id, 'requested_model': MODEL, 'response_model': response.model,
                'latency_ms': latency_ms, 'input_tokens': input_tokens, 'output_tokens': output_tokens,
                'estimated_cost_usd': estimated_cost(input_tokens, output_tokens),
                'finish_reason': response.choices[0].finish_reason,
            })
            messages.append(message.model_dump(exclude_none=True))
            if message.tool_calls:
                for call in message.tool_calls:
                    arguments = json.loads(call.function.arguments or '{}')
                    result = traced_tool(call.function.name, arguments, metrics)
                    messages.append({'role': 'tool', 'tool_call_id': call.id, 'content': result})
                continue
            final_text = message.content or ''
            if not final_text.strip():
                raise RuntimeError(f'Empty visible completion (finish_reason={response.choices[0].finish_reason})')
            break
        else:
            raise RuntimeError('Agent did not finish within five model calls')
        agent_span.set_attribute('gen_ai.output.messages', json.dumps([{'role': 'assistant', 'parts': [{'type': 'text', 'content': final_text}]}]))
        turn_calls = metrics['model_calls'][call_start_index:]
        agent_span.set_attribute('gen_ai.usage.input_tokens', sum(call['input_tokens'] for call in turn_calls))
        agent_span.set_attribute('gen_ai.usage.output_tokens', sum(call['output_tokens'] for call in turn_calls))
        return {'trace_id': trace_id, 'user': user_text, 'answer': final_text, 'latency_ms': round((time.monotonic() - turn_started) * 1000, 1)}


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument('--hours', type=int, default=168)
    parser.add_argument('--output', default='artifacts/run.json')
    args = parser.parse_args()
    if not os.getenv('SENTRY_DSN') or not os.getenv('OPENROUTER_API_KEY'):
        raise SystemExit('SENTRY_DSN and OPENROUTER_API_KEY are required')
    sentry_sdk.init(
        dsn=os.environ['SENTRY_DSN'], traces_sample_rate=1.0, environment='demo',
        release='release-watch-agent@1.0.0',
        data_collection={'gen_ai': {'inputs': True, 'outputs': True}},
    )
    # Import after Sentry initialization so the OpenAI integration is active from the first call.
    from openai import OpenAI
    client = OpenAI(api_key=os.environ['OPENROUTER_API_KEY'], base_url=BASE_URL)
    conversation_id = str(uuid.uuid4())
    sentry_sdk.ai.set_conversation_id(conversation_id)
    sentry_sdk.set_user({'id': 'demo_public_blog_reader'})
    messages: list[dict[str, Any]] = [{'role': 'system', 'content': SYSTEM}]
    metrics: dict[str, Any] = {'model_calls': [], 'tools': []}
    turns = [
        f'Fetch Apify blog posts from the last {args.hours} hours (limit 8). Identify engineering changes relevant to Python automation. Cite links and call the tool.',
        'Using the previous evidence, give a three-step rollout checklist for a Python maintainer. Mark anything requiring a paid third-party plan as optional.',
    ]
    completed = [run_turn(client, messages, text, metrics) for text in turns]
    sentry_sdk.flush(timeout=15)
    totals = {
        'model_calls': len(metrics['model_calls']), 'tool_calls': len(metrics['tools']),
        'input_tokens': sum(call['input_tokens'] for call in metrics['model_calls']),
        'output_tokens': sum(call['output_tokens'] for call in metrics['model_calls']),
        'latency_ms': round(sum(call['latency_ms'] for call in metrics['model_calls']), 1),
        'estimated_cost_usd': sum(call['estimated_cost_usd'] for call in metrics['model_calls']),
    }
    report = {
        'generated_at': dt.datetime.now(dt.UTC).isoformat(), 'conversation_id': conversation_id,
        'sentry_project': 'adaga-solutions/python', 'model': MODEL, 'turns': completed,
        'model_calls': metrics['model_calls'], 'tool_calls': metrics['tools'], 'totals': totals,
        'cost_note': 'Selected free OpenRouter model estimate: $0.00. Token counts and latency are measured; this is not a billing statement.',
        'evidence': 'Real Apify RSS responses and real OpenRouter model responses; no canned completion.',
    }
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + '\n')
    print(json.dumps({'output': str(output), 'conversation_id': conversation_id, 'trace_ids': [turn['trace_id'] for turn in completed], 'totals': totals}, indent=2))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
