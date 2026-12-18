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
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from email.utils import parsedate_to_datetime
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
TRACKING_PARAMETERS = {
    'utm_source', 'utm_medium', 'utm_campaign', 'utm_term', 'utm_content',
    'gclid', 'fbclid',
}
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


class ToolEvidenceError(RuntimeError):
    """The tool transport worked, but its payload cannot support a grounded answer."""


class EmptyFeedError(ToolEvidenceError):
    """The RSS document has no usable entries or has an unexpected structure."""


class EvidenceRedirectError(ToolEvidenceError):
    """Evidence was silently replaced by content from a different host."""


class GroundingError(ToolEvidenceError):
    """The model cited evidence that was not returned by the tool."""


class WindowEligibilityError(ToolEvidenceError):
    """A real feed item was cited even though it is outside the requested window."""


def _window_bounds(hours: int, limit: int) -> None:
    if not 1 <= hours <= 720:
        raise ValueError('hours must be between 1 and 720')
    if not 1 <= limit <= 15:
        raise ValueError('limit must be between 1 and 15')


def canonicalize_url(url: str) -> str:
    """Conservative identity key; the original URL remains stored separately."""
    parts = urllib.parse.urlsplit(url.strip())
    if parts.scheme.lower() not in {'http', 'https'} or not parts.hostname:
        raise ValueError(f'Invalid evidence URL: {url!r}')
    host = parts.hostname.lower()
    port = parts.port
    if port and not ((parts.scheme.lower() == 'http' and port == 80) or (parts.scheme.lower() == 'https' and port == 443)):
        host = f'{host}:{port}'
    path = parts.path or '/'
    if path != '/':
        path = path.rstrip('/')
    query = urllib.parse.urlencode([
        (key, value) for key, value in urllib.parse.parse_qsl(parts.query, keep_blank_values=True)
        if key.lower() not in TRACKING_PARAMETERS
    ], doseq=True)
    # Scheme and fragment do not distinguish a post; path and non-tracking query do.
    return urllib.parse.urlunsplit(('', host, path, query, ''))


def _item_url(item: ET.Element) -> str:
    return (item.findtext('link', '') or '').strip()


def parse_rss_document(xml_text: str, hours: int, limit: int, now: dt.datetime | None = None) -> dict[str, Any]:
    """Parse feed evidence while keeping window eligibility separate from identity."""
    _window_bounds(hours, limit)
    now = now or dt.datetime.now(dt.UTC)
    cutoff = now - dt.timedelta(hours=hours)
    try:
        root = ET.fromstring(xml_text)
    except ET.ParseError as exc:
        raise EmptyFeedError(f'RSS XML is not parseable: {exc}') from exc
    if root.tag.lower() != 'rss' or root.find('channel') is None:
        raise EmptyFeedError('Expected an RSS document with a channel')
    items = root.findall('./channel/item')
    if not items:
        raise EmptyFeedError('RSS channel contains zero entries; refusing to claim that no news exists')

    all_entries = []
    for item in items:
        url = _item_url(item)
        published_raw = item.findtext('pubDate', '') or ''
        try:
            published = parsedate_to_datetime(published_raw)
        except (TypeError, ValueError) as exc:
            raise EmptyFeedError(f'RSS entry has an invalid pubDate: {published_raw!r}') from exc
        if not url:
            raise EmptyFeedError('RSS entry has no source link')
        canonicalize_url(url)
        if published.tzinfo is None:
            published = published.replace(tzinfo=dt.UTC)
        description = item.findtext('description', '') or ''
        all_entries.append({
            'title': (item.findtext('title', '') or '').strip(),
            'url': url,
            'published': published.isoformat(),
            'summary': re.sub(r'\s+', ' ', re.sub(r'<[^>]+>', ' ', description)).strip()[:700],
            '_published_dt': published,
        })

    eligible = [entry for entry in all_entries if cutoff <= entry['_published_dt'] <= now + dt.timedelta(minutes=5)]
    selected = eligible[:limit]
    out_of_window_urls = [
        entry['url'] for entry in all_entries
        if entry not in eligible
    ]
    newest_published = max(all_entries, key=lambda entry: entry['_published_dt'])['published']
    for entry in all_entries:
        entry.pop('_published_dt', None)
    return {
        'entries': selected,
        'total_entries': len(all_entries),
        'newest_published': newest_published,
        'out_of_window_urls': out_of_window_urls,
        'status': 'ok' if selected else 'no_matching_posts',
    }


def parse_rss(xml_text: str, hours: int, limit: int, now: dt.datetime | None = None) -> list[dict[str, Any]]:
    """Backward-compatible entry-only parser used by the original tests."""
    return parse_rss_document(xml_text, hours, limit, now)['entries']


def _response_url(response: Any, fallback: str) -> str:
    geturl = getattr(response, 'geturl', None)
    return geturl() if callable(geturl) else fallback


def _assert_same_host(original_url: str, final_url: str, evidence_kind: str) -> None:
    original_host = (urllib.parse.urlsplit(original_url).hostname or '').lower()
    final_host = (urllib.parse.urlsplit(final_url).hostname or '').lower()
    if not final_host or original_host != final_host:
        raise EvidenceRedirectError(
            f'{evidence_kind} redirected off host: {original_host or "unknown"} -> {final_host or "unknown"}'
        )


def get_apify_blog(hours: int, limit: int, now: dt.datetime | None = None) -> dict[str, Any]:
    """Fetch live evidence; optional clock injection keeps fixture-based tests deterministic."""
    started = time.monotonic()
    request = urllib.request.Request(RSS_URL, headers={'User-Agent': 'ReleaseWatchAgent/1.1 (+public demo)'})
    with urllib.request.urlopen(request, timeout=30) as response:
        xml_text = response.read().decode('utf-8')
        source_final_url = _response_url(response, RSS_URL)
        http_status = getattr(response, 'status', 200)
    _assert_same_host(RSS_URL, source_final_url, 'RSS feed')
    parsed = parse_rss_document(xml_text, hours, limit, now=now)

    # Record each item's post-redirect receipt. Off-host evidence is rejected before
    # another model call, rather than being treated as the URL originally cited.
    for entry in parsed['entries']:
        item_request = urllib.request.Request(entry['url'], headers={'User-Agent': 'ReleaseWatchAgent/1.1 (+public demo)'})
        with urllib.request.urlopen(item_request, timeout=30) as response:
            response.read(1)
            entry['final_url'] = _response_url(response, entry['url'])
        _assert_same_host(entry['url'], entry['final_url'], 'RSS item')

    return {
        'source': RSS_URL,
        'source_final_url': source_final_url,
        'http_status': http_status,
        'hours': hours,
        'count': len(parsed['entries']),
        'tool_latency_ms': round((time.monotonic() - started) * 1000, 1),
        **parsed,
    }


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
            metrics['tools'].append({
                'name': name,
                'latency_ms': round((time.monotonic() - started) * 1000, 1),
                'status': result.get('status', 'ok'),
                'count': result.get('count'),
                'total_entries': result.get('total_entries'),
                'source_final_url': result.get('source_final_url'),
            })
            return output
        except Exception as exc:
            span.status = 'error'
            span.set_attribute('error.type', type(exc).__name__)
            span.set_attribute('sentry.status.message', str(exc)[:500])
            metrics['tools'].append({'name': name, 'latency_ms': round((time.monotonic() - started) * 1000, 1), 'status': 'error', 'error': type(exc).__name__})
            sentry_sdk.capture_exception(exc)
            # A transport/error payload is not evidence. Stop the turn instead of
            # letting a second model call turn missing evidence into a briefing.
            raise


def validate_grounding(final_text: str, tool_payloads: list[dict[str, Any]]) -> None:
    """Require item-level citations to be in-payload and inside the time window."""
    entries = [entry for payload in tool_payloads for entry in payload.get('entries', [])]
    if not entries:
        return
    evidence: dict[str, dict[str, Any]] = {}
    source_hosts = set()
    for entry in entries:
        original = entry['url']
        source_hosts.add((urllib.parse.urlsplit(original).hostname or '').lower())
        evidence[canonicalize_url(original)] = entry
        if entry.get('final_url'):
            evidence[canonicalize_url(entry['final_url'])] = entry
    out_of_window = {
        canonicalize_url(url)
        for payload in tool_payloads for url in payload.get('out_of_window_urls', [])
    }
    allowed_non_item = {
        canonicalize_url(url)
        for payload in tool_payloads
        for url in (payload.get('source'), payload.get('source_final_url'))
        if url
    }
    cited_urls = re.findall(r'https?://[^\s<>\[\]"\']+', final_text)
    cited_keys = []
    for raw_url in cited_urls:
        url = raw_url.rstrip(').,;:!?')
        try:
            key = canonicalize_url(url)
        except ValueError:
            continue
        cited_keys.append((key, url))
        if key in out_of_window and key not in evidence:
            raise WindowEligibilityError(f'Cited item is outside the requested window: {url}')
        if key in allowed_non_item:
            continue
        host = (urllib.parse.urlsplit(url).hostname or '').lower()
        if key not in evidence and host in source_hosts:
            raise GroundingError(f'Cited item is absent from the tool payload: {url}')
    if not any(key in evidence for key, _ in cited_keys):
        raise GroundingError('Briefing contains no source link from the tool payload')


def estimated_cost(input_tokens: int, output_tokens: int, input_rate: float = INPUT_RATE_PER_MILLION, output_rate: float = OUTPUT_RATE_PER_MILLION) -> float:
    return (input_tokens * input_rate + output_tokens * output_rate) / 1_000_000


def _reasoning_tokens(usage: Any) -> int:
    details = getattr(usage, 'completion_tokens_details', None) if usage else None
    return getattr(details, 'reasoning_tokens', 0) or 0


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
        # Follow-up turns must satisfy the same evidence contract as the first.
        tool_payloads: list[dict[str, Any]] = list(metrics.get('evidence_payloads', []))
        call_start_index = len(metrics['model_calls'])
        for _step in range(5):
            call_started = time.monotonic()
            response = client.chat.completions.create(
                model=MODEL, messages=messages, tools=TOOLS, tool_choice='auto',
                temperature=0.2, max_tokens=3000,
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
            visible_text = message.content or ''
            metrics['model_calls'].append({
                'response_id': response.id, 'requested_model': MODEL, 'response_model': response.model,
                'latency_ms': latency_ms, 'input_tokens': input_tokens, 'output_tokens': output_tokens,
                'reasoning_tokens': _reasoning_tokens(usage),
                'visible_characters': len(visible_text),
                'estimated_cost_usd': estimated_cost(input_tokens, output_tokens),
                'finish_reason': response.choices[0].finish_reason,
            })
            if response.choices[0].finish_reason == 'length':
                raise RuntimeError('Truncated visible completion (finish_reason=length)')
            messages.append(message.model_dump(exclude_none=True))
            if message.tool_calls:
                for call in message.tool_calls:
                    arguments = json.loads(call.function.arguments or '{}')
                    result = traced_tool(call.function.name, arguments, metrics)
                    payload = json.loads(result)
                    tool_payloads.append(payload)
                    metrics.setdefault('evidence_payloads', []).append(payload)
                    messages.append({'role': 'tool', 'tool_call_id': call.id, 'content': result})
                    if payload.get('status') == 'no_matching_posts':
                        final_text = (
                            f"No matching Apify blog posts were published in the requested {payload['hours']}-hour window. "
                            f"The feed was valid and contained {payload['total_entries']} entries; "
                            f"the newest entry is dated {payload['newest_published']}."
                        )
                        break
                if final_text:
                    break
                continue
            final_text = visible_text
            if not final_text.strip():
                raise RuntimeError(f'Empty visible completion (finish_reason={response.choices[0].finish_reason})')
            validate_grounding(final_text, tool_payloads)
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
        release='release-watch-agent@1.1.0',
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
