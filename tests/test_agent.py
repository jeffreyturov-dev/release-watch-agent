import datetime as dt
import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

SPEC = importlib.util.spec_from_file_location('agent', Path(__file__).parents[1] / 'src' / 'agent.py')
agent = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(agent)

NOW = dt.datetime(2026, 12, 10, 12, tzinfo=dt.UTC)
RSS = '''<?xml version="1.0"?><rss><channel>
<item><title>Fresh</title><link>https://example.com/fresh</link><pubDate>Wed, 10 Dec 2026 09:00:00 GMT</pubDate><description>&lt;p&gt;New   parser&lt;/p&gt;</description></item>
<item><title>Old</title><link>https://example.com/old</link><pubDate>Mon, 01 Dec 2026 09:00:00 GMT</pubDate><description>Old news</description></item>
</channel></rss>'''


class FakeHTTPResponse:
    def __init__(self, body=b'', final_url='https://blog.apify.com/rss/', status=200):
        self.body = body
        self.final_url = final_url
        self.status = status

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return None

    def read(self, _size=-1):
        return self.body

    def geturl(self):
        return self.final_url


class FakeMessage:
    def __init__(self, content=None, tool_calls=None):
        self.content = content
        self.tool_calls = tool_calls or []

    def model_dump(self, exclude_none=True):
        value = {'role': 'assistant', 'content': self.content}
        if self.tool_calls:
            value['tool_calls'] = self.tool_calls
        return value


class FakeCompletion:
    def __init__(self, message, response_id='resp-1', finish_reason='stop'):
        details = SimpleNamespace(reasoning_tokens=7)
        self.id = response_id
        self.model = 'actual/free-model:free'
        self.choices = [SimpleNamespace(message=message, finish_reason=finish_reason)]
        self.usage = SimpleNamespace(prompt_tokens=10, completion_tokens=20, completion_tokens_details=details)


class FakeCompletions:
    def __init__(self, responses):
        self.responses = iter(responses)
        self.calls = []

    def create(self, **kwargs):
        self.calls.append(kwargs)
        return next(self.responses)


class FakeClient:
    def __init__(self, responses):
        self.chat = SimpleNamespace(completions=FakeCompletions(responses))


def tool_call(arguments=None):
    return SimpleNamespace(
        id='call-1',
        function=SimpleNamespace(name='get_apify_blog', arguments=json.dumps(arguments or {'hours': 168, 'limit': 8})),
    )


def metrics():
    return {'model_calls': [], 'tools': []}


def test_parse_rss_filters_and_cleans():
    entries = agent.parse_rss(RSS, hours=168, limit=8, now=NOW)
    assert entries == [{
        'title': 'Fresh', 'url': 'https://example.com/fresh',
        'published': '2026-12-10T09:00:00+00:00', 'summary': 'New parser',
    }]


def test_parse_rss_limit_and_bounds():
    assert agent.parse_rss(RSS, hours=720, limit=1, now=NOW)[0]['title'] == 'Fresh'
    with pytest.raises(ValueError):
        agent.parse_rss(RSS, hours=0, limit=1, now=NOW)
    with pytest.raises(ValueError):
        agent.parse_rss(RSS, hours=1, limit=16, now=NOW)


def test_empty_or_broken_feed_is_not_a_valid_empty_window():
    with pytest.raises(agent.EmptyFeedError):
        agent.parse_rss_document('<rss><channel></channel></rss>', 168, 8, NOW)
    with pytest.raises(agent.EmptyFeedError):
        agent.parse_rss_document('<html></html>', 168, 8, NOW)
    with pytest.raises(agent.EmptyFeedError):
        agent.parse_rss_document('not xml', 168, 8, NOW)


def test_valid_empty_window_preserves_feed_evidence():
    result = agent.parse_rss_document(RSS, hours=1, limit=8, now=NOW)
    assert result['status'] == 'no_matching_posts'
    assert result['entries'] == []
    assert result['total_entries'] == 2
    assert result['newest_published'] == '2026-12-10T09:00:00+00:00'
    assert result['out_of_window_urls'] == ['https://example.com/fresh', 'https://example.com/old']


def test_conservative_url_identity_keeps_content_query():
    original = 'HTTPS://Blog.Apify.com/post/?utm_source=newsletter&edition=fr#section'
    key = agent.canonicalize_url(original)
    assert key == '//blog.apify.com/post?edition=fr'
    assert agent.canonicalize_url('https://blog.apify.com/post?edition=de') != key


def test_feed_off_host_redirect_is_rejected(monkeypatch):
    monkeypatch.setattr(agent.urllib.request, 'urlopen', lambda *args, **kwargs: FakeHTTPResponse(RSS.encode(), 'https://cdn.example.net/rss'))
    with pytest.raises(agent.EvidenceRedirectError):
        agent.get_apify_blog(168, 8)


def test_item_off_host_redirect_is_rejected(monkeypatch):
    def fetch(request, timeout):
        url = request.full_url
        if url == agent.RSS_URL:
            return FakeHTTPResponse(RSS.encode(), agent.RSS_URL)
        return FakeHTTPResponse(b'<html>', 'https://mirror.example.net/fresh')

    monkeypatch.setattr(agent.urllib.request, 'urlopen', fetch)
    with pytest.raises(agent.EvidenceRedirectError, match='RSS item'):
        agent.get_apify_blog(168, 8, now=NOW)


def test_item_final_url_is_recorded(monkeypatch):
    def fetch(request, timeout):
        url = request.full_url
        if url == agent.RSS_URL:
            return FakeHTTPResponse(RSS.encode(), agent.RSS_URL)
        return FakeHTTPResponse(b'<html>', 'https://example.com/fresh')

    monkeypatch.setattr(agent.urllib.request, 'urlopen', fetch)
    result = agent.get_apify_blog(168, 8, now=NOW)
    assert result['entries'][0]['url'] == 'https://example.com/fresh'
    assert result['entries'][0]['final_url'] == 'https://example.com/fresh'
    assert result['source_final_url'] == agent.RSS_URL


def test_execute_tool_rejects_bad_types_before_network():
    with pytest.raises(ValueError):
        agent.execute_tool('get_apify_blog', {'hours': '168', 'limit': 8})
    with pytest.raises(ValueError):
        agent.execute_tool('unknown', {'hours': 168, 'limit': 8})


def test_broken_tool_stops_before_second_model_call(monkeypatch):
    client = FakeClient([FakeCompletion(FakeMessage(tool_calls=[tool_call()]))])
    monkeypatch.setattr(agent, 'execute_tool', lambda *args: (_ for _ in ()).throw(agent.EmptyFeedError('broken feed')))
    with pytest.raises(agent.EmptyFeedError):
        agent.run_turn(client, [], 'Investigate', metrics())
    assert len(client.chat.completions.calls) == 1


def test_valid_empty_window_stops_before_second_model_call(monkeypatch):
    client = FakeClient([FakeCompletion(FakeMessage(tool_calls=[tool_call()]))])
    monkeypatch.setattr(agent, 'execute_tool', lambda *args: {
        'status': 'no_matching_posts', 'hours': 168, 'entries': [], 'count': 0,
        'total_entries': 2, 'newest_published': '2026-12-10T09:00:00+00:00',
        'out_of_window_urls': ['https://example.com/old'],
    })
    result = agent.run_turn(client, [], 'Investigate', metrics())
    assert 'No matching Apify blog posts' in result['answer']
    assert len(client.chat.completions.calls) == 1


def test_empty_visible_completion_is_measured_and_rejected():
    client = FakeClient([FakeCompletion(FakeMessage(content=''))])
    run_metrics = metrics()
    with pytest.raises(RuntimeError, match='Empty visible completion'):
        agent.run_turn(client, [], 'Investigate', run_metrics)
    assert len(client.chat.completions.calls) == 1
    assert run_metrics['model_calls'][0]['visible_characters'] == 0
    assert run_metrics['model_calls'][0]['reasoning_tokens'] == 7
    assert run_metrics['model_calls'][0]['response_model'] == 'actual/free-model:free'


def test_truncated_visible_completion_is_rejected():
    client = FakeClient([FakeCompletion(FakeMessage(content='Partial answer'), finish_reason='length')])
    run_metrics = metrics()
    with pytest.raises(RuntimeError, match='Truncated visible completion'):
        agent.run_turn(client, [], 'Investigate', run_metrics)
    assert run_metrics['model_calls'][0]['finish_reason'] == 'length'
    assert run_metrics['model_calls'][0]['visible_characters'] == len('Partial answer')


def grounded_payload():
    return {
        'status': 'ok', 'hours': 168, 'count': 1,
        'entries': [{'title': 'Fresh', 'url': 'https://example.com/fresh', 'final_url': 'https://example.com/fresh'}],
        'out_of_window_urls': ['https://example.com/old'],
        'total_entries': 2,
    }


def test_grounded_answer_runs_two_model_calls(monkeypatch):
    responses = [
        FakeCompletion(FakeMessage(tool_calls=[tool_call()])),
        FakeCompletion(FakeMessage(content='Fresh parser: https://example.com/fresh')),
    ]
    client = FakeClient(responses)
    monkeypatch.setattr(agent, 'execute_tool', lambda *args: grounded_payload())
    result = agent.run_turn(client, [], 'Investigate', metrics())
    assert 'Fresh parser' in result['answer']
    assert len(client.chat.completions.calls) == 2


def test_unknown_or_missing_citation_fails_grounding():
    with pytest.raises(agent.GroundingError, match='absent'):
        agent.validate_grounding('Invented: https://example.com/not-in-feed', [grounded_payload()])
    with pytest.raises(agent.GroundingError, match='no source link'):
        agent.validate_grounding('A fluent answer without evidence', [grounded_payload()])


def test_out_of_window_citation_has_distinct_failure():
    with pytest.raises(agent.WindowEligibilityError):
        agent.validate_grounding('Old item: https://example.com/old', [grounded_payload()])


def test_tracking_citation_matches_without_widening_identity():
    agent.validate_grounding('Fresh: https://example.com/fresh/?utm_source=test', [grounded_payload()])
    changed = grounded_payload()
    changed['entries'][0]['url'] = 'https://example.com/fresh?edition=fr'
    changed['entries'][0]['final_url'] = 'https://example.com/fresh?edition=fr'
    with pytest.raises(agent.GroundingError):
        agent.validate_grounding('Wrong edition: https://example.com/fresh?edition=de', [changed])


def test_feed_source_is_allowed_but_does_not_replace_item_citation():
    payload = grounded_payload()
    payload['source'] = 'https://example.com/rss/'
    payload['source_final_url'] = 'https://example.com/rss/'
    agent.validate_grounding('Feed: https://example.com/rss/; item: https://example.com/fresh', [payload])
    with pytest.raises(agent.GroundingError, match='no source link'):
        agent.validate_grounding('Feed only: https://example.com/rss/', [payload])


def test_limit_excess_is_grounding_failure_not_window_failure():
    two_fresh = RSS.replace('</channel>', '<item><title>Second fresh</title><link>https://example.com/second-fresh</link><pubDate>Wed, 10 Dec 2026 10:00:00 GMT</pubDate></item></channel>')
    parsed = agent.parse_rss_document(two_fresh, hours=168, limit=1, now=NOW)
    assert parsed['out_of_window_urls'] == ['https://example.com/old']
    with pytest.raises(agent.GroundingError):
        agent.validate_grounding('Not selected: https://example.com/second-fresh', [parsed])


def test_followup_turn_uses_prior_evidence_for_grounding():
    client = FakeClient([FakeCompletion(FakeMessage(content='Invented follow-up: https://example.com/not-in-feed'))])
    run_metrics = metrics()
    run_metrics['evidence_payloads'] = [grounded_payload()]
    with pytest.raises(agent.GroundingError):
        agent.run_turn(client, [], 'Follow up', run_metrics)
    assert len(client.chat.completions.calls) == 1


def test_cost_and_tool_contract():
    assert agent.estimated_cost(1000, 1000, 0.15, 0.60) == pytest.approx(0.00075)
    function = agent.TOOLS[0]['function']
    properties = function['parameters']['properties']
    assert properties['hours']['minimum'] == 1
    assert properties['hours']['maximum'] == 720
    assert properties['limit']['maximum'] == 15
    assert function['parameters']['additionalProperties'] is False
