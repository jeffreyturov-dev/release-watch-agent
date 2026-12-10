import datetime as dt
import importlib.util
from pathlib import Path

import pytest

SPEC = importlib.util.spec_from_file_location('agent', Path(__file__).parents[1] / 'src' / 'agent.py')
agent = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(agent)

NOW = dt.datetime(2026, 12, 10, 12, tzinfo=dt.UTC)
RSS = '''<?xml version="1.0"?><rss><channel>
<item><title>Fresh</title><link>https://example.com/fresh</link><pubDate>Wed, 10 Dec 2026 09:00:00 GMT</pubDate><description>&lt;p&gt;New   parser&lt;/p&gt;</description></item>
<item><title>Old</title><link>https://example.com/old</link><pubDate>Mon, 01 Dec 2026 09:00:00 GMT</pubDate><description>Old news</description></item>
</channel></rss>'''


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


def test_execute_tool_rejects_bad_types_before_network():
    with pytest.raises(ValueError):
        agent.execute_tool('get_apify_blog', {'hours': '168', 'limit': 8})
    with pytest.raises(ValueError):
        agent.execute_tool('unknown', {'hours': 168, 'limit': 8})


def test_cost_and_tool_contract():
    assert agent.estimated_cost(1000, 1000, 0.15, 0.60) == pytest.approx(0.00075)
    function = agent.TOOLS[0]['function']
    properties = function['parameters']['properties']
    assert properties['hours']['minimum'] == 1
    assert properties['hours']['maximum'] == 720
    assert properties['limit']['maximum'] == 15
    assert function['parameters']['additionalProperties'] is False
