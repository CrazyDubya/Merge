"""The daily tool-call limit applies per UTC day, including across restarts."""

import json
from datetime import datetime, timezone

import pytest

from mad import models
from mad.agent import Agent, AgentConfig
from mad.models import Stakes


class FakeDatetime(datetime):
    current = datetime(2026, 3, 1, 23, 59, 59, tzinfo=timezone.utc)

    @classmethod
    def now(cls, tz=None):
        return cls.current.astimezone(tz)


@pytest.fixture
def clock(monkeypatch):
    monkeypatch.setattr(models, "datetime", FakeDatetime)
    monkeypatch.setattr(FakeDatetime, "current", FakeDatetime.current)
    return FakeDatetime


def next_day(clock):
    clock.current = datetime(2026, 3, 2, 0, 0, 0, tzinfo=timezone.utc)


def test_limit_lifts_at_midnight_utc(clock):
    stakes = Stakes(daily_tool_limit=2)
    stakes.deduct(0.0)
    stakes.deduct(0.0)
    assert stakes.budget_exceeded()

    next_day(clock)
    assert not stakes.budget_exceeded()
    stakes.deduct(0.0)
    assert stakes.daily_tool_calls == 1
    stakes.deduct(0.0)
    assert stakes.budget_exceeded()


def test_new_day_does_not_refill_resource_budget(clock):
    stakes = Stakes(resource_budget=10.0)
    stakes.deduct(4.0)
    next_day(clock)
    stakes.deduct(1.0)
    assert stakes.resource_budget == 5.0


def test_agent_recovers_the_next_day(clock):
    agent = Agent(stakes=Stakes(daily_tool_limit=1))
    assert agent.process_input("hello")["type"] != "error"
    assert agent.process_input("hello")["code"] == "ALL_PLANS_DENIED"
    next_day(clock)
    assert agent.process_input("hello")["type"] != "error"


def test_restart_keeps_todays_count_but_not_yesterdays(clock, tmp_path):
    config = AgentConfig(data_dir=tmp_path)
    Agent(config=config, stakes=Stakes(daily_tool_limit=1)).process_input("hello")

    assert Agent(config=config).process_input("hello")["code"] == "ALL_PLANS_DENIED"
    next_day(clock)
    assert Agent(config=config).process_input("hello")["type"] != "error"


def test_state_saved_without_a_date_is_not_stuck(clock, tmp_path):
    """Files from before the date was stored may hold an exhausted count."""
    config = AgentConfig(data_dir=tmp_path)
    Agent(config=config).process_input("hello")
    path = tmp_path / "stakes.json"
    saved = json.loads(path.read_text())
    saved.pop("daily_calls_date", None)
    saved["daily_tool_calls"] = 100
    path.write_text(json.dumps(saved))

    assert Agent(config=config).process_input("hello")["type"] != "error"
