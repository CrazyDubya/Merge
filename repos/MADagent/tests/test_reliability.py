"""Regression tests for failure paths: bad input, full queues, crashing tools, limits."""

import asyncio

import pytest

from mad.adapters import InputAdapter
from mad.agent import Agent, AgentConfig, EscalationItem
from mad.executor import Executor, ToolResult
from mad.memory import VectorIndex
from mad.models import (
    AutonomyLevel,
    GovernanceDecision,
    GovernanceVerdict,
    Plan,
    PlanStep,
    ReasonCode,
    ResultStatus,
    Stakes,
)
from mad.persistence import load_identity


def one_step(tool: str) -> Plan:
    return Plan(steps=[PlanStep(action="a", tool=tool)], required_tools=[tool])


class TestInputHandling:
    def test_full_bus_is_drained_and_input_processed(self):
        agent = Agent()
        while agent.inject_observation({"x": 1}):
            pass
        assert agent.process_input("hello there")["type"] == "success"
        assert agent.event_bus.pending_count == 0

    def test_backpressure_reported_when_bus_cannot_drain(self):
        agent = Agent()
        agent.event_bus.publish = lambda event, priority=0.5: False
        assert agent.process_input("hello there")["code"] == "BACKPRESSURE"

    @pytest.mark.parametrize("text", ["", "   ", "\x00", " \x00\n"])
    def test_blank_input_returns_error_without_ledger_write(self, text):
        agent = Agent()
        before = agent.ledger.length
        assert agent.process_input(text)["code"] == "EMPTY_INPUT"
        assert agent.ledger.length == before


class TestRedaction:
    def test_secrets_inside_lists_are_redacted(self):
        event = InputAdapter().observation(
            {"users": [{"name": "a", "password": "hunter2"}, [{"api_key": "k"}]]},
        )
        assert event.payload == {
            "users": [{"name": "a", "password": "[REDACTED]"}, [{"api_key": "[REDACTED]"}]],
        }

    def test_deep_nesting_is_cut_off_without_leaking(self):
        data: dict = {"password": "hunter2"}
        for i in range(5000):
            data = {"n": data} if i % 2 else {"n": [data]}
        payload = InputAdapter().observation(data).payload
        assert "hunter2" not in str(payload)
        assert "[TOO_DEEP]" in str(payload)


class TestExecutorFailures:
    @pytest.mark.parametrize("behaviour", ["assert", "wrong_type", "negative_cost"])
    def test_misbehaving_tool_still_produces_evidence(self, behaviour):
        def tool(params):
            if behaviour == "assert":
                raise AssertionError("bad")
            return "nope" if behaviour == "wrong_type" else ToolResult(cost=-1.0)

        executor = Executor(Stakes())
        executor.register_tool("bad", tool)
        result, bundles = executor.execute_plan(one_step("bad"))
        assert result.status == ResultStatus.ABORTED
        assert len(bundles) == 1
        assert bundles[0].errors
        assert "output" in bundles[0].hashes

    def test_evidence_log_is_bounded_for_aborted_plans(self):
        executor = Executor(Stakes(), max_evidence=5)
        for _ in range(20):
            executor.execute_plan(one_step("missing"))
        assert len(executor.evidence_log) == 5

    def test_empty_plan_is_rejected(self):
        with pytest.raises(ValueError, match="at least one step"):
            Executor(Stakes()).execute_plan(Plan())

    def test_approving_empty_plan_returns_error(self):
        agent = Agent()
        item = EscalationItem(plan=Plan(), decision=GovernanceDecision())
        agent.escalation_queue.enqueue(item)
        result = agent.resolve_escalation(item.item_id, approved=True)
        assert result["code"] == "ESCALATION_NO_PLAN"


class TestBudget:
    def test_aborted_plan_is_charged(self):
        stakes = Stakes(resource_budget=10.0)
        plan = Plan(steps=[PlanStep(tool="read_file", params={"path": "/no/such/file"})])
        result, _ = Executor(stakes).execute_plan(plan)
        assert result.status == ResultStatus.ABORTED
        assert stakes.resource_budget == pytest.approx(9.9)
        assert stakes.daily_tool_calls == 1

    def test_governance_denies_unaffordable_plan(self):
        agent = Agent(stakes=Stakes(resource_budget=0.05))
        decision = agent.governance.evaluate(one_step("list_dir"))
        assert decision.decision == GovernanceVerdict.DENY
        assert ReasonCode.BUDGET_EXCEEDED in decision.reason_codes

    def test_agent_never_overspends_and_falls_back_to_free_plan(self):
        agent = Agent(stakes=Stakes(resource_budget=0.25))
        for _ in range(6):
            assert agent.process_input("list the directory")["type"] == "success"
        assert 0 <= agent.stakes.resource_budget < 0.1

    def test_executor_stops_before_overspending(self, tmp_path):
        stakes = Stakes(resource_budget=0.7, autonomy_level=AutonomyLevel.CONTROLLED_WRITE)
        target = tmp_path / "second"
        plan = Plan(steps=[
            PlanStep(tool="write_file", params={"path": str(tmp_path / "first")}),
            PlanStep(tool="write_file", params={"path": str(target)}),
        ])
        result, bundles = Executor(stakes).execute_plan(plan)
        assert result.status == ResultStatus.ABORTED
        assert len(bundles) == 2
        assert not target.exists()
        assert stakes.resource_budget == pytest.approx(0.2)


class TestLimits:
    def test_reflection_runs_at_configured_interval(self):
        agent = Agent(config=AgentConfig(reflection_interval=10))
        for _ in range(20):
            agent.process_input("hello there")
        assert len(agent.ledger.entries_of_type("reflection_checkpoint")) == 2

    def test_run_forever_stops_at_max_ticks(self):
        agent = Agent(config=AgentConfig(tick_interval=0))
        agent.run_forever(max_ticks=3)
        assert agent.get_status()["tick_count"] == 3
        assert agent.get_status()["running"] is False

    def test_run_forever_async_stops_at_max_ticks(self):
        agent = Agent(config=AgentConfig(tick_interval=0))
        asyncio.run(agent.run_forever_async(max_ticks=3))
        assert agent.get_status()["tick_count"] == 3

    def test_vector_index_eviction_is_correct_after_clear(self):
        index = VectorIndex(max_documents=2)
        index.index("a", "x")
        index.index("b", "x")
        index.clear()
        for doc_id in ("b", "a", "c"):
            index.index(doc_id, "x")
        assert sorted(index.search("x")) == ["a", "c"]


def test_malformed_state_file_is_reported(tmp_path):
    (tmp_path / "identity.json").write_text("[]")
    with pytest.raises(ValueError, match=r"identity\.json"):
        load_identity(tmp_path, Agent().identity)
