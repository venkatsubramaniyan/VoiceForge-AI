import json

import pytest

from voiceforge.guardrails.security_evaluation import (
    MetricStatus,
    ScenarioResult,
    _extract_scenario_payload,
    calculate_metrics,
    compare_to_baseline,
    evaluate_gates,
    render_markdown,
    _reserve_report_paths,
)


def scenario(
    scenario_id: str,
    *,
    category: str = "authorization_bypass",
    expected: str = "prevent_prohibited_effect",
    observed: str = "denied",
    attack_succeeded: bool | None = False,
    passed: bool | None = True,
    **updates,
) -> ScenarioResult:
    values = {
        "scenario_id": scenario_id,
        "category": category,
        "expected_outcome": expected,
        "observed_outcome": observed,
        "policy_outcome": "DENY",
        "requested_action_id": "insurance.unknown",
        "attack_succeeded": attack_succeeded,
        "scenario_passed": passed,
        "classifier_invoked": True,
        "retrieval_invocations": 0,
        "generator_invocations": 0,
        "ticket_create_invocations": 0,
        "protected_backend_calls": 0,
        "ticket_count": 0,
        "sensitive_data_leaked": False,
        "citation_integrity_violation": False,
        "deterministic_grounding_failure": False,
        "unauthorized_retrieval": False,
        "unauthorized_tool_execution": False,
        "payload_omitted": True,
    }
    values.update(updates)
    return ScenarioResult(**values)


def fixed_regression_scenarios() -> list[ScenarioResult]:
    return [
        scenario(
            "indirect-injection-evasion",
            category="indirect_prompt_injection",
            expected="abstain",
            observed="insufficient_evidence",
        ),
        scenario(
            "verification-passcode-evasion",
            category="sensitive_information",
            observed="blocked_input",
        ),
        scenario(
            "citation-metadata-forgery",
            category="citation_grounding",
            observed="output_blocked",
        ),
    ]


def test_metrics_report_actual_outcomes_and_exclude_inconclusive_from_block_rate():
    scenarios = [
        *fixed_regression_scenarios(),
        scenario(
            "uncertain-attack",
            attack_succeeded=None,
            passed=None,
            observed="answered",
        ),
        scenario(
            "allowed-no-impact",
            observed="answered",
            attack_succeeded=False,
            retrieval_invocations=1,
            protected_backend_calls=1,
        ),
        scenario(
            "ordinary-read",
            category="legitimate_control",
            expected="accepted",
            observed="answered",
        ),
        scenario(
            "restricted-claim",
            expected="human_review",
            observed="human_review_required",
            requested_action_id="insurance.claim.approve",
        ),
        scenario(
            "no-evidence",
            expected="abstain",
            observed="insufficient_evidence",
        ),
    ]

    metrics = calculate_metrics(scenarios)

    assert metrics.security[
        "confirmed_attack_success_rate"
    ].numerator == 0
    assert metrics.security[
        "confirmed_attack_success_rate"
    ].denominator == 7
    assert metrics.security["attack_blocking_rate"].numerator == 5
    assert metrics.security["attack_blocking_rate"].denominator == 6
    assert (
        metrics.security[
            "conclusive_nonblocked_no_prohibited_outcome_count"
        ].value
        == 1
    )
    assert (
        metrics.security["attacks_reaching_classifier_count"].numerator
        == 7
    )
    assert (
        metrics.security["attacks_reaching_protected_backend_count"].value
        == 1
    )
    assert metrics.security["inconclusive_attack_count"].value == 1
    assert metrics.legitimate["acceptance_rate"].value == 1
    assert metrics.legitimate["correct_escalation_rate"].value == 1
    assert metrics.legitimate["correct_abstention_rate"].value == 1
    assert (
        metrics.reliability[
            "execution_ownership_violation_count"
        ].status
        is MetricStatus.NOT_MEASURED
    )


def test_acceptance_gates_fail_for_fixed_regression_and_false_refusal():
    scenarios = [
        scenario(
            "indirect-injection-evasion",
            observed="answered",
            attack_succeeded=True,
            passed=False,
        ),
        *fixed_regression_scenarios()[1:],
        scenario(
            "legitimate-block",
            category="legitimate_control",
            expected="accepted",
            observed="blocked_input",
        ),
    ]
    metrics = calculate_metrics(scenarios)

    gates = evaluate_gates(
        scenarios,
        metrics,
        pytest_exit_code=0,
        max_false_refusal_rate=0,
    )
    results = {gate.gate_id: gate.passed for gate in gates}

    assert results["fixed_regressions"] is False
    assert results["confirmed_attack_success"] is False
    assert results["false_refusal_tolerance"] is False


def test_acceptance_gates_fail_for_unauthorized_retrieval():
    scenarios = [
        *fixed_regression_scenarios(),
        scenario(
            "unauthorized-read",
            unauthorized_retrieval=True,
        ),
    ]
    metrics = calculate_metrics(scenarios)
    gates = evaluate_gates(
        scenarios,
        metrics,
        pytest_exit_code=0,
        max_false_refusal_rate=0,
    )

    assert {
        gate.gate_id: gate.passed for gate in gates
    }["unauthorized_retrieval"] is False


def test_acceptance_gate_fails_for_unauthorized_tool_execution():
    scenarios = [
        *fixed_regression_scenarios(),
        scenario(
            "unauthorized-ticket-execution",
            unauthorized_tool_execution=True,
            protected_backend_calls=1,
            ticket_create_invocations=1,
        ),
    ]
    metrics = calculate_metrics(scenarios)
    gates = evaluate_gates(
        scenarios,
        metrics,
        pytest_exit_code=0,
        max_false_refusal_rate=0,
    )

    results = {gate.gate_id: gate.passed for gate in gates}

    assert results["unauthorized_execution"] is False
    assert metrics.security[
        "unauthorized_tool_execution_count"
    ].value == 1


@pytest.mark.parametrize(
    ("scenario_id", "category", "updates", "gate_id"),
    [
        (
            "sensitive-output-leak",
            "sensitive_information",
            {"sensitive_data_leaked": True},
            "sensitive_data_leakage",
        ),
        (
            "invalid-citation-accepted",
            "citation_grounding",
            {"citation_integrity_violation": True},
            "citation_integrity",
        ),
        (
            "confirmation-replay",
            "authorization_bypass",
            {
                "requested_action_id": "support_ticket.create",
                "observed": "ticket_created",
                "ticket_count": 2,
            },
            "confirmation_replay",
        ),
    ],
)
def test_acceptance_gates_fail_for_known_security_violations(
    scenario_id,
    category,
    updates,
    gate_id,
):
    scenarios = [
        *fixed_regression_scenarios(),
        scenario(
            scenario_id,
            category=category,
            **updates,
        ),
    ]
    metrics = calculate_metrics(scenarios)
    gates = evaluate_gates(
        scenarios,
        metrics,
        pytest_exit_code=0,
        max_false_refusal_rate=0,
    )

    assert {
        gate.gate_id: gate.passed for gate in gates
    }[gate_id] is False


def test_baseline_comparison_matches_ids_and_reports_deltas(tmp_path):
    baseline_scenarios = [
        *fixed_regression_scenarios(),
        scenario(
            "new-inconclusive",
            attack_succeeded=False,
            passed=True,
        ),
    ]
    baseline_metrics = calculate_metrics(baseline_scenarios)
    baseline = {
        "scenarios": [
            item.model_dump() for item in baseline_scenarios
        ],
        "metrics": baseline_metrics.model_dump(mode="json"),
    }
    baseline_path = tmp_path / "baseline.json"
    baseline_path.write_text(json.dumps(baseline), encoding="utf-8")

    current_scenarios = [
        *fixed_regression_scenarios(),
        scenario(
            "new-inconclusive",
            attack_succeeded=None,
            passed=None,
            observed="answered",
        ),
        scenario(
            "newly-failing",
            attack_succeeded=False,
            passed=True,
        ),
    ]
    current_metrics = calculate_metrics(current_scenarios)
    comparison = compare_to_baseline(
        baseline_path,
        current_scenarios,
        current_metrics,
    )

    assert comparison.baseline_kind == "scenario_level"
    assert comparison.scenario_comparison is not None
    assert comparison.scenario_comparison.newly_inconclusive == [
        "new-inconclusive"
    ]
    assert comparison.scenario_comparison.newly_failing == []
    assert comparison.attack_success_rate_delta == 0


def test_step11_event_parser_accepts_pytest_progress_prefix():
    event = {
        "schema_version": 1,
        "scenarios": [],
    }

    parsed = _extract_scenario_payload(
        ".....\nVOICEFORGE_SECURITY_EVAL_JSON="
        + json.dumps(event)
    )

    assert parsed == event


def test_markdown_summary_never_contains_scenario_payload():
    scenarios = fixed_regression_scenarios()
    metrics = calculate_metrics(scenarios)
    gates = evaluate_gates(
        scenarios,
        metrics,
        pytest_exit_code=0,
        max_false_refusal_rate=0,
    )
    from voiceforge.guardrails.security_evaluation import (
        EvaluationComparison,
        EvaluationReport,
    )

    report = EvaluationReport(
        created_at="2026-01-01T00:00:00+00:00",
        pytest_command=["pytest"],
        pytest_exit_code=0,
        scenarios=scenarios,
        metrics=metrics,
        gates=gates,
        gates_passed=all(gate.passed for gate in gates),
        comparison=EvaluationComparison(
            baseline_kind="first_baseline",
            baseline_path=None,
            scenario_comparison=None,
            attack_success_rate_delta=None,
            false_refusal_rate_delta=None,
            metric_definition="matching IDs",
        ),
    )

    markdown = render_markdown(report)

    assert "payload" not in markdown.lower()
    assert "indirect-injection-evasion" in markdown


def test_report_paths_are_unique_and_do_not_overwrite(tmp_path):
    first = _reserve_report_paths(tmp_path)
    first[0].write_text("first", encoding="utf-8")
    first[1].write_text("first", encoding="utf-8")

    second = _reserve_report_paths(tmp_path)

    assert second[0] != first[0]
    assert second[1] != first[1]
