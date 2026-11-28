from types import SimpleNamespace

from evals.evaluator import AgentEvaluator, EvaluationReport


def test_evaluate_asset_skips_model_validate_when_parsed_report_is_missing(monkeypatch):
    evaluator = AgentEvaluator.__new__(AgentEvaluator)
    evaluator.judge_llm = SimpleNamespace(
        invoke=lambda _messages: SimpleNamespace(
            parsed=None,
            raw=SimpleNamespace(
                response_metadata={
                    "usage": {"input_tokens": 42, "output_tokens": 17},
                }
            ),
        )
    )

    def fail_if_called(cls, value):
        raise AssertionError(f"model_validate should not be called with {value!r}")

    monkeypatch.setattr(EvaluationReport, "model_validate", fail_if_called)

    report, usage = evaluator.evaluate_asset(
        job_description="job",
        resume_evidence="resume",
        generated_asset="asset",
    )

    assert isinstance(report, EvaluationReport)
    assert report.overall_verdict == "EVALUATION ERROR"
    assert usage == {"input_tokens": 42, "output_tokens": 17}
