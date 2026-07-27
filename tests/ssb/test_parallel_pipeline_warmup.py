from __future__ import annotations

import pytest

from src.python.fusion_dataset.pipeline_warmup import run_pipeline_warmup


def test_pipeline_warmup_exercises_complete_path_before_ready(
    monkeypatch,
    capsys,
) -> None:
    captures = []
    analyses = []

    def capture():
        block = object()
        captures.append(block)
        return block

    def analyze(block):
        analyses.append(block)
        if len(analyses) == 2:
            raise ValueError("synthetic invalid grid")
        return {}

    run_pipeline_warmup(
        iterations=3,
        capture=capture,
        analyze=analyze,
    )

    assert len(captures) == 3
    assert len(analyses) == 3
    output = capsys.readouterr().out
    assert "PIPELINE_WARMUP_COMPLETE | valid=2/3" in output


def test_pipeline_warmup_rejects_capture_error() -> None:
    def capture():
        raise RuntimeError("UHD RX error: Overflow")

    with pytest.raises(RuntimeError, match="UHD RX error"):
        run_pipeline_warmup(
            iterations=3,
            capture=capture,
            analyze=lambda _block: None,
        )


def test_pipeline_warmup_requires_one_valid_grid() -> None:
    with pytest.raises(RuntimeError, match="No valid complete-pipeline"):
        run_pipeline_warmup(
            iterations=2,
            capture=object,
            analyze=lambda _block: (_ for _ in ()).throw(
                ValueError("invalid")
            ),
        )
