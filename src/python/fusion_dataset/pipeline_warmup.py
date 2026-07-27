"""Dependency-free orchestration for receiver pipeline warmup."""

from __future__ import annotations

from collections.abc import Callable


def run_pipeline_warmup(
    *,
    iterations: int,
    capture: Callable[[], object],
    analyze: Callable[[object], object],
    emit: Callable[..., None] = print,
) -> None:
    """Exercise capture and complete DSP before a receiver declares readiness."""
    if iterations == 0:
        return

    emit("\n=== Parallel pipeline warmup ===", flush=True)
    valid = 0
    for iteration in range(iterations):
        captured_block = capture()
        try:
            analyze(captured_block)
            valid += 1
            outcome = "valid"
        except ValueError as error:
            outcome = f"invalid: {error}"
        emit(
            f"PIPELINE_WARMUP | iteration={iteration + 1}/{iterations} "
            f"| {outcome}",
            flush=True,
        )

    if valid == 0:
        raise RuntimeError("No valid complete-pipeline warmup blocks")
    emit(
        f"PIPELINE_WARMUP_COMPLETE | valid={valid}/{iterations}",
        flush=True,
    )
