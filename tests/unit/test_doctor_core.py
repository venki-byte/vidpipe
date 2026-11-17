"""The doctor framework: failures become rows, never crashes."""

from __future__ import annotations

from vidpipe.doctor.core import (
    Check,
    CheckWarning,
    Status,
    format_table,
    overall_ok,
    run_check,
    run_checks,
)


def _boom() -> str:
    raise RuntimeError("no such\n  device")


def _warn() -> str:
    raise CheckWarning("on battery")


def test_passing_check_reports_detail() -> None:
    result = run_check(Check("ok", lambda: "all good", fix="n/a"))
    assert result.status is Status.PASS
    assert result.detail == "all good"
    assert result.to_dict()["fix"] == ""


def test_exception_becomes_fail_row_with_fix() -> None:
    result = run_check(Check("gpu", _boom, fix="install the driver"))
    assert result.status is Status.FAIL
    assert result.detail == "RuntimeError: no such device"  # whitespace collapsed
    assert result.to_dict()["fix"] == "install the driver"


def test_warning_is_not_a_failure() -> None:
    results = run_checks([Check("power", _warn, fix="plug in")])
    assert results[0].status is Status.WARN
    assert overall_ok(results)


def test_optional_failure_does_not_fail_overall() -> None:
    results = run_checks(
        [
            Check("ok", lambda: "fine", fix=""),
            Check("ffmpeg", _boom, fix="use PyAV", required=False),
        ]
    )
    assert overall_ok(results)
    table = format_table(results)
    assert "-> fallback: use PyAV" in table
    assert table.splitlines()[-1].startswith("OK: 1 passed, 0 warned, 1 failed")


def test_required_failure_fails_overall() -> None:
    results = run_checks([Check("gpu", _boom, fix="install the driver")])
    assert not overall_ok(results)
    table = format_table(results)
    assert "-> fix: install the driver" in table
    assert table.splitlines()[-1].startswith("NOT OK")


def test_long_detail_is_truncated_in_table() -> None:
    results = run_checks([Check("x", lambda: "y" * 500, fix="")])
    assert len(results[0].detail) == 300
    assert all(len(line) <= 100 for line in format_table(results, width=100).splitlines())
