"""CLI via typer's test runner, and the doctor checks."""

from __future__ import annotations

import json

import pytest
from typer.testing import CliRunner

from vidpipe import cli
from vidpipe.doctor import checks
from vidpipe.doctor.core import Status, run_checks

runner = CliRunner()


@pytest.mark.parametrize(
    ("have", "minimum", "ok"),
    [("592.00", "531.61", True), ("531.61", "531.61", True), ("531.60", "531.61", False),
     ("530.41.03", "530.41.03", True), ("530.41", "530.41.03", False), ("530.40.99", "530.41.03", False),
     ("600", "531.61", True)],
)  # fmt: skip
def test_version_comparison(have: str, minimum: str, ok: bool) -> None:
    assert checks.version_at_least(have, minimum) is ok


def test_parse_version_rejects_garbage() -> None:
    with pytest.raises(ValueError, match="invalid literal"):
        checks.parse_version("abc")


def test_unimplemented_checks_fail_honestly() -> None:
    rows = {r.name: r for r in run_checks(checks.default_checks())}
    for name in ("onnxruntime session + providers", "tensorrt engine build",
                 "nvdec decode one frame", "nvenc encode one frame"):  # fmt: skip
        assert rows[name].status is Status.FAIL and rows[name].required
        assert "not implemented yet" in rows[name].detail
    assert rows["platform"].status is Status.PASS
    assert rows["torch cuda"].status in (Status.PASS, Status.FAIL)


def test_check_gpu_and_driver_with_fake_smi(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(checks, "query_gpu", lambda: ("Fake", 4096, "400.00"))
    assert "Fake" in checks.check_gpu()
    with pytest.raises(RuntimeError, match="older than the minimum"):
        checks.check_driver()
    monkeypatch.setattr(checks, "query_gpu", lambda: ("unknown", 0, "unknown"))
    with pytest.raises(RuntimeError, match="nvidia-smi"):
        checks.check_gpu()
    monkeypatch.setattr(checks, "query_gpu", lambda: ("Tiny", 1024, "999.0"))
    with pytest.raises(RuntimeError, match="below the"):
        checks.check_vram_budget()


def test_power_check_warns_on_battery(monkeypatch: pytest.MonkeyPatch) -> None:
    from vidpipe.doctor.core import CheckWarning

    monkeypatch.setattr(checks, "on_mains_power", lambda: False)
    with pytest.raises(CheckWarning, match="battery"):
        checks.check_power()


def test_package_check(monkeypatch: pytest.MonkeyPatch) -> None:
    assert "torch" in checks.package_check("torch")()
    with pytest.raises(RuntimeError, match="not installed"):
        checks.package_check("no-such-package-xyz")()


def test_cli_help_and_doctor_json() -> None:
    res = runner.invoke(cli.app, ["--help"])
    assert res.exit_code == 0 and "doctor" in res.output and "bench" in res.output
    res = runner.invoke(cli.app, ["doctor", "--json"])
    rows = json.loads(res.output)
    assert any(r["name"] == "gpu" for r in rows)
    assert res.exit_code == 1  # honest: required checks are not implemented yet


def test_cli_errors_name_cause_and_exit_nonzero(tmp_path) -> None:  # type: ignore[no-untyped-def]
    res = runner.invoke(
        cli.app,
        [
            "run",
            "-p",
            "C",
            "-m",
            "identity",
            "-i",
            str(tmp_path / "x.mp4"),
            "-o",
            str(tmp_path / "o.mp4"),
        ],
    )
    assert res.exit_code == 1 and "not available" in res.output
    res = runner.invoke(cli.app, ["run", "-p", "Z", "-m", "identity", "-i", "a", "-o", "b"])
    assert res.exit_code == 1 and "Available ids" in res.output
