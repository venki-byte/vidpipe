"""Check framework behind ``vidpipe doctor``.

A check is a named callable that *tests* one capability of this machine and
returns a human-readable detail string on success. Any exception it raises is
a failure. Each check carries the fix to print when it fails, so a failing row
always tells the user what to do next (CLAUDE.md: "every exception a user can
trigger names the cause and the fix").

Ownership: the framework owns nothing. A check that allocates GPU memory must
release it before returning.
"""

from __future__ import annotations

import logging
import time
import traceback
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from enum import StrEnum

log = logging.getLogger(__name__)


class Status(StrEnum):
    """Outcome of one check."""

    PASS = "PASS"
    WARN = "WARN"
    FAIL = "FAIL"


class CheckWarning(Exception):
    """Raise inside a check to report a non-fatal problem (a WARN row)."""


@dataclass(frozen=True)
class Check:
    """One doctor check.

    ``run`` returns the detail string for a passing row. ``fix`` is shown when
    the check fails or warns. ``required`` marks checks whose failure makes
    ``vidpipe doctor`` exit non-zero; optional checks have a documented
    fallback named in ``fix``.
    """

    name: str
    run: Callable[[], str]
    fix: str
    required: bool = True


@dataclass(frozen=True)
class CheckResult:
    """Result row of one check."""

    name: str
    status: Status
    detail: str
    fix: str
    required: bool
    seconds: float

    def to_dict(self) -> dict[str, object]:
        """Return a JSON-serialisable mapping of this row."""
        return {
            "name": self.name,
            "status": self.status.value,
            "detail": self.detail,
            "fix": self.fix if self.status is not Status.PASS else "",
            "required": self.required,
            "seconds": round(self.seconds, 3),
        }


def _one_line(text: str, limit: int = 300) -> str:
    flat = " ".join(text.split())
    return flat if len(flat) <= limit else flat[: limit - 3] + "..."


def run_check(check: Check) -> CheckResult:
    """Run one check, converting any exception into a FAIL or WARN row."""
    start = time.perf_counter()
    try:
        detail = check.run()
        status = Status.PASS
    except CheckWarning as exc:
        detail, status = str(exc), Status.WARN
    except Exception as exc:  # a doctor check must never crash the doctor
        log.debug("check %r failed:\n%s", check.name, traceback.format_exc())
        detail, status = f"{type(exc).__name__}: {exc}", Status.FAIL
    return CheckResult(
        name=check.name,
        status=status,
        detail=_one_line(detail),
        fix=check.fix,
        required=check.required,
        seconds=time.perf_counter() - start,
    )


def run_checks(checks: Sequence[Check]) -> list[CheckResult]:
    """Run every check in order and return one result row per check."""
    return [run_check(check) for check in checks]


def overall_ok(results: Sequence[CheckResult]) -> bool:
    """Return True when no *required* check failed."""
    return not any(r.status is Status.FAIL and r.required for r in results)


def format_table(results: Sequence[CheckResult], width: int = 100) -> str:
    """Render results as a plain-text table with a fix line under each bad row."""
    name_w = max((len(r.name) for r in results), default=4)
    detail_w = max(20, width - name_w - 10)
    lines = [f"{'check'.ljust(name_w)}  {'status':6}  detail", "-" * width]
    for r in results:
        detail = r.detail if len(r.detail) <= detail_w else r.detail[: detail_w - 3] + "..."
        lines.append(f"{r.name.ljust(name_w)}  {r.status.value:6}  {detail}")
        if r.status is not Status.PASS:
            kind = "fix" if r.required else "fallback"
            lines.append(f"{' ' * name_w}  {'':6}  -> {kind}: {r.fix}")
    lines.append("-" * width)
    failed = sum(r.status is Status.FAIL for r in results)
    warned = sum(r.status is Status.WARN for r in results)
    verdict = "OK" if overall_ok(results) else "NOT OK"
    lines.append(
        f"{verdict}: {len(results) - failed - warned} passed, {warned} warned, {failed} failed"
    )
    return "\n".join(lines)
