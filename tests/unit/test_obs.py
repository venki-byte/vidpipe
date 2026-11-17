"""Tracer, timers, NVML sampler and env capture (no GPU needed)."""

from __future__ import annotations

import json
import threading
import time
from pathlib import Path

import pytest

from vidpipe.obs import env as env_mod
from vidpipe.obs.nvml import (
    SMI_FIELDS,
    NvmlSampler,
    parse_smi_line,
    summarize_series,
)
from vidpipe.obs.timers import SyncClock
from vidpipe.obs.tracer import Tracer


def test_tracer_json_structure(tmp_path: Path) -> None:
    t = Tracer()
    now = time.perf_counter()
    t.complete("process", "infer", now, 0.002, "infer", {"index": 3})
    t.complete("process", "decode", now, 0.001, "decode")
    t.counter("queue", now, {"depth": 2.0})
    with t.span("block", "misc", "decode", k=1):
        pass
    data = json.loads(t.save(tmp_path / "t.json").read_text(encoding="utf-8"))
    ev = data["traceEvents"]
    names = {e["args"]["name"]: e["tid"] for e in ev if e["ph"] == "M"}
    assert set(names) == {"infer", "decode"} and names["infer"] != names["decode"]
    x = next(e for e in ev if e["ph"] == "X")
    assert x["dur"] == pytest.approx(2000.0) and x["args"] == {"index": 3}
    assert any(e["ph"] == "C" and e["args"] == {"depth": 2.0} for e in ev)
    assert data["metadata"]["dropped_events"] == 0


def test_tracer_cap_and_threads() -> None:
    t = Tracer(max_events=10)

    def work() -> None:
        for _ in range(50):
            t.complete("e", "c", time.perf_counter(), 0.0, threading.current_thread().name)

    threads = [threading.Thread(target=work, name=f"t{i}") for i in range(4)]
    for th in threads:
        th.start()
    for th in threads:
        th.join()
    assert len(t.events) == 10 and t.dropped == 190


def test_sync_clock_times_cpu_stage() -> None:
    c = SyncClock()
    c.start("s", False)
    time.sleep(0.02)
    assert c.stop("s", False) >= 0.019


def test_parse_smi_line() -> None:
    line = "5, 1200, 33.5, 70, 12, 8, 0x0000000000000004"
    s = parse_smi_line(line)
    assert s["gpu_util"] == 5 and s["power_w"] == 33.5 and s["throttle_mask"] == 4
    assert len(SMI_FIELDS) == 7
    with pytest.raises(ValueError, match="expected 7"):
        parse_smi_line("1, 2")


class FakeBackend:
    def __init__(self, mask: int = 0, fail: bool = False) -> None:
        self.n = 0
        self.mask, self.fail, self.closed = mask, fail, False

    def sample(self) -> dict[str, float]:
        if self.fail:
            raise RuntimeError("driver gone")
        self.n += 1
        return {
            "gpu_util": 50.0,
            "mem_used_mb": 1000.0 + self.n,
            "power_w": 30.0,
            "temp_c": 60.0 + self.n,
            "enc_util": 10.0,
            "dec_util": 20.0,
            "throttle_mask": float(self.mask),
        }

    def close(self) -> None:
        self.closed = True


def test_sampler_summary_and_join() -> None:
    be = FakeBackend()
    s = NvmlSampler(interval_s=0.01, backend=be)
    s.start()
    time.sleep(0.1)
    tel = s.stop()
    assert tel.samples >= 3 and be.closed
    assert tel.power_w_mean == 30.0 and tel.enc_util_mean == 10.0 and tel.dec_util_mean == 20.0
    assert tel.temp_c_max == 60 + be.n and tel.throttled is False


def test_sampler_flags_throttle_and_reports_errors() -> None:
    s = NvmlSampler(interval_s=0.01, backend=FakeBackend(mask=0x20))
    s.start()
    time.sleep(0.03)
    assert s.stop().throttled is True
    bad = NvmlSampler(interval_s=0.01, backend=FakeBackend(fail=True))
    bad.start()
    time.sleep(0.03)
    tel = bad.stop()
    assert tel.samples == 0 and tel.throttled is None and "driver gone" in tel.errors[0]


def test_idle_bits_are_not_throttling() -> None:
    series = {
        k: [1.0] for k in ("gpu_util", "mem_used_mb", "power_w", "temp_c", "enc_util", "dec_util")
    }
    assert summarize_series(series, [0x1 | 0x2]).throttled is False
    assert summarize_series(series, [0x40]).throttled is True


def test_env_capture(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(env_mod, "query_gpu", lambda: ("TestGPU", 4096, "1.0"))
    e = env_mod.capture_environment()
    assert (e.gpu, e.vram_mb, e.driver) == ("TestGPU", 4096, "1.0")
    assert e.torch is not None and e.python
    assert env_mod.package_version("definitely-not-a-package") is None
