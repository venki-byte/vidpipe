"""Sequential executor: ordering, flush, error propagation, teardown, cancellation."""

from __future__ import annotations

import threading
from collections.abc import Iterable
from fractions import Fraction

import pytest

from vidpipe.pipeline.executor import Executor, PipelineError
from vidpipe.pipeline.stage import Item, Source, Stage, StageContext

TB = Fraction(1, 30)


class CountingSource(Source):
    name = "source"

    def __init__(self, n: int, log: list[str] | None = None) -> None:
        self.n = n
        self.log = log if log is not None else []

    def setup(self, ctx: StageContext) -> None:
        self.log.append("source.setup")

    def items(self) -> Iterable[Item]:
        for i in range(self.n):
            yield Item(i, i * 100, TB, i)

    def teardown(self) -> None:
        self.log.append("source.teardown")


class AddOne(Stage):
    group = "infer"

    def __init__(self, name: str, log: list[str] | None = None) -> None:
        self.name = name
        self.log = log if log is not None else []

    def setup(self, ctx: StageContext) -> None:
        self.log.append(f"{self.name}.setup")

    def process(self, item: Item) -> Iterable[Item]:
        return [item.derive(item.data + 1)]

    def teardown(self) -> None:
        self.log.append(f"{self.name}.teardown")


class Delay(Stage):
    """Holds back ``depth`` items, like a decoder reordering frames."""

    name = "delay"
    group = "decode"

    def __init__(self, depth: int) -> None:
        self.depth = depth
        self.held: list[Item] = []

    def process(self, item: Item) -> Iterable[Item]:
        self.held.append(item)
        if len(self.held) > self.depth:
            return [self.held.pop(0)]
        return []

    def flush(self) -> Iterable[Item]:
        out, self.held = self.held, []
        return out


class Collect(Stage):
    name = "sink"
    group = "encode"

    def __init__(self) -> None:
        self.seen: list[tuple[int, int, object]] = []

    def process(self, item: Item) -> Iterable[Item]:
        self.seen.append((item.index, item.pts, item.data))
        return [item]


class FailOn(Stage):
    name = "fail"

    def __init__(self, index: int, phase: str = "process") -> None:
        self.index = index
        self.phase = phase

    def setup(self, ctx: StageContext) -> None:
        if self.phase == "setup":
            raise OSError("cannot open device")

    def process(self, item: Item) -> Iterable[Item]:
        if self.phase == "process" and item.index == self.index:
            raise ValueError(f"bad frame {item.index}")
        return [item]

    def flush(self) -> Iterable[Item]:
        if self.phase == "flush":
            raise ValueError("flush exploded")
        return ()

    def teardown(self) -> None:
        if self.phase == "teardown":
            raise OSError("close failed")


class FakeLease:
    def __init__(self) -> None:
        self.released = 0

    def release(self) -> None:
        self.released += 1


def test_items_flow_in_order_with_timestamps() -> None:
    sink = Collect()
    stats = Executor(CountingSource(5), [AddOne("a"), AddOne("b"), sink]).run_sequential()
    assert sink.seen == [(i, i * 100, i + 2) for i in range(5)]
    assert stats.frames_out == 5
    assert [i for i, _ in stats.completions] == list(range(5))
    assert stats.stage_calls["a"] == 5 + 1  # five process calls and one flush
    assert set(stats.group_s) == {"decode", "infer", "encode"}
    assert stats.wall_s >= sum(stats.stage_s.values()) * 0.5
    assert not stats.cancelled


def test_flush_recovers_held_items() -> None:
    sink = Collect()
    stats = Executor(CountingSource(10), [Delay(3), AddOne("a"), sink]).run_sequential()
    assert [s[0] for s in sink.seen] == list(range(10))
    assert stats.frames_out == 10


def test_flush_cascades_through_two_holding_stages() -> None:
    first, second = Delay(2), Delay(4)
    second.name = "delay2"
    sink = Collect()
    Executor(CountingSource(9), [first, second, sink]).run_sequential()
    assert [s[0] for s in sink.seen] == list(range(9))


def test_setup_and_teardown_order() -> None:
    log: list[str] = []
    Executor(CountingSource(1, log), [AddOne("a", log), AddOne("b", log)]).run_sequential()
    assert log == [
        "source.setup",
        "a.setup",
        "b.setup",
        "b.teardown",
        "a.teardown",
        "source.teardown",
    ]


def test_process_error_names_stage_and_item_and_keeps_cause() -> None:
    log: list[str] = []
    ex = Executor(CountingSource(10, log), [AddOne("a", log), FailOn(3), Collect()])
    with pytest.raises(PipelineError, match=r"stage 'fail' failed during process on item 3") as e:
        ex.run_sequential()
    assert isinstance(e.value.__cause__, ValueError)
    assert "bad frame 3" in str(e.value.__cause__)
    assert log[-2:] == ["a.teardown", "source.teardown"]  # torn down despite the error


def test_setup_error_tears_down_only_what_was_set_up() -> None:
    log: list[str] = []
    ex = Executor(CountingSource(3, log), [AddOne("a", log), FailOn(0, "setup"), AddOne("z", log)])
    with pytest.raises(PipelineError, match="during setup"):
        ex.run_sequential()
    assert log == ["source.setup", "a.setup", "a.teardown", "source.teardown"]


def test_flush_error_is_reported() -> None:
    with pytest.raises(PipelineError, match="'fail' failed during flush"):
        Executor(CountingSource(2), [FailOn(0, "flush"), Collect()]).run_sequential()


def test_teardown_error_surfaces_when_run_succeeded() -> None:
    with pytest.raises(PipelineError, match="during teardown") as e:
        Executor(CountingSource(2), [FailOn(0, "teardown"), Collect()]).run_sequential()
    assert isinstance(e.value.__cause__, OSError)


def test_teardown_error_does_not_hide_original_error() -> None:
    class Both(FailOn):
        def teardown(self) -> None:
            raise OSError("close failed")

    with pytest.raises(PipelineError, match="during process on item 1"):
        Executor(CountingSource(3), [Both(1), Collect()]).run_sequential()


def test_source_error_is_wrapped() -> None:
    class BadSource(Source):
        def items(self) -> Iterable[Item]:
            yield Item(0, 0, TB, 0)
            raise OSError("truncated file")

    with pytest.raises(PipelineError, match="'source' failed during items") as e:
        Executor(BadSource(), [Collect()]).run_sequential()
    assert isinstance(e.value.__cause__, OSError)


def test_cancel_stops_reading_but_still_flushes() -> None:
    cancel = threading.Event()

    class CancelAt(Stage):
        name = "cancel_at"

        def process(self, item: Item) -> Iterable[Item]:
            if item.index == 4:
                cancel.set()
            return [item]

    sink = Collect()
    stats = Executor(
        CountingSource(100), [CancelAt(), Delay(2), sink], cancel=cancel
    ).run_sequential()
    assert stats.cancelled
    # Items 0..4 were read; the two held back by Delay must still arrive through flush.
    assert [s[0] for s in sink.seen] == [0, 1, 2, 3, 4]


def test_final_items_are_released_and_reported() -> None:
    leases = [FakeLease() for _ in range(3)]

    class LeasedSource(Source):
        def items(self) -> Iterable[Item]:
            for i, lease in enumerate(leases):
                yield Item(i, i, TB, None, lease)

    outputs: list[int] = []
    Executor(
        LeasedSource(), [Collect()], on_output=lambda it: outputs.append(it.index)
    ).run_sequential()
    assert outputs == [0, 1, 2]
    assert [lease.released for lease in leases] == [1, 1, 1]


def test_item_release_is_idempotent_and_derive_copies_meta() -> None:
    lease = FakeLease()
    item = Item(0, 0, TB, "x", lease, {"k": 1})
    child = item.derive("y")
    child.meta["k"] = 2
    assert item.meta == {"k": 1} and child.lease is None
    item.release()
    item.release()
    assert lease.released == 1


def test_constructor_validation() -> None:
    with pytest.raises(ValueError, match="at least one stage"):
        Executor(CountingSource(1), [])
    with pytest.raises(ValueError, match="unique"):
        Executor(CountingSource(1), [AddOne("a"), AddOne("a")])
