"""Chunked resume with a fake chunk runner: kill mid-run, restart, only the rest is redone."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import pytest

from vidpipe.pipeline.chunked import run_chunked
from vidpipe.pipeline.chunking import Chunk

KEYS = list(range(0, 100, 10))


class Env:
    def __init__(self, tmp: Path) -> None:
        self.inp = tmp / "in.mp4"
        self.inp.write_bytes(b"input")
        self.out = tmp / "out.mp4"
        self.work = tmp / "work"
        self.ran: list[int] = []
        self.fail_at: int | None = None
        self.concatenated: list[Path] = []

    def run_chunk(self, chunk: Chunk, out: Path) -> None:
        if chunk.index == self.fail_at:
            out.write_bytes(b"half-written")  # a partial file must never be trusted
            raise RuntimeError("killed")
        out.write_bytes(f"chunk{chunk.index}".encode())
        self.ran.append(chunk.index)

    def concat(self, paths: Sequence[Path], out: Path) -> None:
        self.concatenated = list(paths)
        out.write_bytes(b"".join(p.read_bytes() for p in paths))

    def go(self, params: dict[str, object] | None = None) -> list[Chunk]:
        return run_chunked(
            self.inp, self.out, self.work, 20, KEYS, 100, self.run_chunk, self.concat, params
        )


def test_full_run_concatenates_in_order(tmp_path: Path) -> None:
    env = Env(tmp_path)
    env.go()
    assert env.ran == [0, 1, 2, 3, 4]
    assert env.out.read_bytes() == b"".join(f"chunk{i}".encode() for i in range(5))


def test_kill_mid_run_then_resume_redoes_only_the_remainder(tmp_path: Path) -> None:
    env = Env(tmp_path)
    env.fail_at = 2
    with pytest.raises(RuntimeError, match="killed"):
        env.go()
    assert env.ran == [0, 1] and not env.out.exists()
    env.fail_at, env.ran = None, []
    redone = env.go()
    assert [c.index for c in redone] == [2, 3, 4] and env.ran == [2, 3, 4]
    assert env.out.read_bytes() == b"".join(f"chunk{i}".encode() for i in range(5))


def test_corrupted_finished_chunk_is_redone(tmp_path: Path) -> None:
    env = Env(tmp_path)
    env.go()
    (env.work / "chunk_00001.mp4").write_bytes(b"corrupt")
    env.ran = []
    assert [c.index for c in env.go()] == [1]


def test_checkpoint_of_other_job_is_refused(tmp_path: Path) -> None:
    env = Env(tmp_path)
    env.go({"model": "identity"})
    with pytest.raises(ValueError, match="different job"):
        env.go({"model": "srvgg_x4"})
