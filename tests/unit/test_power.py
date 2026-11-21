"""Mains-power detection on a synthetic Linux sysfs tree, and on the real host."""

from __future__ import annotations

from pathlib import Path

from vidpipe.obs.power import _linux_on_mains, on_mains_power


def _supply(root: Path, name: str, kind: str, online: str | None = None) -> None:
    d = root / name
    d.mkdir(parents=True)
    (d / "type").write_text(kind + "\n", encoding="ascii")
    if online is not None:
        (d / "online").write_text(online + "\n", encoding="ascii")


def test_linux_mains_online(tmp_path: Path) -> None:
    _supply(tmp_path, "BAT0", "Battery")
    _supply(tmp_path, "AC", "Mains", "1")
    assert _linux_on_mains(tmp_path) is True


def test_linux_on_battery(tmp_path: Path) -> None:
    _supply(tmp_path, "AC", "Mains", "0")
    _supply(tmp_path, "BAT0", "Battery")
    assert _linux_on_mains(tmp_path) is False


def test_linux_no_battery_means_mains(tmp_path: Path) -> None:
    assert _linux_on_mains(tmp_path) is True


def test_linux_battery_without_mains_entry_is_unknown(tmp_path: Path) -> None:
    _supply(tmp_path, "BAT0", "Battery")
    assert _linux_on_mains(tmp_path) is None


def test_linux_missing_sysfs_is_unknown(tmp_path: Path) -> None:
    assert _linux_on_mains(tmp_path / "absent") is None


def test_host_answer_is_tristate() -> None:
    assert on_mains_power() in (True, False, None)


def test_keep_awake_is_a_safe_context_manager() -> None:
    from vidpipe.obs.power import keep_awake

    with keep_awake() as applied:
        assert applied in (True, False)
    with keep_awake():  # re-entrant use after release must also work
        pass
