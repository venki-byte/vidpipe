"""Charts: stacked per-stage time and FPS with confidence intervals.

UNTESTED UNTIL matplotlib IS INSTALLED. matplotlib is imported lazily with the
non-interactive Agg backend, so importing this module needs nothing.
"""

from __future__ import annotations

from pathlib import Path

from vidpipe.report.tables import STAGES, ConfigSummary


def _labels(summaries: list[ConfigSummary]) -> list[str]:
    return [f"{s.key[0]}\n{s.key[1]} {s.key[2]}\n{s.key[3]}/{s.key[4]}" for s in summaries]


def stacked_stage_chart(summaries: list[ConfigSummary], path: Path) -> Path:
    """Stacked bars of median ms per frame per stage, one bar per configuration."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(max(6, 1.2 * len(summaries)), 5))
    bottom = [0.0] * len(summaries)
    for stage in STAGES:
        vals = [s.stage_ms[stage] for s in summaries]
        ax.bar(range(len(summaries)), vals, bottom=bottom, label=stage)
        bottom = [b + v for b, v in zip(bottom, vals, strict=True)]
    ax.set_xticks(range(len(summaries)), _labels(summaries), fontsize=7)
    ax.set_ylabel("ms per frame (median across runs)")
    ax.legend()
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def fps_chart(summaries: list[ConfigSummary], path: Path) -> Path:
    """Median FPS per configuration with bootstrap 95% CI error bars."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    med = [s.fps.median for s in summaries]
    err = [
        [m - s.fps.ci_low for m, s in zip(med, summaries, strict=True)],
        [s.fps.ci_high - m for m, s in zip(med, summaries, strict=True)],
    ]
    fig, ax = plt.subplots(figsize=(max(6, 1.2 * len(summaries)), 4))
    ax.bar(range(len(summaries)), med, yerr=err, capsize=3)
    ax.set_xticks(range(len(summaries)), _labels(summaries), fontsize=7)
    ax.set_ylabel("frames per second (median, 95% CI)")
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path
