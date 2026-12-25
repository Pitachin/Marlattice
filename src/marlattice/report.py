"""Turn finished training runs into tables and one figure.

    PYTHONPATH=src python -m marlattice.report --runs runs --output results

The seed is the unit of evidence: every seed gives one number per world, and
the 95% intervals say how much the mean would vary with other seeds. They are
percentile bootstrap intervals: redraw the seeds with replacement many times
and keep the middle 95% of the means.
"""

import argparse
import csv
import json
from pathlib import Path
from typing import Any

import numpy as np

from marlattice.scenarios import SCENARIO_SETS
from marlattice.train import INFO_MODES, REWARD_MODES

Row = dict[str, Any]
Interval = tuple[float, float, float]  # Mean, low end, high end.
RESAMPLES = 10_000
WORLDS = ("world_1", "world_2")
# Extra steps count successful episodes only. When many episodes fail, the rest
# are a special selection, so the average is not shown.
MIN_SUCCESS = 0.9


def load_rows(runs: Path) -> list[Row]:
    """Return one row per finished run and world."""
    rows, versions = [], set()
    for scores_file in sorted(runs.glob("*/scores.json")):
        saved = json.loads((scores_file.parent / "config.json").read_text())
        versions.add(saved["code_sha256"])
        settings = {key: saved["config"][key] for key in ("map", "reward", "info", "seed")}
        for world, scores in json.loads(scores_file.read_text()).items():
            rows.append({**settings, "world": world, **scores})
    if not rows:
        raise SystemExit(f"No finished runs in {runs}")
    if len(versions) > 1:
        print(f"Warning: these runs come from {len(versions)} different versions of the code")
    return rows


def select(rows: list[Row], score: str, **where: str) -> np.ndarray:
    """Return one score per matching row. Runs that never succeeded have no extra steps."""
    values = [
        row[score]
        for row in rows
        if all(row[key] == value for key, value in where.items()) and row[score] is not None
    ]
    return np.array(values, dtype=float)


def bootstrap_mean(values: np.ndarray) -> Interval:
    """Return the mean over seeds with a 95% bootstrap interval."""
    means = _resampled_means(values, np.random.default_rng(0))
    low, high = np.percentile(means, [2.5, 97.5])
    return float(values.mean()), float(low), float(high)


def bootstrap_difference(first: np.ndarray, second: np.ndarray) -> Interval:
    """Return mean(first) - mean(second) with a 95% bootstrap interval."""
    rng = np.random.default_rng(0)
    differences = _resampled_means(first, rng) - _resampled_means(second, rng)
    low, high = np.percentile(differences, [2.5, 97.5])
    return float(first.mean() - second.mean()), float(low), float(high)


def _resampled_means(values: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    return rng.choice(values, size=(RESAMPLES, len(values))).mean(axis=1)


def write_tables(rows: list[Row], file: Path) -> None:
    """Write the condition table and the value of information as Markdown."""
    lines = [
        "| Map | Reward | Information | World | Seeds | Success | Extra steps | A arrives at tick |",
        "|---|---|---|---:|---:|---:|---:|---:|",
    ]
    conditions = [(m, r, i, w) for m in SCENARIO_SETS for r in REWARD_MODES
                  for i in INFO_MODES for w in WORLDS]
    for map_name, reward, info, world in conditions:
        where = {"map": map_name, "reward": reward, "info": info, "world": world}
        success = select(rows, "success_rate", **where)
        extra = select(rows, "extra_steps", **where)
        if len(success):
            enough = success.mean() >= MIN_SUCCESS
            shown = _format(bootstrap_mean(extra)) if enough else "too few successes"
            lines.append(
                f"| {map_name} | {reward} | {info} | {world[-1]} | {len(success)} "
                f"| {success.mean():.0%} | {shown} "
                f"| {_format(bootstrap_mean(select(rows, 'robot_0_arrival', **where)))} |"
            )

    comparisons = [
        ("Value of knowing the goal", "memory", "visible_memory"),
        ("The same without memory, which mixes two effects", "hidden", "visible"),
    ]
    for title, without, with_goal in comparisons:
        lines += [
            "",
            f"{title}: extra steps with `{without}` minus extra steps with `{with_goal}`. "
            "Positive means the information saves steps.",
            "",
            "| Map | Reward | World 1 | World 2 |",
            "|---|---|---:|---:|",
        ]
        for map_name in SCENARIO_SETS:
            for reward in REWARD_MODES:
                cells = [
                    _steps_saved(rows, without, with_goal, map=map_name, reward=reward, world=world)
                    for world in WORLDS
                ]
                lines.append(f"| {map_name} | {reward} | {' | '.join(cells)} |")
    file.write_text("\n".join(lines) + "\n")


def _steps_saved(rows: list[Row], without: str, with_goal: str, **where: str) -> str:
    for info in (without, with_goal):
        success = select(rows, "success_rate", info=info, **where)
        if len(success) == 0 or success.mean() < MIN_SUCCESS:
            return "too few successes"
    return _format(
        bootstrap_difference(
            select(rows, "extra_steps", info=without, **where),
            select(rows, "extra_steps", info=with_goal, **where),
        )
    )


def _format(interval: Interval) -> str:
    # Adding 0.0 turns "-0.00" into "0.00".
    mean, low, high = (round(value, 2) + 0.0 for value in interval)
    return f"{mean:.2f} ({low:.2f} to {high:.2f})"


def draw_figure(rows: list[Row], file: Path) -> None:
    """Draw extra steps: one column per map, one row per reward mode."""
    import matplotlib

    matplotlib.use("Agg")
    from matplotlib import pyplot as plt

    ink, muted, grid = "#191919", "#666666", "#e4e4e4"
    colors = {"world_1": "#257de0", "world_2": "#f47230"}
    labels = {"world_1": "World 1: B goes to 1", "world_2": "World 2: B goes to 2"}
    if "svg" in file.suffix:
        matplotlib.rcParams["svg.hashsalt"] = "marlattice"  # Same data, same file.
    figure, axes = plt.subplots(
        len(REWARD_MODES), len(SCENARIO_SETS), figsize=(11, 6.6), sharex=True, sharey=True
    )
    jitter = np.random.default_rng(0)
    for (reward, map_name), axis in zip(
        [(r, m) for r in REWARD_MODES for m in SCENARIO_SETS], axes.flat, strict=True
    ):
        for x, info in enumerate(INFO_MODES):
            for world, shift in (("world_1", -0.17), ("world_2", 0.17)):
                where = {"map": map_name, "reward": reward, "info": info, "world": world}
                success = select(rows, "success_rate", **where)
                if not len(success):
                    continue
                if success.mean() < MIN_SUCCESS:
                    axis.text(x + shift, 0.35, f"{success.mean():.0%} succeed", rotation=90,
                              ha="center", va="bottom", fontsize=8.5, color=muted)
                    continue
                extra = select(rows, "extra_steps", **where)
                spread = jitter.uniform(-0.09, 0.09, len(extra))
                axis.scatter(x + shift + spread, extra, s=11, color=colors[world], alpha=0.35,
                             linewidths=0, zorder=2)
                mean, low, high = bootstrap_mean(extra)
                axis.plot([x + shift] * 2, [low, high], color=ink, linewidth=1.6, zorder=3)
                axis.scatter([x + shift], [mean], s=58, color=colors[world], edgecolors="white",
                             linewidths=1.5, zorder=4)
        axis.set_xticks(range(len(INFO_MODES)),
                        [name.replace("visible_memory", "visible +\nmemory") for name in INFO_MODES])
        axis.set_xlim(-0.5, len(INFO_MODES) - 0.5)
        axis.tick_params(length=0, labelsize=9.5, colors=muted)
        axis.grid(axis="y", color=grid, linewidth=0.8)
        axis.set_axisbelow(True)
        axis.spines[["top", "right", "left"]].set_visible(False)
        axis.spines["bottom"].set_color(grid)
        if reward == REWARD_MODES[0]:
            axis.set_title(map_name, fontsize=12, color=ink, loc="left", fontweight="bold")
        if map_name == next(iter(SCENARIO_SETS)):
            axis.set_ylabel(f"{reward} reward\nextra steps", fontsize=10.5, color=ink)
    axes.flat[0].set_ylim(bottom=-0.3)
    handles = [
        plt.Line2D([], [], marker="o", linestyle="", color=colors[world], markersize=8, label=label)
        for world, label in labels.items()
    ]
    figure.legend(handles=handles, loc="upper left", ncols=2, frameon=False, fontsize=10.5,
                  labelcolor=ink, bbox_to_anchor=(0.055, 1.0), handletextpad=0.2)
    figure.text(0.99, 0.005, "Large dot: mean over seeds. Line: 95% interval. Small dots: seeds.",
                ha="right", fontsize=9, color=muted)
    figure.tight_layout(rect=(0, 0.025, 1, 0.95))
    figure.savefig(file, dpi=200, facecolor="white", metadata={"Date": None}
                   if file.suffix == ".svg" else None)
    plt.close(figure)


def main() -> None:
    parser = argparse.ArgumentParser(description="Summarize finished training runs.")
    parser.add_argument("--runs", type=Path, default=Path("runs"))
    parser.add_argument("--output", type=Path, default=Path("results"))
    args = parser.parse_args()

    rows = load_rows(args.runs)
    args.output.mkdir(parents=True, exist_ok=True)
    with (args.output / "scores.csv").open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    write_tables(rows, args.output / "tables.md")
    draw_figure(rows, args.output / "extra_steps.png")
    print((args.output / "tables.md").read_text())


if __name__ == "__main__":
    main()
