"""Plot evaluation scores and training losses."""

from collections import defaultdict
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import PercentFormatter, StrMethodFormatter


def save_figure(fig, directory: Path, name: str) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    fig.savefig(directory / f"{name}.png", dpi=180, bbox_inches="tight")
    plt.close(fig)


def training_curves(runs: dict, directory: Path) -> None:
    """
    Plot the losses recorded at each optimizer update.
    Color identifies the player and line style identifies the training seed.
    """
    losses = ["policy_loss", "value_loss"]
    for rows in runs.values():
        if any("regret_loss" in row for row in rows):
            losses.extend(["regret_loss", "ranking_loss"])
            break

    palette = plt.cm.tab10.colors
    styles = ["-", "--", "-.", ":"]
    names = list(dict.fromkeys(name for name, seed in runs))
    seeds = sorted({seed for name, seed in runs})

    nrows = len(losses) // 2
    fig, axes = plt.subplots(nrows, 2, figsize=(10, 3.4 * nrows), squeeze=False)

    for ax, loss in zip(axes.flat, losses):
        for (name, seed), rows in runs.items():
            points = [(row["updates"], row[loss]) for row in rows if loss in row]
            if not points:
                continue

            updates, values = zip(*points)
            color = palette[names.index(name) % len(palette)]
            style = styles[seeds.index(seed) % len(styles)]
            ax.plot(
                updates, values,
                color=color,
                linestyle=style,
                linewidth=1.1,
                alpha=0.85,
                label=f"{name} · {seed}",
            )

        ax.set_title(loss.replace("_", " ").capitalize(), loc="left", weight="bold")
        ax.set_xlabel("Optimizer updates")
        ax.xaxis.set_major_formatter(StrMethodFormatter("{x:,.0f}"))
        ax.grid(alpha=0.2)
        ax.spines[["right", "top"]].set_visible(False)

    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=min(len(runs), 4), frameon=False)
    fig.tight_layout(rect=(0, 0, 1, 1 - 0.12 / nrows))
    save_figure(fig, directory, "training_loss")


def score_matrix(rows: list[dict], directory: Path) -> None:
    """
    Each cell gives the row player's score against the column player.
    Leave cells blank when the two players have not met.
    """
    names = []
    for row in rows:
        for player in ("player1", "player2"):
            name = row[player]
            if name not in names:
                names.append(name)

    points = np.zeros((len(names), len(names)))
    games = np.zeros_like(points)

    for row in rows:
        i = names.index(row["player1"])
        j = names.index(row["player2"])
        draw_points = 0.5 * row["draws"]

        points[i, j] += row["wins"] + draw_points
        points[j, i] += row["losses"] + draw_points
        games[i, j] += row["games"]
        games[j, i] += row["games"]

    scores = np.full_like(points, np.nan)
    np.divide(points, games, out=scores, where=games > 0)

    size = max(4, len(names))
    fig, ax = plt.subplots(figsize=(size + 1, size), layout="constrained")
    ax.imshow(scores, cmap="RdBu", vmin=0, vmax=1)
    ax.set_title("Row player score", weight="bold")
    ax.set_xticks(range(len(names)), names, rotation=30, ha="right")
    ax.set_yticks(range(len(names)), names)

    for (i, j), score in np.ndenumerate(scores):
        if np.isfinite(score):
            color = "white" if abs(score - 0.5) > 0.28 else "black"
            ax.text(j, i, f"{score:.1%}", ha="center", va="center", color=color)

    save_figure(fig, directory, "score_matrix")


def _score_curves(parameter: str, series: dict, directory: Path) -> None:
    """Draw one line per matchup and training seed for a single parameter."""
    fig, ax = plt.subplots(figsize=(7.2, 4.2), layout="constrained")
    ticks = set()

    for (first, second, seed), points in series.items():
        label = f"{first} vs {second}"
        if seed is not None:
            label += f" · seed {seed}"

        points.sort(key=lambda row: row["value"])
        values = [row["value"] for row in points]
        scores = [row["score_rate"] for row in points]
        ticks.update(values)
        ax.plot(values, scores, marker="o", label=label)

    ax.axhline(0.5, color="0.5", ls="--", lw=1, zorder=0)
    if len(ticks) <= 8:
        ax.set_xticks(sorted(ticks))

    ax.set_xlabel("Optimizer updates" if parameter == "updates" else parameter)
    ax.set_ylabel("First player score")
    ax.set_ylim(-0.03, 1.03)
    ax.yaxis.set_major_formatter(PercentFormatter(1))
    ax.spines[["right", "top"]].set_visible(False)
    ax.grid(axis="y", alpha=0.2)
    ax.legend(frameon=False)

    name = "score_" + parameter.replace(".", "_")
    save_figure(fig, directory, name)


def evaluation_figures(rows: list[dict], directory: Path) -> None:
    """Plot fixed matches together and give each sweep its own figure."""
    fixed = []
    sweeps = defaultdict(list)

    for row in rows:
        parameter = row["parameter"]
        if parameter:
            sweeps[parameter].append(row)
        else:
            fixed.append(row)

    if fixed:
        score_matrix(fixed, directory)

    for parameter, matches in sweeps.items():
        series = defaultdict(list)
        for row in matches:
            key = (row["player1"], row["player2"], row["training_seed"])
            series[key].append(row)

        _score_curves(parameter, series, directory)
