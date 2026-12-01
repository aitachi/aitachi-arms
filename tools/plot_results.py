"""Render publication figures from recorded runs and aligned robot feedback."""

import csv
from datetime import datetime
import json
from pathlib import Path
import re

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator
import numpy as np


ROOT = Path(__file__).resolve().parent.parent
EVIDENCE = ROOT / "evidence"
FIGURES = ROOT / "figures"
PALETTE = ["#0c7a73", "#aa5a3d", "#6170a6", "#263950"]
INK, MUTED, GRID = "#192b40", "#516176", "#dbe5ec"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10,
                      "axes.titleweight": "bold", "text.color": INK,
                      "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED,
                      "savefig.facecolor": "white", "axes.facecolor": "white"})


def read(relative):
    return json.loads((EVIDENCE / relative).read_text(encoding="utf-8"))


def axes_style(ax):
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["bottom", "left"]].set_color(GRID)
    ax.set_axisbelow(True)
    ax.grid(axis="y", color=GRID, linewidth=.7)


def save(fig, slug):
    FIGURES.mkdir(exist_ok=True)
    for extension in ("png", "svg"):
        fig.savefig(FIGURES / f"{slug}.{extension}", dpi=240, bbox_inches="tight", pad_inches=.16)
    plt.close(fig)


def training():
    seen = {"original": [], "augmented": [], "extended": []}
    loss = re.compile(r"^Step\s+(\d+):.*?loss=(\d+(?:\.\d+)?)")
    group = None
    for line in (EVIDENCE / "offline-training.log").read_text(encoding="utf-8").splitlines():
        if line.startswith("LoRA expert"):
            group = re.search(r"mode=(original|augmented)", line).group(1)
        item = loss.search(line)
        if group and item:
            seen[group].append((int(item[1]), float(item[2])))
    for line in (EVIDENCE / "gpu-tuned-training.log").read_text(encoding="utf-8").splitlines():
        item = loss.search(line)
        if item:
            seen["extended"].append((200 + int(item[1]), float(item[2])))
    assert all(seen.values()), {k: len(v) for k, v in seen.items()}
    g = read("gpu-summary.json")
    start, end = map(datetime.fromisoformat, (g["start_local"], g["end_local"]))
    points = []
    with (EVIDENCE / "gpu-utilization.csv").open() as stream:
        for row in list(csv.reader(stream))[1:]:
            if len(row) == 5:
                stamp = datetime.strptime(row[0].strip(), "%Y/%m/%d %H:%M:%S.%f")
                if start <= stamp < end:
                    points.append(((stamp - start).total_seconds(), int(row[1].split()[0])))
    assert len(points) == g["samples"]
    fig, axes = plt.subplots(1, 2, figsize=(12.8, 4.2), layout="constrained")
    for ax in axes:
        axes_style(ax)
    names = {"original": "Original · 200 updates", "augmented": "Augmented · 200 updates",
             "extended": "Original → extended · +600 updates"}
    for group, color in zip(seen, PALETTE, strict=False):
        x, y = zip(*seen[group])
        axes[0].plot(x, y, color=color, marker="o", markersize=2, linewidth=1.45, label=names[group])
    axes[0].axvline(200, linestyle=":", color=MUTED, linewidth=.8)
    axes[0].set(title="A   Rank 32 training loss", xlabel="Cumulative optimizer updates", ylabel="Flow-matching loss")
    axes[0].legend(loc="upper right", fontsize=8, frameon=False)
    x, y = zip(*points)
    gpu = axes[1]
    gpu.plot(x, y, linewidth=1.1, color=PALETTE[0])
    gpu.axhline(90, linestyle="--", linewidth=1, color=PALETTE[1], label="90% utilization target")
    x = np.array(x)
    y = np.array(y)
    mask = y < 90
    gpu.scatter(x[mask], y[mask], s=13, color=PALETTE[1], zorder=4)
    gpu.set(xlim=(0, x.max() + 1), ylim=(55, 103), xlabel="Seconds from first logged optimizer update", ylabel="GPU utilization (%)",
            title=f'B   Optimizer phase · mean {g["mean_gpu_utilization_percent"]:.1f}%')
    gpu.legend(loc="lower left", frameon=False, fontsize=8)
    save(fig, "01-training-and-gpu-2d")


def comparison():
    values = read("final-lora-selection.json")
    candidates = values["candidates"]
    selected = values["selected"]
    extended = next(name for name in candidates if name.startswith("original-extended"))
    named = [None, "original", "augmented", extended]
    levels = [read("base-holdout-metrics.json")] + [candidates[n] for n in named[1:]]
    tags = ["π0.5 base", "Original · 200", "Augmented · 200", "Extended · 800"]
    bc = read("offline-bc-metrics.json")
    token = read("token-metrics.json")
    fig, axs = plt.subplots(1, 3, figsize=(14.3, 4.6), layout="constrained", gridspec_kw={"width_ratios": [1.15, 1, 1.1]})
    for ax in axs:
        axes_style(ax)
    colors = [PALETTE[0] if label == selected else "#91a2b2" for label in named]
    positions = np.arange(4)
    axs[0].barh(positions, [x["normalized_mae"] for x in levels], color=colors, height=.62)
    axs[0].set_yticks(positions, tags)
    axs[0].invert_yaxis()
    axs[0].set(xlabel="Normalized action MAE", title="A   LoRA comparison")
    axs[0].grid(axis="x", color=GRID, linewidth=.7)
    axs[0].grid(axis="y", visible=False)
    axs[0].set_xlim(0, max(x["normalized_mae"] for x in levels) * 1.34)
    for i, datum in enumerate(levels):
        axs[0].text(datum["normalized_mae"] + .025, i, f'{datum["normalized_mae"]:.3f}', va="center", fontweight="bold")
    axs[0].text(.00, -.23, "24 windows from one held-out recording", transform=axs[0].transAxes, fontsize=8, color=MUTED)
    ref, residual = bc["reference"], bc["offline_residual_bc"]
    b = axs[1].bar([0, 1], [ref["normalized_mae"], residual["normalized_mae"]],
                   color=["#91a2b2", PALETTE[0]], width=.62)
    axs[1].bar_label(b, fmt="%.3f", padding=4, fontweight="bold")
    axs[1].set_xticks([0, 1], ["Frozen LoRA", "Residual BC"])
    axs[1].set(ylabel="Normalized action MAE", title="B   Matched offline windows", ylim=(0, max(bar.get_height() for bar in b) * 1.22))
    axs[1].text(0, -.23, "32 windows · 5-step action blocks", transform=axs[1].transAxes, fontsize=8, color=MUTED)
    for field, caption, color in (("validation_mse", "Learned RL Token", PALETTE[0]),
                                  ("zero_token_validation_mse", "Token replaced with zero", PALETTE[1])):
        axs[2].plot([i["epoch"] for i in token], [i[field] for i in token], linewidth=1.7, marker="o",
                    markersize=2.8, label=caption, color=color)
    axs[2].set(xlabel="Epoch", ylabel="Held-out reconstruction MSE", title="C   Token ablation")
    axs[2].legend(frameon=False, loc="upper right", fontsize=8)
    save(fig, "02-offline-comparison-2d")


def trajectory():
    groups = {}
    with (ROOT / "data" / "end-effector-traces.csv").open() as stream:
        for row in csv.DictReader(stream):
            xyz = 1000 * np.array([float(row[axis]) for axis in ("x_m", "y_m", "z_m")])
            if np.isfinite(xyz).all():
                groups.setdefault(row["recording"], []).append((xyz, bool(int(row["valid_for_training"]))))
    assert len(groups) == 4
    fig = plt.figure(figsize=(13.8, 7.35), layout="constrained")
    spec = fig.add_gridspec(2, 3, width_ratios=(1, 1, 1), height_ratios=(1, 1))
    view = fig.add_subplot(spec[:, :2], projection="3d", proj_type="ortho")
    top = fig.add_subplot(spec[0, 2])
    side = fig.add_subplot(spec[1, 2])
    fig.suptitle("PiPER end-effector paths  |  Four recorded demonstrations", x=.04, ha="left", fontsize=17, fontweight="bold")
    all_xyz = np.vstack([row[0] for group in groups.values() for row in group])
    low = all_xyz.min(0)
    high = all_xyz.max(0)
    pad = np.maximum((high - low) * .06, 5)
    floor = low[2] - pad[2]
    for idx, (recording, values) in enumerate(groups.items()):
        color = PALETTE[idx]
        xyz = np.vstack([v[0] for v in values])
        valid = np.array([v[1] for v in values])
        supervised_xyz = np.where(valid[:, None], xyz, np.nan)
        view.plot(xyz[:,0], xyz[:,1], xyz[:,2], color=color, alpha=.18, linewidth=1.2)
        view.plot(supervised_xyz[:,0], supervised_xyz[:,1], supervised_xyz[:,2], color=color, linewidth=2.0)
        view.plot(xyz[:,0], xyz[:,1], np.full(len(xyz), floor), color=color, alpha=.18, linewidth=1.2, linestyle="--")
        view.scatter(*xyz[0], color=color, s=28, marker="o", edgecolor="white", linewidth=.7, depthshade=False)
        view.scatter(*xyz[-1], color=color, s=32, marker="s", edgecolor="white", linewidth=.7, depthshade=False)
        for ax, j in ((top, 1), (side, 2)):
            ax.plot(xyz[:,0], xyz[:,j], alpha=.18, linewidth=1.1, color=color)
            ax.plot(supervised_xyz[:,0], supervised_xyz[:,j], linewidth=1.55, color=color)
            ax.scatter(xyz[0,0], xyz[0,j], s=20, marker="o", color=color, edgecolor="white", linewidth=.5, zorder=4)
            ax.scatter(xyz[-1,0], xyz[-1,j], s=24, marker="s", color=color, edgecolor="white", linewidth=.5, zorder=4)
    view.set(xlim=(low[0]-pad[0], high[0]+pad[0]), ylim=(low[1]-pad[1], high[1]+pad[1]), zlim=(floor, high[2]+pad[2]),
             xlabel="X (mm)", ylabel="Y (mm)", zlabel="Z (mm)", title="A   Orthographic 3D path and floor projection")
    view.set_box_aspect(high - low + 2 * pad)
    view.view_init(elev=25, azim=-56)
    for axis in (view.xaxis, view.yaxis, view.zaxis):
        axis.set_major_locator(MaxNLocator(5))
        axis.pane.set_facecolor((.94, .97, .98, 1))
        axis.pane.set_edgecolor(GRID)
    for ax, col, title in ((top, 1, "B   Plan view"), (side, 2, "C   Elevation view")):
        axes_style(ax)
        ax.set(xlabel="X (mm)", ylabel=f'{"Y" if col == 1 else "Z"} (mm)', title=title,
               xlim=(low[0]-pad[0], high[0]+pad[0]), ylim=(low[col]-pad[col], high[col]+pad[col]))
        ax.set_aspect("equal", adjustable="box")
        ax.grid(color=GRID, linewidth=.7)
    handles = [Line2D([], [], color=PALETTE[i], linewidth=2, label=r[-10:]) for i, r in enumerate(groups)]
    handles += [Line2D([], [], color=MUTED, marker="o", linestyle="", label="Start"),
                Line2D([], [], color=MUTED, marker="s", linestyle="", label="End")]
    fig.legend(handles=handles, loc="outside lower center", ncol=6, frameon=False)
    save(fig, "03-end-effector-trajectory-3d")


if __name__ == "__main__":
    training()
    comparison()
    trajectory()
