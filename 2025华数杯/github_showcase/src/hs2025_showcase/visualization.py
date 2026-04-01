from __future__ import annotations

from pathlib import Path

import imageio.v2 as imageio
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from matplotlib.patches import Circle, FancyBboxPatch

from .constants import FEATURE_COLUMNS, TARGET_COLUMN


def apply_showcase_style() -> None:
    plt.style.use("seaborn-v0_8-whitegrid")
    plt.rcParams.update(
        {
            "figure.dpi": 140,
            "savefig.dpi": 220,
            "axes.facecolor": "#f8fafc",
            "figure.facecolor": "#f2f5f9",
            "grid.alpha": 0.25,
            "axes.titleweight": "bold",
            "axes.labelweight": "bold",
            "font.size": 11,
        }
    )


def _style_dark_axis(ax) -> None:
    ax.set_facecolor("#0b1325")
    for spine in ax.spines.values():
        spine.set_color("#5d789b")
    ax.tick_params(colors="#d7e2f0")
    ax.xaxis.label.set_color("#e5edf8")
    ax.yaxis.label.set_color("#e5edf8")
    ax.title.set_color("#f8fbff")
    ax.grid(color="#88a4c4", alpha=0.16)


def plot_surrogate_fit(df: pd.DataFrame, pred: np.ndarray, output_path: Path) -> None:
    apply_showcase_style()
    output_path.parent.mkdir(parents=True, exist_ok=True)

    y_true = df[TARGET_COLUMN].to_numpy(dtype=float)
    residual = pred - y_true

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.8))

    axes[0].scatter(y_true, pred, s=48, c="#1f77b4", alpha=0.82, edgecolors="white", linewidths=0.7)
    lo = min(y_true.min(), pred.min())
    hi = max(y_true.max(), pred.max())
    axes[0].plot([lo, hi], [lo, hi], "--", color="#ef6c00", linewidth=2.0)
    axes[0].set_title("Surrogate Fit")
    axes[0].set_xlabel("Observed M")
    axes[0].set_ylabel("Predicted M")

    axes[1].scatter(df["T"], residual, s=45, c="#2a9d8f", alpha=0.85, edgecolors="white", linewidths=0.7)
    axes[1].axhline(0, linestyle="--", color="#c1121f", linewidth=1.5)
    axes[1].set_title("Residual vs Temperature")
    axes[1].set_xlabel("T (degC)")
    axes[1].set_ylabel("Residual")

    axes[2].hist(residual, bins=12, color="#264653", alpha=0.88, edgecolor="white")
    axes[2].set_title("Residual Distribution")
    axes[2].set_xlabel("Residual")
    axes[2].set_ylabel("Count")

    plt.tight_layout()
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)


def plot_factor_analysis(main_effects: pd.DataFrame, interaction_effects: pd.DataFrame, output_path: Path) -> None:
    apply_showcase_style()
    output_path.parent.mkdir(parents=True, exist_ok=True)

    fig, axes = plt.subplots(1, 2, figsize=(13.4, 4.8))

    ordered_main = main_effects.sort_values("effect_range", ascending=True)
    axes[0].barh(
        ordered_main["feature"],
        ordered_main["effect_range"],
        color=["#4e79a7", "#59a14f", "#f28e2b"],
        alpha=0.9,
    )
    axes[0].set_title("Main Effect Strength (Q4)")
    axes[0].set_xlabel("Predicted M range")
    axes[0].set_ylabel("Factor")

    ordered_inter = interaction_effects.sort_values("interaction_max_abs", ascending=True)
    axes[1].barh(
        ordered_inter["pair"],
        ordered_inter["interaction_max_abs"],
        color="#8b5cf6",
        alpha=0.88,
    )
    axes[1].set_title("Interaction Strength")
    axes[1].set_xlabel("Max absolute interaction residual")
    axes[1].set_ylabel("Factor pair")

    plt.tight_layout()
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)


def plot_partial_dependence(partial_df: pd.DataFrame, reference_point: np.ndarray, output_path: Path) -> None:
    apply_showcase_style()
    output_path.parent.mkdir(parents=True, exist_ok=True)

    fig, axes = plt.subplots(1, 3, figsize=(15.8, 4.8), sharey=True)

    palette = ["#e76f51", "#2a9d8f", "#3a86ff"]
    for idx, feature in enumerate(FEATURE_COLUMNS):
        subset = partial_df[partial_df["feature"] == feature]
        axes[idx].plot(subset["x"], subset["predicted_M"], color=palette[idx], linewidth=2.5)
        axes[idx].axvline(reference_point[idx], color="#1d3557", linestyle="--", linewidth=1.5, alpha=0.8)
        axes[idx].axhline(float(subset["reference_M"].iloc[0]), color="#adb5bd", linestyle=":", linewidth=1.2)
        axes[idx].set_title(f"Partial Dependence: {feature}")
        axes[idx].set_xlabel(feature)

    axes[0].set_ylabel("Predicted pore area ratio")

    plt.tight_layout()
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)


def plot_convergence(history: pd.DataFrame, output_path: Path) -> None:
    apply_showcase_style()
    output_path.parent.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(10, 4.8))
    ax.plot(history["generation"], history["best_fitness"], color="#1565c0", linewidth=2.4, label="Best")
    ax.plot(history["generation"], history["avg_fitness"], color="#ef6c00", linewidth=1.8, label="Average")
    ax.fill_between(
        history["generation"],
        history["avg_fitness"] - history["std_fitness"],
        history["avg_fitness"] + history["std_fitness"],
        color="#ffcc80",
        alpha=0.35,
        label="Average +/- std",
    )
    ax.set_title("GA Convergence")
    ax.set_xlabel("Generation")
    ax.set_ylabel("Predicted Pore Area Ratio")
    ax.legend(loc="best")
    plt.tight_layout()
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)


def _grid_predict(model, bounds: np.ndarray, fixed_idx: int, fixed_value: float, grid_n: int = 120):
    ids = [0, 1, 2]
    ids.remove(fixed_idx)
    i, j = ids

    x = np.linspace(bounds[i, 0], bounds[i, 1], grid_n)
    y = np.linspace(bounds[j, 0], bounds[j, 1], grid_n)
    xx, yy = np.meshgrid(x, y)

    points = np.zeros((grid_n * grid_n, 3), dtype=float)
    points[:, fixed_idx] = fixed_value
    points[:, i] = xx.ravel()
    points[:, j] = yy.ravel()

    zz = model.predict(points).reshape(grid_n, grid_n)
    return xx, yy, zz, i, j


def plot_response_surfaces(model, bounds: np.ndarray, best_real: np.ndarray, output_path: Path) -> None:
    apply_showcase_style()
    output_path.parent.mkdir(parents=True, exist_ok=True)

    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    pairs = [
        (2, best_real[2], "T-H Surface | SC fixed"),
        (1, best_real[1], "T-SC Surface | H fixed"),
        (0, best_real[0], "H-SC Surface | T fixed"),
    ]

    cmap_list = ["viridis", "magma", "cividis"]

    for k, (fixed_idx, fixed_value, title) in enumerate(pairs):
        ax = axes.flat[k]
        xx, yy, zz, i, j = _grid_predict(model, bounds, fixed_idx, fixed_value)
        contour = ax.contourf(xx, yy, zz, levels=24, cmap=cmap_list[k], alpha=0.95)
        fig.colorbar(contour, ax=ax, shrink=0.85)
        ax.scatter(best_real[i], best_real[j], s=90, marker="*", c="white", edgecolors="#d62828", linewidths=1.4)
        ax.set_xlabel(FEATURE_COLUMNS[i])
        ax.set_ylabel(FEATURE_COLUMNS[j])
        ax.set_title(title)

    ax = axes.flat[3]
    labels = ["T", "H", "SC"]
    ax.bar(labels, best_real, color=["#457b9d", "#2a9d8f", "#e76f51"], alpha=0.9)
    ax.set_title("Best Control Variables")
    ax.set_ylabel("Value")

    plt.tight_layout()
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)


def create_cover_gif(
    model,
    bounds: np.ndarray,
    history: pd.DataFrame,
    trajectory_real: np.ndarray,
    output_path: Path,
    fps: int = 14,
    max_frames: int = 90,
) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)

    n_total = len(history)
    step = max(1, n_total // max_frames)
    frame_ids = list(range(0, n_total, step))
    if frame_ids[-1] != n_total - 1:
        frame_ids.append(n_total - 1)

    best_sc = float(history["best_SC"].iloc[-1])
    xx, yy, zz, _, _ = _grid_predict(model, bounds, fixed_idx=2, fixed_value=best_sc, grid_n=140)
    surface_min = float(np.min(zz))
    surface_max = float(np.max(zz))

    gen = history["generation"].to_numpy(dtype=float)
    best = history["best_fitness"].to_numpy(dtype=float)
    avg = history["avg_fitness"].to_numpy(dtype=float)
    std = history["std_fitness"].to_numpy(dtype=float)

    frames = []
    for idx in frame_ids:
        fig, axes = plt.subplots(1, 2, figsize=(13.8, 6.0), facecolor="#030a17")
        ax0, ax1 = axes
        _style_dark_axis(ax0)
        _style_dark_axis(ax1)

        c = ax0.contourf(xx, yy, zz, levels=32, cmap="turbo", alpha=0.96)
        cbar = fig.colorbar(c, ax=ax0, shrink=0.88)
        cbar.outline.set_edgecolor("#5d789b")
        cbar.ax.tick_params(colors="#d7e2f0")

        path = trajectory_real[: idx + 1]
        ax0.plot(path[:, 0], path[:, 1], color="#8ec9ff", linewidth=2.2, alpha=0.95)
        ax0.scatter(path[:, 0], path[:, 1], s=11, c="#60a5fa", alpha=0.28)
        ax0.scatter(path[-1, 0], path[-1, 1], c="#fef08a", s=140, marker="*", edgecolors="#f43f5e", linewidths=1.5)
        ax0.set_title("Optimization Path on T-H Surface")
        ax0.set_xlabel("T (degC)")
        ax0.set_ylabel("H (%)")
        ax0.text(
            0.02,
            0.97,
            f"Surface Range: [{surface_min:.2f}, {surface_max:.2f}]",
            transform=ax0.transAxes,
            ha="left",
            va="top",
            color="#c7d7eb",
            fontsize=10,
            bbox={"facecolor": "#1f324d", "edgecolor": "#6f8cae", "alpha": 0.74, "pad": 4},
        )

        ax1.plot(gen, best, color="#4da3ff", linewidth=2.2, alpha=0.2)
        ax1.plot(gen[: idx + 1], best[: idx + 1], color="#3b82f6", linewidth=2.8, label="Best fitness")
        ax1.plot(gen[: idx + 1], avg[: idx + 1], color="#ff8f3f", linewidth=2.1, label="Average fitness")
        ax1.fill_between(
            gen[: idx + 1],
            avg[: idx + 1] - std[: idx + 1],
            avg[: idx + 1] + std[: idx + 1],
            color="#ffd6a5",
            alpha=0.18,
            label="Average +/- std",
        )
        ax1.axvline(gen[idx], linestyle="--", color="#ff4d6d", linewidth=1.6, alpha=0.82)
        ax1.scatter(gen[idx], best[idx], c="#ff4d6d", s=82, zorder=5)
        ax1.set_title("Generation-wise Convergence")
        ax1.set_xlabel("Generation")
        ax1.set_ylabel("Predicted pore area ratio")
        ymin = float(np.min(avg - std)) - 1.0
        ymax = float(np.max(best)) + 1.2
        ax1.set_ylim(ymin, ymax)

        legend = ax1.legend(loc="lower right", framealpha=0.25, facecolor="#0b1325", edgecolor="#6f8cae")
        for txt in legend.get_texts():
            txt.set_color("#e7eff9")

        summary = (
            f"Gen {int(gen[idx])} | Best={best[idx]:.4f}\n"
            f"T={history['best_T'].iloc[idx]:.2f}  H={history['best_H'].iloc[idx]:.2f}  SC={history['best_SC'].iloc[idx]:.2f}"
        )

        fig.tight_layout(rect=(0, 0.08, 1, 1))

        progress = (idx + 1) / n_total
        bar_ax = fig.add_axes([0.08, 0.045, 0.84, 0.015])
        bar_ax.set_facecolor("#0b1325")
        bar_ax.barh([0], [1.0], color="#1e293b", height=0.8)
        bar_ax.barh([0], [progress], color="#22d3ee", height=0.8)
        bar_ax.set_xlim(0, 1)
        bar_ax.set_xticks([])
        bar_ax.set_yticks([])
        for spine in bar_ax.spines.values():
            spine.set_visible(False)

        fig.text(0.5, 0.015, summary, ha="center", va="bottom", fontsize=11, color="#d7e2f0")

        fig.canvas.draw()
        rgba = np.asarray(fig.canvas.buffer_rgba())
        frames.append(rgba[:, :, :3].copy())
        plt.close(fig)

    imageio.mimsave(output_path, frames, fps=fps, loop=0)


def create_mechanism_story_gif(
    bounds: np.ndarray,
    best_real: np.ndarray,
    best_fitness: float,
    output_path: Path,
    fps: int = 14,
    frames_per_stage: int = 18,
) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)

    stages = [
        {
            "title": "DMF Evaporation Kinetics",
            "short": "Evaporation",
            "model": "dC_dmf/dt = -k_e(T,H) * C_dmf",
            "color": "#38bdf8",
            "tag": "Kinetic model",
        },
        {
            "title": "Precipitation by Solubility Shift",
            "short": "Precipitation",
            "model": "dP/dt = alpha_s*max(C_s-S_s(T),0) + alpha_c*max(C_c-S_c(T),0)",
            "color": "#f59e0b",
            "tag": "Mass-balance model",
        },
        {
            "title": "Brownian Diffusion of Micro-droplets",
            "short": "Brownian",
            "model": "<r^2> = 6*D*t,  D = k_B*T/(6*pi*mu*R)",
            "color": "#60a5fa",
            "tag": "Diffusion dynamics",
        },
        {
            "title": "Collision and Coalescence",
            "short": "Collision",
            "model": "dN/dt = -K_c*N^2",
            "color": "#f472b6",
            "tag": "Collision kinetics",
        },
        {
            "title": "Growth by Absorbing Small Droplets",
            "short": "Growth",
            "model": "dR/dt = k_g*(C_small-C_eq)/R",
            "color": "#a78bfa",
            "tag": "Collision kinetics",
        },
    ]

    total_frames = max(25, frames_per_stage * len(stages))
    rng = np.random.default_rng(20260331)
    walk_steps = rng.normal(0.0, 0.032, size=(total_frames + 2, 2))
    walk = np.cumsum(walk_steps, axis=0)
    walk[:, 0] = np.clip(walk[:, 0] + 0.14, 0.05, 0.95)
    walk[:, 1] = np.clip(walk[:, 1] + 0.24, 0.08, 0.92)

    norm = (best_real - bounds[:, 0]) / (bounds[:, 1] - bounds[:, 0] + 1e-12)
    norm = np.clip(norm, 0.0, 1.0)

    frames = []
    for frame_idx in range(total_frames):
        stage_idx = min(len(stages) - 1, frame_idx // frames_per_stage)
        stage = stages[stage_idx]
        phase = (frame_idx % frames_per_stage) / max(1, frames_per_stage - 1)

        fig = plt.figure(figsize=(14.0, 7.4), facecolor="#020617")
        main_ax = fig.add_axes([0.04, 0.12, 0.92, 0.80])
        _style_dark_axis(main_ax)
        main_ax.set_xlim(0, 1)
        main_ax.set_ylim(0, 1)
        main_ax.set_xticks([])
        main_ax.set_yticks([])

        gx = np.linspace(0.0, 1.0, 280)
        gy = np.linspace(0.0, 1.0, 180)
        grad = np.outer(np.sqrt(gy), gx)
        main_ax.imshow(grad, extent=[0, 1, 0, 1], origin="lower", cmap="bone", alpha=0.12, aspect="auto")

        # Top process timeline with highlighted stage.
        x_pos = np.linspace(0.12, 0.88, len(stages))
        for i, stage_info in enumerate(stages):
            is_active = i == stage_idx
            is_done = i < stage_idx
            edge = stage_info["color"] if (is_active or is_done) else "#4b5d79"
            face = stage_info["color"] if is_active else ("#19304b" if is_done else "#0b1325")
            alpha = 0.82 if is_active else (0.55 if is_done else 0.45)
            box = FancyBboxPatch(
                (x_pos[i] - 0.085, 0.86),
                0.17,
                0.10,
                boxstyle="round,pad=0.012,rounding_size=0.02",
                facecolor=face,
                edgecolor=edge,
                linewidth=1.7,
                alpha=alpha,
            )
            main_ax.add_patch(box)
            main_ax.text(
                x_pos[i],
                0.92,
                f"{i + 1}. {stage_info['short']}",
                ha="center",
                va="center",
                color="#f8fafc",
                fontsize=9.6,
                weight="bold",
            )
            if i < len(stages) - 1:
                main_ax.annotate(
                    "",
                    xy=(x_pos[i + 1] - 0.095, 0.91),
                    xytext=(x_pos[i] + 0.095, 0.91),
                    arrowprops={
                        "arrowstyle": "-|>",
                        "lw": 1.4,
                        "color": "#7da2ce" if i < stage_idx else "#465e80",
                    },
                )

        # Left control panel for T/H/SC.
        panel_ax = fig.add_axes([0.05, 0.18, 0.22, 0.62])
        _style_dark_axis(panel_ax)
        panel_ax.set_xlim(0, 1)
        panel_ax.set_ylim(0, 1)
        panel_ax.set_xticks([])
        panel_ax.set_yticks([])
        panel_ax.set_title("Process Controls", fontsize=11)

        labels = ["T", "H", "SC"]
        colors = ["#38bdf8", "#34d399", "#f59e0b"]
        y_locs = [0.76, 0.52, 0.28]
        for k, (label, color, y0) in enumerate(zip(labels, colors, y_locs)):
            pulse = 0.08 * np.sin(2 * np.pi * (phase + 0.2 * k))
            bar_value = float(np.clip(norm[k] + pulse, 0.03, 0.98))
            panel_ax.barh([y0], [0.86], left=0.08, height=0.12, color="#1f2d45", alpha=0.95)
            panel_ax.barh([y0], [0.86 * bar_value], left=0.08, height=0.12, color=color, alpha=0.9)
            panel_ax.text(0.07, y0 + 0.09, label, color="#e2e8f0", fontsize=10, weight="bold")
            panel_ax.text(0.92, y0 - 0.01, f"{best_real[k]:.2f}", color="#dbeafe", fontsize=9, ha="right")

        panel_ax.text(
            0.08,
            0.08,
            f"Predicted M*: {best_fitness:.4f}",
            color="#f8fafc",
            fontsize=10,
            bbox={"facecolor": "#15314f", "edgecolor": "#4c78a8", "alpha": 0.75, "pad": 4},
        )

        scene_ax = fig.add_axes([0.30, 0.19, 0.64, 0.60])
        _style_dark_axis(scene_ax)
        scene_ax.set_xlim(0, 1)
        scene_ax.set_ylim(0, 1)
        scene_ax.set_xticks([])
        scene_ax.set_yticks([])
        scene_ax.set_title(stage["title"], fontsize=12)

        if stage_idx == 0:
            x = np.linspace(0.05, 0.95, 240)
            k_e = 1.2 + 1.3 * phase
            y = 0.88 * np.exp(-k_e * x) + 0.05
            scene_ax.plot(x, y, color="#7dd3fc", linewidth=2.8)
            scene_ax.fill_between(x, y, 0.05, color="#0f766e", alpha=0.24)
            scene_ax.text(0.08, 0.81, "Faster evaporation -> stronger phase separation", color="#cbd5e1", fontsize=10)
        elif stage_idx == 1:
            x = np.linspace(0.05, 0.95, 240)
            conc = 0.20 + 0.75 * x
            sol = 0.62 + 0.06 * np.sin(2 * np.pi * (x + 0.4 * phase))
            scene_ax.plot(x, conc, color="#fca311", linewidth=2.4, label="Concentration")
            scene_ax.plot(x, sol, color="#93c5fd", linewidth=2.0, label="Solubility limit")
            scene_ax.fill_between(x, conc, sol, where=conc > sol, color="#f97316", alpha=0.28)
            scene_ax.legend(loc="upper left", framealpha=0.28, facecolor="#0b1325", edgecolor="#6f8cae")
        elif stage_idx == 2:
            path = walk[: frame_idx + 2]
            scene_ax.plot(path[:, 0], path[:, 1], color="#93c5fd", linewidth=2.0, alpha=0.95)
            scene_ax.scatter(path[:, 0], path[:, 1], s=16, color="#38bdf8", alpha=0.35)
            scene_ax.scatter(path[-1, 0], path[-1, 1], s=90, color="#fef08a", edgecolors="#f43f5e", linewidths=1.4)
            cloud = rng.uniform(0.08, 0.92, size=(40, 2))
            scene_ax.scatter(cloud[:, 0], cloud[:, 1], s=10, color="#60a5fa", alpha=0.18)
        elif stage_idx == 3:
            center = np.array([0.52, 0.50])
            radius_mid = 0.09 + 0.03 * phase
            for n in range(20):
                angle = 2.0 * np.pi * n / 20.0 + 0.15 * frame_idx
                rad = 0.34 - 0.18 * phase + 0.02 * np.sin(frame_idx * 0.13 + n)
                px = center[0] + rad * np.cos(angle)
                py = center[1] + 0.72 * rad * np.sin(angle)
                scene_ax.add_patch(Circle((px, py), 0.018, color="#fde68a", alpha=0.86, ec="#f59e0b", lw=0.6))
                scene_ax.plot([px, center[0]], [py, center[1]], color="#7c3aed", alpha=0.12, linewidth=1.0)
            scene_ax.add_patch(Circle(tuple(center), radius_mid, color="#f472b6", alpha=0.62, ec="#e879f9", lw=1.5))
        else:
            center = np.array([0.55, 0.50])
            big_r = 0.10 + 0.12 * phase
            scene_ax.add_patch(Circle(tuple(center), big_r, color="#c084fc", alpha=0.70, ec="#e9d5ff", lw=1.8))
            for n in range(14):
                angle = 2.0 * np.pi * n / 14.0 + 0.20 * frame_idx
                rad = 0.36 - 0.21 * phase
                px = center[0] + rad * np.cos(angle)
                py = center[1] + 0.72 * rad * np.sin(angle)
                scene_ax.add_patch(Circle((px, py), 0.015, color="#fde68a", alpha=0.92, ec="#f59e0b", lw=0.5))
                scene_ax.annotate(
                    "",
                    xy=(center[0] + 0.88 * big_r * np.cos(angle), center[1] + 0.88 * big_r * np.sin(angle)),
                    xytext=(px, py),
                    arrowprops={"arrowstyle": "->", "lw": 0.8, "color": "#93c5fd", "alpha": 0.55},
                )

        scene_ax.text(
            0.03,
            0.03,
            stage["tag"],
            color=stage["color"],
            fontsize=10,
            weight="bold",
            bbox={"facecolor": "#0b1325", "edgecolor": stage["color"], "alpha": 0.74, "pad": 3},
        )

        fig.text(0.50, 0.94, "Porous-Membrane Formation: Mechanism Storyboard", ha="center", color="#f8fafc", fontsize=15, weight="bold")
        fig.text(0.50, 0.08, stage["model"], ha="center", color="#cbd5e1", fontsize=11)

        progress = (frame_idx + 1) / total_frames
        bar_ax = fig.add_axes([0.06, 0.04, 0.88, 0.02])
        bar_ax.set_facecolor("#0b1325")
        bar_ax.barh([0], [1.0], color="#1e293b", height=0.8)
        bar_ax.barh([0], [progress], color=stage["color"], height=0.8)
        bar_ax.set_xlim(0, 1)
        bar_ax.set_xticks([])
        bar_ax.set_yticks([])
        for spine in bar_ax.spines.values():
            spine.set_visible(False)

        fig.canvas.draw()
        rgba = np.asarray(fig.canvas.buffer_rgba())
        frames.append(rgba[:, :, :3].copy())
        plt.close(fig)

    imageio.mimsave(output_path, frames, fps=fps, loop=0)
