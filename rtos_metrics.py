"""
rtos_metrics.py — RTOS Metrics Tracker & Plotter
==================================================
Centralised metrics collection for both GUI training and CARLA evaluation.

Tracks per-episode:
  - deadline misses
  - control latency (ms)
  - perception delay (ms)
  - reward / collisions

Produces four RTOS-specific plots:
  1. rtos_deadline_misses.png    — deadline misses per episode
  2. rtos_control_latency.png   — control latency histogram (all episodes)
  3. rtos_perception_delay.png  — perception delay over time
  4. rtos_reward_vs_misses.png  — scatter: total reward vs deadline misses

Also exports a CSV with all RTOS episode metrics.
"""

from __future__ import annotations

import csv
import os
from dataclasses import dataclass, field
from typing import Optional

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


# ─────────────────────────────────────────────────────────────────────────────
# RTOSEpisodeRecord — one record per episode
# ─────────────────────────────────────────────────────────────────────────────

@dataclass
class RTOSEpisodeRecord:
    episode:              int
    total_reward:         float
    collisions:           int
    deadline_misses:      int
    control_latency_mean: float    # mean ms
    control_latency_max:  float    # worst-case ms
    perception_delay_mean: float
    perception_delay_max:  float
    steps:                int
    terminated_reason:    str      # "collision" | "deadline_excess" | "timeout"


# ─────────────────────────────────────────────────────────────────────────────
# RTOSMetricsTracker
# ─────────────────────────────────────────────────────────────────────────────

class RTOSMetricsTracker:
    """
    Accumulates per-episode RTOS data and generates diagnostic plots + CSV.

    Usage
    ──────
        tracker = RTOSMetricsTracker()
        # After each episode:
        tracker.record_episode(
            rtos_snapshot   = shared_state.snapshot(),
            scheduler       = scheduler,
            ep_reward       = total_reward,
            ep_collisions   = num_collisions,
            ep_steps        = steps,
            term_reason     = "timeout",
        )
        # After all episodes:
        tracker.plot_rtos_metrics("rl_evaluation_plots")
        tracker.export_csv("rl_evaluation_plots")
    """

    def __init__(self):
        self.records: list[RTOSEpisodeRecord] = []
        # Running collections across all episodes (for histogram)
        self._all_control_latencies: list[float] = []
        self._all_perception_delays: list[float]  = []

    def record_episode(
        self,
        rtos_snapshot: dict,
        scheduler_metrics: dict,
        ep_reward: float,
        ep_collisions: int,
        ep_steps: int,
        term_reason: str = "timeout",
    ) -> RTOSEpisodeRecord:
        """
        Build and store an RTOSEpisodeRecord from the end-of-episode state.

        Parameters
        ──────────
        rtos_snapshot     : RTOSSharedState.snapshot()
        scheduler_metrics : RTOSScheduler.get_metrics()
        """
        ctrl_lats  = rtos_snapshot.get("ep_control_latencies", [])
        perc_dels  = rtos_snapshot.get("ep_perception_delays", [])
        dl_misses  = rtos_snapshot.get("ep_deadline_misses",   0)

        ctrl_mean  = float(np.mean(ctrl_lats))  if ctrl_lats else 0.0
        ctrl_max   = float(np.max(ctrl_lats))   if ctrl_lats else 0.0
        perc_mean  = float(np.mean(perc_dels))  if perc_dels else 0.0
        perc_max   = float(np.max(perc_dels))   if perc_dels else 0.0

        rec = RTOSEpisodeRecord(
            episode               = len(self.records) + 1,
            total_reward          = ep_reward,
            collisions            = ep_collisions,
            deadline_misses       = dl_misses,
            control_latency_mean  = ctrl_mean,
            control_latency_max   = ctrl_max,
            perception_delay_mean = perc_mean,
            perception_delay_max  = perc_max,
            steps                 = ep_steps,
            terminated_reason     = term_reason,
        )
        self.records.append(rec)
        self._all_control_latencies.extend(ctrl_lats)
        self._all_perception_delays.extend(perc_dels)
        return rec

    # ── Plotting ──────────────────────────────────────────────────────────────

    def plot_rtos_metrics(self, out_dir: str = "rl_evaluation_plots") -> None:
        """Generate and save all four RTOS diagnostic plots."""
        os.makedirs(out_dir, exist_ok=True)
        if not self.records:
            return

        eps          = [r.episode        for r in self.records]
        dl_misses    = [r.deadline_misses for r in self.records]
        ctrl_means   = [r.control_latency_mean for r in self.records]
        perc_means   = [r.perception_delay_mean for r in self.records]
        rewards      = [r.total_reward    for r in self.records]

        _DARK = "#0d1117";  _PANEL = "#161b22";  _BLUE = "#58a6ff"
        _GREEN = "#3fb950"; _RED = "#f85149";    _ORANGE = "#d29922"
        _TEXT  = "#c9d1d9"; _GRID = "#21262d"

        def _style(ax, title, xlabel, ylabel):
            ax.set_facecolor(_PANEL)
            ax.set_title(title, color=_TEXT, fontsize=11, fontweight="bold", pad=10)
            ax.set_xlabel(xlabel, color=_TEXT, fontsize=9)
            ax.set_ylabel(ylabel, color=_TEXT, fontsize=9)
            ax.tick_params(colors=_TEXT, labelsize=8)
            for spine in ax.spines.values():
                spine.set_edgecolor(_GRID)
            ax.grid(True, color=_GRID, linewidth=0.6, alpha=0.8)

        # ── Plot 1: Deadline misses per episode ───────────────────────────────
        fig, ax = plt.subplots(figsize=(9, 4))
        fig.patch.set_facecolor(_DARK)
        win = max(1, len(eps) // 10)
        smooth_dl = np.convolve(dl_misses, np.ones(win) / win, "valid")
        ax.bar(eps, dl_misses, color=_RED, alpha=0.5, label="Raw misses")
        ax.plot(eps[len(eps)-len(smooth_dl):], smooth_dl,
                color=_ORANGE, lw=2, label=f"Avg({win})")
        _style(ax, "RTOS Deadline Misses per Episode",
               "Episode", "Deadline Misses")
        ax.legend(facecolor=_PANEL, labelcolor=_TEXT, fontsize=8)
        plt.tight_layout()
        p = os.path.join(out_dir, "rtos_deadline_misses.png")
        plt.savefig(p, dpi=150, facecolor=_DARK)
        plt.close(fig)

        # ── Plot 2: Control latency histogram ─────────────────────────────────
        fig, ax = plt.subplots(figsize=(9, 4))
        fig.patch.set_facecolor(_DARK)
        lats = self._all_control_latencies
        if lats:
            ax.hist(lats, bins=40, color=_BLUE, alpha=0.8, edgecolor=_DARK)
            ax.axvline(np.mean(lats), color=_GREEN, lw=1.5, ls="--",
                       label=f"Mean {np.mean(lats):.1f} ms")
            ax.axvline(np.percentile(lats, 95), color=_RED, lw=1.5, ls="--",
                       label=f"P95  {np.percentile(lats, 95):.1f} ms")
            ax.legend(facecolor=_PANEL, labelcolor=_TEXT, fontsize=8)
        _style(ax, "Control Latency Distribution (All Episodes)",
               "Latency (ms)", "Frequency")
        plt.tight_layout()
        p = os.path.join(out_dir, "rtos_control_latency.png")
        plt.savefig(p, dpi=150, facecolor=_DARK)
        plt.close(fig)

        # ── Plot 3: Perception delay per episode ──────────────────────────────
        fig, ax = plt.subplots(figsize=(9, 4))
        fig.patch.set_facecolor(_DARK)
        ax.plot(eps, perc_means, color=_BLUE, lw=1.5, label="Mean delay")
        ax.fill_between(eps, perc_means, alpha=0.15, color=_BLUE)
        ax.axhline(30,  color=_GREEN,  lw=1, ls="--", alpha=0.7, label="Fresh (<30ms)")
        ax.axhline(100, color=_ORANGE, lw=1, ls="--", alpha=0.7, label="Stale (>100ms)")
        ax.axhline(120, color=_RED,    lw=1, ls="--", alpha=0.7, label="Deadline (120ms)")
        _style(ax, "Perception Delay per Episode (mean ms)",
               "Episode", "Delay (ms)")
        ax.legend(facecolor=_PANEL, labelcolor=_TEXT, fontsize=8)
        plt.tight_layout()
        p = os.path.join(out_dir, "rtos_perception_delay.png")
        plt.savefig(p, dpi=150, facecolor=_DARK)
        plt.close(fig)

        # ── Plot 4: Reward vs Deadline Misses scatter ─────────────────────────
        fig, ax = plt.subplots(figsize=(7, 5))
        fig.patch.set_facecolor(_DARK)
        sc = ax.scatter(dl_misses, rewards,
                        c=eps, cmap="plasma", alpha=0.85, s=40)
        cbar = plt.colorbar(sc, ax=ax)
        cbar.set_label("Episode", color=_TEXT, fontsize=8)
        cbar.ax.yaxis.set_tick_params(color=_TEXT)
        plt.setp(plt.getp(cbar.ax.axes, "yticklabels"), color=_TEXT)
        # Trend line
        if len(dl_misses) > 2 and len(set(dl_misses)) > 1:
            z = np.polyfit(dl_misses, rewards, 1)
            px = np.linspace(min(dl_misses), max(dl_misses), 100)
            ax.plot(px, np.poly1d(z)(px), color=_RED, lw=1.5, ls="--", label="Trend")
            ax.legend(facecolor=_PANEL, labelcolor=_TEXT, fontsize=8)
        _style(ax, "Total Reward vs Deadline Misses",
               "Deadline Misses", "Total Reward")
        plt.tight_layout()
        p = os.path.join(out_dir, "rtos_reward_vs_misses.png")
        plt.savefig(p, dpi=150, facecolor=_DARK)
        plt.close(fig)

        print(f"[RTOS Metrics] 4 plots saved -> {out_dir}/")

    # ── Combined summary plot (9 panels) ──────────────────────────────────────

    def plot_combined(self, out_dir: str = "rl_evaluation_plots") -> None:
        """
        One large figure combining RL learning + RTOS metrics (3×3 grid).
        Suitable for academic reports.
        """
        if not self.records:
            return
        os.makedirs(out_dir, exist_ok=True)

        eps     = [r.episode        for r in self.records]
        rewards = [r.total_reward   for r in self.records]
        cols    = [r.collisions     for r in self.records]
        misses  = [r.deadline_misses for r in self.records]
        ctrl_m  = [r.control_latency_mean  for r in self.records]
        perc_m  = [r.perception_delay_mean for r in self.records]

        _DARK  = "#0d1117"; _PANEL = "#161b22"
        _BLUE  = "#58a6ff"; _GREEN = "#3fb950"
        _RED   = "#f85149"; _ORANGE = "#d29922"
        _TEXT  = "#c9d1d9"; _GRID  = "#21262d"
        _PURP  = "#a371f7"

        fig, axes = plt.subplots(3, 3, figsize=(18, 12))
        fig.patch.set_facecolor(_DARK)
        fig.suptitle("ADAS + RL + RTOS — Full System Evaluation",
                     color=_TEXT, fontsize=15, fontweight="bold", y=0.98)

        def _st(ax, title, xl, yl):
            ax.set_facecolor(_PANEL)
            ax.set_title(title, color=_TEXT, fontsize=9, fontweight="bold")
            ax.set_xlabel(xl, color=_TEXT, fontsize=8)
            ax.set_ylabel(yl, color=_TEXT, fontsize=8)
            ax.tick_params(colors=_TEXT, labelsize=7)
            for sp in ax.spines.values():
                sp.set_edgecolor(_GRID)
            ax.grid(True, color=_GRID, lw=0.5, alpha=0.7)

        win = max(1, len(eps) // 10)

        # Row 0 — RL metrics
        # 0,0: reward
        axes[0,0].plot(eps, rewards, color=_BLUE, lw=0.8, alpha=0.5, label="Raw")
        smooth_r = np.convolve(rewards, np.ones(win)/win, "valid")
        axes[0,0].plot(eps[len(eps)-len(smooth_r):], smooth_r, color=_GREEN, lw=2,
                       label=f"Avg({win})")
        axes[0,0].axhline(0, color=_GRID, ls="--", lw=0.7)
        axes[0,0].legend(facecolor=_PANEL, labelcolor=_TEXT, fontsize=7)
        _st(axes[0,0], "Reward per Episode", "Episode", "Total Reward")

        # 0,1: collisions
        axes[0,1].bar(eps, cols, color=_RED, alpha=0.7)
        smooth_c = np.convolve([float(c) for c in cols], np.ones(win)/win, "valid")
        axes[0,1].plot(eps[len(eps)-len(smooth_c):], smooth_c, color=_ORANGE, lw=2)
        _st(axes[0,1], "Collisions per Episode", "Episode", "Collisions")

        # 0,2: success rate
        success = [(1 if c == 0 else 0) for c in cols]
        roll = np.convolve([float(s) for s in success], np.ones(win)/win, "valid")
        axes[0,2].plot(eps[len(eps)-len(roll):], roll*100, color=_GREEN, lw=1.5)
        axes[0,2].fill_between(eps[len(eps)-len(roll):], roll*100, alpha=0.15, color=_GREEN)
        axes[0,2].set_ylim(0, 105)
        _st(axes[0,2], "Success Rate (%)", "Episode", "% Collision-Free")

        # Row 1 — RTOS metrics
        # 1,0: deadline misses
        axes[1,0].bar(eps, misses, color=_RED, alpha=0.5)
        smooth_dl = np.convolve([float(m) for m in misses], np.ones(win)/win, "valid")
        axes[1,0].plot(eps[len(eps)-len(smooth_dl):], smooth_dl, color=_ORANGE, lw=2)
        _st(axes[1,0], "Deadline Misses per Episode", "Episode", "Misses")

        # 1,1: control latency per episode
        axes[1,1].plot(eps, ctrl_m, color=_PURP, lw=1.5, label="Mean latency")
        axes[1,1].axhline(25, color=_RED, lw=1, ls="--", alpha=0.8, label="Deadline 25ms")
        axes[1,1].legend(facecolor=_PANEL, labelcolor=_TEXT, fontsize=7)
        _st(axes[1,1], "Control Latency (mean ms)", "Episode", "ms")

        # 1,2: perception delay per episode
        axes[1,2].plot(eps, perc_m, color=_BLUE, lw=1.5)
        axes[1,2].axhline(30,  color=_GREEN,  lw=1, ls="--", alpha=0.7, label="Fresh")
        axes[1,2].axhline(120, color=_RED,    lw=1, ls="--", alpha=0.7, label="Deadline")
        axes[1,2].legend(facecolor=_PANEL, labelcolor=_TEXT, fontsize=7)
        _st(axes[1,2], "Perception Delay (mean ms)", "Episode", "ms")

        # Row 2 — Cross-metric analysis
        # 2,0: reward vs misses scatter
        sc = axes[2,0].scatter(misses, rewards, c=eps, cmap="plasma",
                               alpha=0.8, s=25)
        plt.colorbar(sc, ax=axes[2,0]).set_label("Episode",
                     color=_TEXT, fontsize=7)
        _st(axes[2,0], "Reward vs Deadline Misses", "Misses", "Reward")

        # 2,1: control latency histogram
        lats = self._all_control_latencies
        if lats:
            axes[2,1].hist(lats, bins=35, color=_BLUE, alpha=0.8, edgecolor=_DARK)
            axes[2,1].axvline(np.mean(lats), color=_GREEN, lw=1.5, ls="--",
                              label=f"μ={np.mean(lats):.1f}ms")
            axes[2,1].axvline(np.percentile(lats, 95), color=_RED, lw=1.5, ls="--",
                              label=f"P95={np.percentile(lats, 95):.1f}ms")
            axes[2,1].legend(facecolor=_PANEL, labelcolor=_TEXT, fontsize=7)
        _st(axes[2,1], "Control Latency Distribution", "Latency (ms)", "Count")

        # 2,2: cumulative miss rate
        cum_misses = np.cumsum(misses)
        cum_runs   = np.arange(1, len(eps)+1)
        axes[2,2].plot(eps, cum_misses / cum_runs, color=_ORANGE, lw=1.5)
        axes[2,2].set_ylim(bottom=0)
        _st(axes[2,2], "Running Avg Deadline Miss Rate",
            "Episode", "Avg Misses / Episode")

        plt.tight_layout(rect=[0, 0, 1, 0.97])
        p = os.path.join(out_dir, "rtos_combined_evaluation.png")
        plt.savefig(p, dpi=150, facecolor=_DARK)
        plt.close(fig)
        print(f"[RTOS Metrics] Combined plot saved -> {p}")

    # ── CSV export ────────────────────────────────────────────────────────────

    def export_csv(self, out_dir: str = "rl_evaluation_plots") -> None:
        """Export all episode RTOS metrics as a CSV file."""
        if not self.records:
            return
        os.makedirs(out_dir, exist_ok=True)
        path = os.path.join(out_dir, "rtos_metrics.csv")
        fields = [
            "episode", "total_reward", "collisions", "deadline_misses",
            "control_latency_mean_ms", "control_latency_max_ms",
            "perception_delay_mean_ms", "perception_delay_max_ms",
            "steps", "terminated_reason",
        ]
        with open(path, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(fields)
            for r in self.records:
                w.writerow([
                    r.episode, round(r.total_reward, 3), r.collisions,
                    r.deadline_misses,
                    round(r.control_latency_mean, 3), round(r.control_latency_max, 3),
                    round(r.perception_delay_mean, 3), round(r.perception_delay_max, 3),
                    r.steps, r.terminated_reason,
                ])
        print(f"[RTOS Metrics] CSV saved -> {path}")

    # ── Summary ───────────────────────────────────────────────────────────────

    def get_summary(self) -> dict:
        """Return high-level aggregate statistics."""
        if not self.records:
            return {}
        rewards = [r.total_reward    for r in self.records]
        misses  = [r.deadline_misses for r in self.records]
        cols    = [r.collisions      for r in self.records]
        lats    = self._all_control_latencies
        return {
            "episodes":                len(self.records),
            "mean_reward":             round(float(np.mean(rewards)), 2),
            "total_deadline_misses":   sum(misses),
            "avg_misses_per_episode":  round(float(np.mean(misses)), 2),
            "total_collisions":        sum(cols),
            "collision_rate":          round(sum(1 for c in cols if c > 0) / max(1, len(cols)), 3),
            "control_latency_mean_ms": round(float(np.mean(lats)) if lats else 0.0, 2),
            "control_latency_p95_ms":  round(float(np.percentile(lats, 95)) if lats else 0.0, 2),
        }
