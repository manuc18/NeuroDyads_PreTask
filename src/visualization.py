"""
visualization.py
================
Publication-quality figure generation for the NeuroDyads pre-task.

Figures produced:
  fig1 – PSD before vs after ICA, side-by-side (required deliverable)
  fig2 – PSD overlay: both participants, before/after
  fig3 – 3D CEBRA embeddings: main + time-coloured + shuffled control
  fig4 – 2D projections panel (main and shuffled)
  fig5 – Metrics summary bar chart (GoF + KNN accuracy)
  fig6 – Temporal trajectory through embedding space
  fig7 – KDE density per condition

Author : [Your Name]
Project: ML4SCI GSoC 2026 – NeuroDyads Pre-Task
"""

import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
import mne

mne.set_log_level("WARNING")

# ── Colour palette ────────────────────────────────────────────────────────────
COL_POS  = "#2166AC"    # blue  – positive affect
COL_NEG  = "#D6604D"    # red   – negative affect
COL_CTRL = "#888888"    # grey  – shuffled control
TIME_CM  = "plasma"

BAND_EDGES = {
    "δ (1–4)":   (1, 4,  "#C8D8FF"),
    "θ (4–8)":   (4, 8,  "#C8FFC8"),
    "α (8–13)":  (8, 13, "#FFD0D0"),
    "β (13–30)": (13,30, "#FFE8C0"),
    "γ (30–45)": (30,45, "#EEC8EE"),
}


def _save(fig: plt.Figure, path: str) -> None:
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  [SAVED] {os.path.basename(path)}")


# ─────────────────────────────────────────────────────────────────────────────
# Figure 1 – PSD before vs after ICA  (REQUIRED DELIVERABLE)
# ─────────────────────────────────────────────────────────────────────────────

def fig_psd_before_after(
    raw_before: mne.io.BaseRaw,
    raw_after:  mne.io.BaseRaw,
    label: str = "A",
    out_path: str = "outputs/figures/fig1_psd_before_after_ICA.png"
) -> None:
    """
    Required deliverable: power spectrum before and after ICA for one participant.

    Layout: two panels (before | after) with EEG band shading and
    an overlay of mean ± 0.3 SD across channels.

    Interpretation guidance (documented in notebook Part 1):
    - Expected: gamma/beta reduction (muscle removal)
    - Expected: delta reduction (ocular blink artifact removal)
    - Alpha peak should be minimally affected (not a noise component)
    """
    fig, axes = plt.subplots(1, 2, figsize=(15, 6))
    fig.patch.set_facecolor("#FAFAFA")
    fig.suptitle(
        f"Power Spectral Density: Before vs After ICA — Participant {label}\n"
        "EGI HydroCel 64-ch | 250 Hz | Welch method (n_fft=2048)",
        fontsize=13, fontweight="bold", y=1.01
    )

    psd_kw = dict(fmax=45, n_fft=2048, verbose=False)
    specs  = [
        (raw_before, "Before ICA", "#C0392B", "#FAD7D7"),
        (raw_after,  "After ICA",  "#1A6FA8", "#D0E8FA"),
    ]

    for ax, (raw_obj, title, lc, fc) in zip(axes, specs):
        psd  = raw_obj.compute_psd(**psd_kw)
        f    = psd.freqs
        data = psd.get_data()
        mean_db = 10 * np.log10(np.mean(data, axis=0) + 1e-30)
        std_db  = 10 * np.log10(np.std(data,  axis=0) + 1e-30)

        for bname, (lo, hi, col) in BAND_EDGES.items():
            ax.axvspan(lo, hi, alpha=0.10, color=col)

        ax.plot(f, mean_db, color=lc, lw=2.0, label="Mean PSD (64 ch)")
        ax.fill_between(f,
                         mean_db - np.abs(std_db * 0.3),
                         mean_db + np.abs(std_db * 0.3),
                         alpha=0.20, color=lc, label="±0.3 SD")

        ax.set_xlabel("Frequency (Hz)", fontsize=11)
        ax.set_ylabel("Power (dB re 1 µV²/Hz)" if ax is axes[0] else "", fontsize=11)
        ax.set_xlim(1, 45)
        ax.set_title(title, fontsize=12, fontweight="bold", color=lc)
        ax.grid(True, alpha=0.3, ls="--")
        ax.legend(loc="upper right", fontsize=9, framealpha=0.8)
        ax.tick_params(labelsize=9)

        # Band name labels on x-axis
        for bname, (lo, hi, _) in BAND_EDGES.items():
            bname_short = bname.split("(")[0].strip()
            y_pos = ax.get_ylim()[0] + 0.5 if ax.get_ylim()[0] > -200 else -180
            ax.text((lo + hi) / 2, y_pos, bname_short,
                    ha="center", va="bottom", fontsize=8, color="#555")

    plt.tight_layout()
    _save(fig, out_path)


# ─────────────────────────────────────────────────────────────────────────────
# Figure 2 – PSD overlay: both participants
# ─────────────────────────────────────────────────────────────────────────────

def fig_psd_both_participants(
    raw_A_raw:   mne.io.BaseRaw,
    raw_A_clean: mne.io.BaseRaw,
    raw_B_raw:   mne.io.BaseRaw,
    raw_B_clean: mne.io.BaseRaw,
    out_path: str = "outputs/figures/fig2_psd_both_participants.png"
) -> None:
    """Overlay PSD for Speaker and Listener, before and after ICA."""
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.set_title("PSD After ICA — Speaker (A) vs Listener (B)\n"
                 "Dashed = before ICA; solid = after ICA",
                 fontsize=12, fontweight="bold")

    combos = [
        (raw_A_raw,   "#1A6FA8", "--", 0.40, "Speaker (A) – before ICA"),
        (raw_A_clean, "#1A6FA8", "-",  0.90, "Speaker (A) – after ICA"),
        (raw_B_raw,   "#E07B1A", "--", 0.40, "Listener (B) – before ICA"),
        (raw_B_clean, "#E07B1A", "-",  0.90, "Listener (B) – after ICA"),
    ]

    for raw_obj, col, ls, alpha, lbl in combos:
        psd = raw_obj.compute_psd(fmax=45, n_fft=2048, verbose=False)
        mean_db = 10 * np.log10(np.mean(psd.get_data(), axis=0) + 1e-30)
        ax.plot(psd.freqs, mean_db, color=col, lw=1.8,
                ls=ls, alpha=alpha, label=lbl)

    for _, (lo, hi, col) in BAND_EDGES.items():
        ax.axvspan(lo, hi, alpha=0.07, color=col)

    ax.set_xlabel("Frequency (Hz)", fontsize=11)
    ax.set_ylabel("Mean Power (dB)", fontsize=11)
    ax.set_xlim(1, 45)
    ax.legend(fontsize=9, loc="upper right")
    ax.grid(True, alpha=0.3, ls="--")
    plt.tight_layout()
    _save(fig, out_path)


# ─────────────────────────────────────────────────────────────────────────────
# Figure 3 – 3D CEBRA embeddings (REQUIRED DELIVERABLE)
# ─────────────────────────────────────────────────────────────────────────────

def fig_embedding_3d(
    emb_main:  np.ndarray,
    emb_ctrl:  np.ndarray,
    labels:    np.ndarray,
    gof_main:  float,
    gof_ctrl:  float,
    knn_m_m:   float, knn_m_s: float,
    knn_c_m:   float, knn_c_s: float,
    out_path: str = "outputs/figures/fig3_embedding_3d.png"
) -> None:
    """
    Three-panel 3D figure:
      Left   – main model, coloured by condition
      Centre – main model, coloured by time (reveals temporal trajectory)
      Right  – shuffled control (for visual comparison)
    """
    from mpl_toolkits.mplot3d import Axes3D   # noqa: F401

    fig = plt.figure(figsize=(19, 6))
    fig.suptitle(
        "CEBRA 3D Embedding — Joint EEG (Speaker + Listener, 128 channels)\n"
        f"Main: GoF={gof_main:.4f} | KNN={knn_m_m:.3f}±{knn_m_s:.3f}   "
        f"Control: GoF={gof_ctrl:.4f} | KNN={knn_c_m:.3f}±{knn_c_s:.3f}",
        fontsize=12, fontweight="bold"
    )

    t = np.linspace(0, 1, len(labels))

    # ── Left: condition-coloured ──────────────────────────────────────────
    ax1 = fig.add_subplot(131, projection="3d")
    for cond, col, cname in [(0, COL_POS, "Positive affect (0)"),
                              (1, COL_NEG, "Negative affect (1)")]:
        m = labels == cond
        ax1.scatter(emb_main[m,0], emb_main[m,1], emb_main[m,2],
                    c=col, s=1.5, alpha=0.35, label=cname, rasterized=True)
    ax1.set_title("Coloured by condition", fontsize=10, fontweight="bold")
    ax1.legend(loc="upper left", fontsize=7, markerscale=5)
    for ax in [ax1]:
        ax.set_xlabel("Dim 1", fontsize=8); ax.set_ylabel("Dim 2", fontsize=8)
        ax.set_zlabel("Dim 3", fontsize=8); ax.tick_params(labelsize=6)

    # ── Centre: time-coloured ─────────────────────────────────────────────
    ax2 = fig.add_subplot(132, projection="3d")
    sc = ax2.scatter(emb_main[:,0], emb_main[:,1], emb_main[:,2],
                     c=t, cmap=TIME_CM, s=1.5, alpha=0.35, rasterized=True)
    plt.colorbar(sc, ax=ax2, shrink=0.45, pad=0.1, label="Time →")
    ax2.set_title("Coloured by time\n(reveals temporal trajectory)", fontsize=10, fontweight="bold")
    ax2.set_xlabel("Dim 1", fontsize=8); ax2.set_ylabel("Dim 2", fontsize=8)
    ax2.set_zlabel("Dim 3", fontsize=8); ax2.tick_params(labelsize=6)

    # ── Right: shuffled control ────────────────────────────────────────────
    ax3 = fig.add_subplot(133, projection="3d")
    for cond, col in [(0, COL_POS), (1, COL_NEG)]:
        m = labels == cond
        ax3.scatter(emb_ctrl[m,0], emb_ctrl[m,1], emb_ctrl[m,2],
                    c=col, s=1.5, alpha=0.25, rasterized=True)
    ax3.set_title(f"Shuffled control\nGoF={gof_ctrl:.4f} | KNN={knn_c_m:.3f}",
                  fontsize=10, fontweight="bold", color="#777")
    ax3.set_xlabel("Dim 1", fontsize=8); ax3.set_ylabel("Dim 2", fontsize=8)
    ax3.set_zlabel("Dim 3", fontsize=8); ax3.tick_params(labelsize=6)

    plt.tight_layout()
    _save(fig, out_path)


# ─────────────────────────────────────────────────────────────────────────────
# Figure 4 – 2D projections
# ─────────────────────────────────────────────────────────────────────────────

def fig_projections_2d(
    emb_main: np.ndarray,
    emb_ctrl: np.ndarray,
    labels:   np.ndarray,
    out_path: str = "outputs/figures/fig4_2d_projections.png"
) -> None:
    """Six 2D scatter panels: 3 projection pairs × 2 models."""
    pairs = [(0,1,"Dim 1","Dim 2"), (0,2,"Dim 1","Dim 3"), (1,2,"Dim 2","Dim 3")]

    fig, axes = plt.subplots(2, 3, figsize=(16, 10))
    fig.suptitle("2D Projections of CEBRA Embedding\n"
                 "Top: main model | Bottom: shuffled control",
                 fontsize=12, fontweight="bold")

    for row, (emb, row_label) in enumerate([(emb_main, "Main"), (emb_ctrl, "Shuffled")]):
        for col, (i, j, xi, xj) in enumerate(pairs):
            ax = axes[row][col]
            for cond, cc, cn in [(0, COL_POS, "Positive"), (1, COL_NEG, "Negative")]:
                m = labels == cond
                ax.scatter(emb[m,i], emb[m,j], c=cc, s=0.5,
                           alpha=0.2, label=cn, rasterized=True)
            ax.set_xlabel(xi, fontsize=9); ax.set_ylabel(xj, fontsize=9)
            ax.set_title(f"{row_label}: {xi} vs {xj}", fontsize=9)
            ax.legend(fontsize=7, markerscale=6)
            ax.grid(True, alpha=0.2)
            ax.tick_params(labelsize=7)

    plt.tight_layout()
    _save(fig, out_path)


# ─────────────────────────────────────────────────────────────────────────────
# Figure 5 – Metrics summary
# ─────────────────────────────────────────────────────────────────────────────

def fig_metrics_summary(
    gof_main: float, gof_ctrl: float,
    knn_m_m:  float, knn_m_s:  float,
    knn_c_m:  float, knn_c_s:  float,
    out_path: str = "outputs/figures/fig5_metrics_summary.png"
) -> None:
    """Bar chart comparing GoF and KNN accuracy for main vs control."""
    fig, axes = plt.subplots(1, 2, figsize=(11, 5))
    fig.suptitle("CEBRA Results: Main Model vs Shuffled Control",
                 fontsize=13, fontweight="bold")

    for ax, (metric_name, vals, errs) in zip(axes, [
        ("Goodness-of-fit\n(InfoNCE bits)",
         [gof_main, gof_ctrl], [0, 0]),
        ("KNN Balanced Accuracy\n(k=5, 5-fold CV)",
         [knn_m_m, knn_c_m], [knn_m_s, knn_c_s]),
    ]):
        bars = ax.bar(["Main model", "Shuffled control"], vals,
                       color=[COL_POS, COL_CTRL], width=0.5,
                       yerr=errs, capsize=5, edgecolor="k", linewidth=0.7)
        for bar, v in zip(bars, vals):
            ax.text(bar.get_x() + bar.get_width() / 2,
                    bar.get_height() + max(errs) + 0.01,
                    f"{v:.4f}", ha="center", va="bottom",
                    fontsize=12, fontweight="bold")
        ax.axhline(0,   color="gray", ls="--", lw=0.8, alpha=0.6)
        ax.axhline(0.5, color="red",  ls=":",  lw=1.0, alpha=0.6, label="Chance (0.5)")
        ax.set_title(metric_name, fontsize=11, fontweight="bold")
        ax.set_ylabel("Value", fontsize=10)
        ax.set_ylim(min(-0.05, min(vals) - 0.1), max(vals) * 1.3 + 0.05)
        ax.legend(fontsize=8); ax.grid(True, axis="y", alpha=0.3)
        ax.set_facecolor("#F8F8F8")

    plt.tight_layout()
    _save(fig, out_path)


# ─────────────────────────────────────────────────────────────────────────────
# Figure 6 – Temporal trajectory
# ─────────────────────────────────────────────────────────────────────────────

def fig_temporal_trajectory(
    emb_main: np.ndarray,
    labels:   np.ndarray,
    n_pos:    int,
    out_path: str = "outputs/figures/fig6_temporal_trajectory.png"
) -> None:
    """
    2D projections of the embedding coloured by time, with the
    condition-boundary sample marked as a star.

    This figure is key for Part 3 geometric interpretation:
    it reveals whether the manifold transition between conditions
    is abrupt or gradual.
    """
    pairs = [(0,1,"Dim 1","Dim 2"), (0,2,"Dim 1","Dim 3"), (1,2,"Dim 2","Dim 3")]
    t = np.linspace(0, 1, len(labels))

    fig, axes = plt.subplots(1, 3, figsize=(16, 5))
    fig.suptitle("Temporal Trajectory Through Embedding Space\n"
                 "Colour = time progression; ★ = condition boundary (positive→negative)",
                 fontsize=12, fontweight="bold")

    for ax, (i, j, xi, xj) in zip(axes, pairs):
        sc = ax.scatter(emb_main[:,i], emb_main[:,j],
                         c=t, cmap=TIME_CM, s=0.8, alpha=0.35, rasterized=True)
        # Mark the exact sample where the condition switches
        ax.scatter(emb_main[n_pos, i], emb_main[n_pos, j],
                    c="lime", s=200, zorder=6, marker="*",
                    edgecolors="k", linewidths=0.8, label="Condition switch")
        ax.set_xlabel(xi, fontsize=10); ax.set_ylabel(xj, fontsize=10)
        ax.set_title(f"{xi} vs {xj}", fontsize=10)
        ax.legend(fontsize=8); ax.grid(True, alpha=0.2)
        plt.colorbar(sc, ax=ax, shrink=0.8, label="Time")

    plt.tight_layout()
    _save(fig, out_path)


# ─────────────────────────────────────────────────────────────────────────────
# Figure 7 – KDE density per condition
# ─────────────────────────────────────────────────────────────────────────────

def fig_embedding_density(
    emb_main: np.ndarray,
    labels:   np.ndarray,
    out_path: str = "outputs/figures/fig7_embedding_density.png"
) -> None:
    """
    KDE contour plots overlaid on scatter for each condition.
    Cluster centroids marked with ×.
    Reveals: core density, cluster compactness, overlap region.
    """
    pairs = [(0,1,"Dim 1","Dim 2"), (0,2,"Dim 1","Dim 3"), (1,2,"Dim 2","Dim 3")]

    fig, axes = plt.subplots(1, 3, figsize=(16, 5))
    fig.suptitle("Embedding Density per Condition (KDE)\n"
                 "× marks cluster centroid",
                 fontsize=12, fontweight="bold")

    for ax, (i, j, xi, xj) in zip(axes, pairs):
        for cond, col, cn in [(0, COL_POS, "Positive"), (1, COL_NEG, "Negative")]:
            m = labels == cond
            try:
                sns.kdeplot(x=emb_main[m,i], y=emb_main[m,j],
                             ax=ax, color=col, fill=True, alpha=0.25,
                             levels=5, warn_singular=False, label=cn)
            except Exception:
                ax.scatter(emb_main[m,i], emb_main[m,j],
                            c=col, s=0.5, alpha=0.2, rasterized=True)
            # Centroid
            cx, cy = emb_main[m,i].mean(), emb_main[m,j].mean()
            ax.scatter(cx, cy, c=col, s=250, marker="X",
                        edgecolors="k", linewidths=1.5, zorder=5)

        ax.set_xlabel(xi, fontsize=10); ax.set_ylabel(xj, fontsize=10)
        ax.set_title(f"{xi} vs {xj}", fontsize=10)
        ax.legend(fontsize=8); ax.grid(True, alpha=0.2)

    plt.tight_layout()
    _save(fig, out_path)


# ─────────────────────────────────────────────────────────────────────────────
# Convenience wrapper: generate all figures
# ─────────────────────────────────────────────────────────────────────────────

def generate_all_figures(
    raw_A_raw: mne.io.BaseRaw,
    raw_A_clean: mne.io.BaseRaw,
    raw_B_raw: mne.io.BaseRaw,
    raw_B_clean: mne.io.BaseRaw,
    emb_main: np.ndarray,
    emb_ctrl: np.ndarray,
    labels: np.ndarray,
    n_pos: int,
    results: dict,
    out_dir: str = "outputs/figures"
) -> None:
    """Generate and save all seven figures."""
    os.makedirs(out_dir, exist_ok=True)
    p = lambda name: os.path.join(out_dir, name)

    print("\n[Generating figures...]")
    fig_psd_before_after(raw_A_raw, raw_A_clean, label="A",
                          out_path=p("fig1_psd_before_after_ICA.png"))
    fig_psd_both_participants(raw_A_raw, raw_A_clean, raw_B_raw, raw_B_clean,
                               out_path=p("fig2_psd_both_participants.png"))
    fig_embedding_3d(emb_main, emb_ctrl, labels,
                     results["gof_main"], results["gof_ctrl"],
                     results["knn_main_mean"], results["knn_main_std"],
                     results["knn_ctrl_mean"], results["knn_ctrl_std"],
                     out_path=p("fig3_embedding_3d.png"))
    fig_projections_2d(emb_main, emb_ctrl, labels,
                        out_path=p("fig4_2d_projections.png"))
    fig_metrics_summary(results["gof_main"], results["gof_ctrl"],
                         results["knn_main_mean"], results["knn_main_std"],
                         results["knn_ctrl_mean"], results["knn_ctrl_std"],
                         out_path=p("fig5_metrics_summary.png"))
    fig_temporal_trajectory(emb_main, labels, n_pos,
                             out_path=p("fig6_temporal_trajectory.png"))
    fig_embedding_density(emb_main, labels,
                           out_path=p("fig7_embedding_density.png"))
    print("  ✓ All figures saved.")
