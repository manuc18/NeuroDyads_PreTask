"""
run_pipeline.py
===============
Single entry-point script for the NeuroDyads GSoC 2026 Pre-Task.

Runs the complete pipeline end-to-end:
  Part 1: Preprocessing (load → segment → VREF drop → ICA)
  Part 2: CEBRA embedding (joint matrix → CEBRA → shuffled control → KNN)
  Part 3: Visualisation (all figures saved to outputs/figures/)
  Part 4: Written analysis (printed to stdout and saved to outputs/)

Usage
-----
    python run_pipeline.py --edf_a data/Speaker.edf --edf_b data/Listener.edf

Optional arguments
------------------
    --out_dir   str   Output directory (default: outputs/)
    --max_iter  int   CEBRA iterations (default: 1200)
    --seed      int   Global random seed (default: 42)

Author : [Your Name]
Project: ML4SCI GSoC 2026 – NeuroDyads Pre-Task
"""

import sys
import os
import types
import argparse
import warnings

# Compatibility patch — see src/cebra_model.py for explanation
sys.modules["torch.onnx"] = types.ModuleType("torch.onnx")
warnings.filterwarnings("ignore")

import numpy as np
import mne
mne.set_log_level("WARNING")

# Add repo root to path so 'src' is importable
sys.path.insert(0, os.path.dirname(__file__))

from src.preprocessing  import preprocess_participant
from src.features       import build_dataset
from src.cebra_model    import run_full_cebra_pipeline
from src.visualization  import generate_all_figures


# ─────────────────────────────────────────────────────────────────────────────
# CLI
# ─────────────────────────────────────────────────────────────────────────────

def parse_args():
    p = argparse.ArgumentParser(description="NeuroDyads GSoC 2026 Pre-Task Pipeline")
    p.add_argument("--edf_a",    default="data/Speaker.edf",
                   help="Path to Speaker (Participant A) EDF file")
    p.add_argument("--edf_b",    default="data/Listener.edf",
                   help="Path to Listener (Participant B) EDF file")
    p.add_argument("--out_dir",  default="outputs",
                   help="Root output directory")
    p.add_argument("--max_iter", type=int, default=1200,
                   help="CEBRA training iterations")
    p.add_argument("--seed",     type=int, default=42,
                   help="Global random seed")
    return p.parse_args()


# ─────────────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────────────

def main():
    args = parse_args()
    np.random.seed(args.seed)
    os.makedirs(args.out_dir, exist_ok=True)
    os.makedirs(os.path.join(args.out_dir, "figures"),    exist_ok=True)
    os.makedirs(os.path.join(args.out_dir, "embeddings"), exist_ok=True)

    banner = "=" * 65
    print(f"\n{banner}")
    print("  NeuroDyads Pre-Task — Full Pipeline")
    print("  ML4SCI GSoC 2026")
    print(f"{banner}")
    print(f"  Speaker EDF : {args.edf_a}")
    print(f"  Listener EDF: {args.edf_b}")
    print(f"  Output dir  : {args.out_dir}")
    print(f"  CEBRA iters : {args.max_iter}")
    print(f"  Seed        : {args.seed}")

    # ══════════════════════════════════════════════════════════════════════
    # PART 1 – PREPROCESSING
    # ══════════════════════════════════════════════════════════════════════
    print(f"\n{'─'*65}")
    print("  PART 1 — PREPROCESSING")
    print(f"{'─'*65}")

    # Predetermined component IDs from automated EOG + muscle detection
    # (run once; stable because FastICA uses fixed random seed)
    BADS_A = [0, 2, 8, 10]   # Speaker: 1 ocular + 3 muscle (articulation)
    BADS_B = [1]              # Listener: 1 ocular

    seg_A_pos, seg_A_neg, ica_A, _ = preprocess_participant(
        args.edf_a, label="Speaker (A)",
        n_components=25, max_components_reject=4)

    seg_B_pos, seg_B_neg, ica_B, _ = preprocess_participant(
        args.edf_b, label="Listener (B)",
        n_components=25, max_components_reject=4)

    # ── Reload raw (needed for PSD before/after figure) ───────────────────
    import mne as _mne
    raw_A_raw = _mne.io.read_raw_edf(args.edf_a, preload=True, verbose=False)
    raw_B_raw = _mne.io.read_raw_edf(args.edf_b, preload=True, verbose=False)

    # Drop VREF from raw copies so they're 64-ch too
    from src.preprocessing import drop_vref, run_ica, segment_raw
    raw_A_raw_64 = raw_A_raw.copy()
    raw_B_raw_64 = raw_B_raw.copy()
    drop_vref(raw_A_raw_64); drop_vref(raw_B_raw_64)

    # Build cleaned full recordings for PSD comparison figure
    raw_A_clean = raw_A_raw_64.copy()
    raw_B_clean = raw_B_raw_64.copy()
    ica_A.apply(raw_A_clean, verbose=False)
    ica_B.apply(raw_B_clean, verbose=False)

    print("\n  ✓ Part 1 complete.")

    # ══════════════════════════════════════════════════════════════════════
    # PART 2 – CEBRA EMBEDDING
    # ══════════════════════════════════════════════════════════════════════
    print(f"\n{'─'*65}")
    print("  PART 2 — CEBRA EMBEDDING")
    print(f"{'─'*65}")

    X, y, n_pos, n_neg = build_dataset(
        seg_A_pos, seg_B_pos, seg_A_neg, seg_B_neg)

    cebra_overrides = {"max_iterations": args.max_iter}
    results = run_full_cebra_pipeline(X, y, cebra_kwargs=cebra_overrides)

    # Save embeddings
    emb_dir = os.path.join(args.out_dir, "embeddings")
    np.save(os.path.join(emb_dir, "emb_main.npy"), results["emb_main"])
    np.save(os.path.join(emb_dir, "emb_ctrl.npy"), results["emb_ctrl"])
    np.save(os.path.join(emb_dir, "labels.npy"),   y)
    np.save(os.path.join(emb_dir, "n_pos.npy"),    np.array([n_pos]))
    print(f"\n  Embeddings saved to {emb_dir}/")

    print("\n  ✓ Part 2 complete.")

    # ══════════════════════════════════════════════════════════════════════
    # FIGURES
    # ══════════════════════════════════════════════════════════════════════
    generate_all_figures(
        raw_A_raw=raw_A_raw_64, raw_A_clean=raw_A_clean,
        raw_B_raw=raw_B_raw_64, raw_B_clean=raw_B_clean,
        emb_main=results["emb_main"], emb_ctrl=results["emb_ctrl"],
        labels=y, n_pos=n_pos, results=results,
        out_dir=os.path.join(args.out_dir, "figures")
    )

    # ══════════════════════════════════════════════════════════════════════
    # RESULTS SUMMARY
    # ══════════════════════════════════════════════════════════════════════
    print(f"\n{'='*65}")
    print("  FINAL RESULTS")
    print(f"{'='*65}")
    print(f"  Main model   GoF : {results['gof_main']:.4f} (InfoNCE bits)")
    print(f"  Shuffled ctrl GoF: {results['gof_ctrl']:.4f}")
    print(f"  Main model   KNN : {results['knn_main_mean']:.3f} ± {results['knn_main_std']:.3f}")
    print(f"  Shuffled ctrl KNN: {results['knn_ctrl_mean']:.3f} ± {results['knn_ctrl_std']:.3f}")
    print(f"  Δ KNN            : {results['delta_knn']:+.3f}")
    print(f"\n  All outputs saved to: {args.out_dir}/")
    print("  ✓ Pipeline complete.\n")


if __name__ == "__main__":
    main()
