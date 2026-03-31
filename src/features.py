"""
features.py
===========
Builds the T×128 joint EEG matrix required by CEBRA from two preprocessed
64-channel segments, and assembles the full labelled dataset.

Author : [Your Name]
Project: ML4SCI GSoC 2026 – NeuroDyads Pre-Task
"""

import numpy as np
import mne


# ─────────────────────────────────────────────────────────────────────────────
# 1. Segment alignment
# ─────────────────────────────────────────────────────────────────────────────

def align_segments(
    seg_A: mne.io.BaseRaw,
    seg_B: mne.io.BaseRaw,
    condition: str = ""
) -> tuple[mne.io.BaseRaw, mne.io.BaseRaw]:
    """
    Truncate the longer segment to match the shorter, sample-for-sample.

    WHY
    ---
    The two EEG amplifiers recorded independently and started/stopped at
    slightly different times. The DIN1 trigger was sent from one device and
    received by both, but propagation delay and clock jitter mean the segments
    will rarely be identical in length.

    Data-specific observation: the negative-affect segments differ by 54
    samples (Speaker=38,541 vs Listener=38,487). We align to the minimum
    WITHOUT zero-padding. Zero-padding would introduce a flat artificial
    period that CEBRA would learn as a distinct neural state (zero input
    after z-normalisation → all-ones vector → a unique manifold point).

    Parameters
    ----------
    seg_A, seg_B : mne.io.BaseRaw
        Two segments from the same conversational condition.
    condition : str
        Label for print output.

    Returns
    -------
    Truncated copies of seg_A and seg_B with identical n_times.
    """
    n_A, n_B = seg_A.n_times, seg_B.n_times
    n_min = min(n_A, n_B)

    if n_A != n_B:
        print(f"  [align-{condition}] A={n_A}, B={n_B} → truncate to {n_min} "
              f"(dropped {abs(n_A - n_B)} samples from "
              f"{'A' if n_A > n_B else 'B'})")

    tmax = (n_min - 1) / seg_A.info["sfreq"]
    return seg_A.copy().crop(0, tmax), seg_B.copy().crop(0, tmax)


# ─────────────────────────────────────────────────────────────────────────────
# 2. Joint T×128 matrix
# ─────────────────────────────────────────────────────────────────────────────

def build_joint_matrix(
    seg_A: mne.io.BaseRaw,
    seg_B: mne.io.BaseRaw,
    condition: str = ""
) -> np.ndarray:
    """
    Concatenate two 64-channel segments into a T×128 joint matrix,
    then z-normalise each channel independently across time.

    Layout
    ------
    Columns  0–63  → Participant A (Speaker)
    Columns 64–127 → Participant B (Listener)

    WHY Z-NORMALISE PER CHANNEL
    ----------------------------
    Electrode impedance varies considerably across scalp locations:
    a frontal electrode over thin skin may span ±50 µV while a parietal
    electrode spans ±20 µV. CEBRA's contrastive loss uses cosine similarity
    in embedding space; if raw voltages are used, high-variance channels
    dominate the loss regardless of their neural relevance to the labelled
    behaviour. Per-channel z-normalisation across time removes scale
    differences while preserving the temporal covariance structure that
    CEBRA is designed to learn.

    WHY NORMALISE ACROSS TIME (not across channels)
    ------------------------------------------------
    We normalise each channel over all T time points. This keeps the
    relative temporal pattern within each channel intact (the 'shape' of
    the time-series is preserved), while making the scale comparable across
    channels. If we normalised across channels at each time point instead,
    we would distort the temporal dynamics — the very structure CEBRA uses.

    Parameters
    ----------
    seg_A, seg_B : mne.io.BaseRaw
        Aligned, preprocessed, 64-channel segments (must have same n_times).
    condition : str
        Label for diagnostics.

    Returns
    -------
    joint_z : np.ndarray, shape (T, 128), dtype float32
        Z-normalised joint EEG matrix ready for CEBRA input.
    """
    assert seg_A.n_times == seg_B.n_times, \
        f"Segment lengths differ: {seg_A.n_times} vs {seg_B.n_times}. " \
        "Call align_segments first."

    data_A = seg_A.get_data()   # (64, T)
    data_B = seg_B.get_data()   # (64, T)

    # Stack along channel axis, then transpose to (T, 128)
    joint = np.concatenate([data_A, data_B], axis=0).T.astype(np.float32)

    # Per-channel z-normalisation
    mu = joint.mean(axis=0, keepdims=True)    # (1, 128)
    sd = joint.std(axis=0,  keepdims=True)    # (1, 128)
    sd[sd == 0] = 1.0                          # guard: zero-variance columns → constant
    joint_z = (joint - mu) / sd

    # Sanity checks
    mean_check = np.abs(joint_z.mean(axis=0)).max()
    std_check  = np.abs(joint_z.std(axis=0) - 1.0).max()

    print(f"  [{condition}] shape={joint_z.shape}  "
          f"max|mean|={mean_check:.2e}  max|std-1|={std_check:.2e}")

    return joint_z


# ─────────────────────────────────────────────────────────────────────────────
# 3. Full dataset assembly
# ─────────────────────────────────────────────────────────────────────────────

def build_dataset(
    seg_A_pos: mne.io.BaseRaw,
    seg_B_pos: mne.io.BaseRaw,
    seg_A_neg: mne.io.BaseRaw,
    seg_B_neg: mne.io.BaseRaw
) -> tuple[np.ndarray, np.ndarray, int, int]:
    """
    Assemble the full T_total × 128 input matrix and integer label array.

    Label scheme
    ------------
    0 → positive-affect conversation  (DIN1[0] → DIN1[1])
    1 → negative-affect conversation  (DIN1[2] → EOF)

    The positive-affect samples come first, followed by negative-affect.
    This ordering matches the temporal structure of the recording.

    Returns
    -------
    X       : np.ndarray (T_total, 128), float32 – joint z-normalised EEG
    y       : np.ndarray (T_total,),     int64   – affect labels
    n_pos   : int – number of positive-affect samples
    n_neg   : int – number of negative-affect samples
    """
    print("\nBuilding joint dataset...")

    # Align lengths within each condition
    seg_A_pos, seg_B_pos = align_segments(seg_A_pos, seg_B_pos, "positive")
    seg_A_neg, seg_B_neg = align_segments(seg_A_neg, seg_B_neg, "negative")

    # Build joint matrices
    joint_pos = build_joint_matrix(seg_A_pos, seg_B_pos, "positive affect")
    joint_neg = build_joint_matrix(seg_A_neg, seg_B_neg, "negative affect")

    # Concatenate conditions
    X = np.concatenate([joint_pos, joint_neg], axis=0)
    n_pos = joint_pos.shape[0]
    n_neg = joint_neg.shape[0]
    y = np.concatenate([
        np.zeros(n_pos, dtype=np.int64),
        np.ones( n_neg, dtype=np.int64)
    ])

    balance = np.mean(y == 0) * 100
    print(f"\n  Full dataset : {X.shape}")
    print(f"  Labels       : {n_pos} × 0 (positive) + {n_neg} × 1 (negative)")
    print(f"  Class balance: {balance:.1f}% / {100-balance:.1f}%")

    return X, y, n_pos, n_neg
