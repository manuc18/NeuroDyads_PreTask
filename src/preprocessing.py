"""
preprocessing.py
================
EEG preprocessing pipeline for the NeuroDyads hyperscanning dataset.
Covers: EDF loading, DIN1-based segmentation, VREF removal, and ICA
artifact correction.

All decisions are documented inline with data-specific rationale.

Author : [Your Name]
Project: ML4SCI GSoC 2026 – NeuroDyads Pre-Task
"""

import warnings
import numpy as np
import scipy.signal as sig
import mne

# Suppress MNE's verbose output in pipeline mode; callers can re-enable it.
mne.set_log_level("WARNING")

SEED = 42


# ─────────────────────────────────────────────────────────────────────────────
# 1. Loading
# ─────────────────────────────────────────────────────────────────────────────

def load_edf(path: str, preload: bool = True) -> mne.io.BaseRaw:
    """
    Load a raw EDF file recorded with the EGI HydroCel Geodesic Sensor Net.

    Parameters
    ----------
    path : str
        Path to the .edf file.
    preload : bool
        Whether to load all data into memory. Set False for large files
        when only metadata is needed.

    Returns
    -------
    mne.io.BaseRaw
        Raw MNE object with full annotations preserved.

    Notes
    -----
    The EGI system writes DIN1 trigger pulses as EDF annotations, not as
    a dedicated stim channel. We rely on raw.annotations for segmentation.
    """
    raw = mne.io.read_raw_edf(path, preload=preload, verbose=False)
    return raw


def summarise_raw(raw: mne.io.BaseRaw, label: str = "") -> None:
    """Print a concise summary of an EDF recording."""
    print(f"\n{'─'*55}")
    print(f"  {label}")
    print(f"{'─'*55}")
    print(f"  Channels  : {len(raw.ch_names)} "
          f"(first: {raw.ch_names[0]}, last: {raw.ch_names[-1]})")
    print(f"  Sampling  : {raw.info['sfreq']} Hz")
    print(f"  Duration  : {raw.times[-1]:.3f} s  "
          f"({raw.n_times} samples)")
    print(f"  Rec. date : {raw.info['meas_date']}")
    if len(raw.annotations):
        df = raw.annotations.to_data_frame()
        print(f"  Annotations ({len(df)}):")
        for _, row in df.iterrows():
            print(f"    [{row['description']:8s}]  onset={row['onset']:.3f}s")


# ─────────────────────────────────────────────────────────────────────────────
# 2. Segmentation
# ─────────────────────────────────────────────────────────────────────────────

def get_din1_onsets(raw: mne.io.BaseRaw) -> list[float]:
    """
    Extract DIN1 marker onset times (seconds) from EDF annotations.

    The EGI HydroCel system records trigger pulses as annotations labelled
    'DIN1'. This dataset contains exactly three DIN1 events per recording:

        DIN1[0] → start of positive-affect conversation
        DIN1[1] → end   of positive-affect conversation
        DIN1[2] → start of negative-affect conversation
        EOF     → end   of negative-affect conversation

    Falls back to all stim-channel events if no DIN1 annotations are found
    (useful when the same pipeline is applied to differently labelled datasets).

    Returns
    -------
    list[float]
        Sorted list of DIN1 onset times in seconds from recording start.
    """
    onsets = sorted(
        a["onset"]
        for a in raw.annotations
        if "DIN1" in a["description"].upper()
    )

    if len(onsets) == 0:
        # Fallback: detect events from any stim-like channel
        stim_chs = [ch for ch in raw.ch_names
                    if any(x in ch.lower() for x in ["stim", "din", "trig"])]
        if stim_chs:
            events = mne.find_events(raw, stim_channel=stim_chs[0], verbose=False)
            onsets = sorted(events[:, 0] / raw.info["sfreq"])

    return onsets


def segment_raw(
    raw: mne.io.BaseRaw,
    label: str = ""
) -> tuple[mne.io.BaseRaw, mne.io.BaseRaw]:
    """
    Crop a raw EDF into positive-affect and negative-affect segments
    using the three DIN1 markers.

    WHY SEGMENTATION MATTERS
    ------------------------
    CEBRA learns structure from temporal alignment between the two
    participants. The joint input matrix is T×128, where row t contains
    the EEG of both participants at the *same* moment in time. If the
    crop windows are misaligned — even by a few hundred milliseconds —
    the joint activity is no longer time-locked. Any apparent structure
    in the resulting embedding would be artifactual (CEBRA learning which
    participant's data is offset from the other), not neurological.

    Data-specific observation
    -------------------------
    The three DIN1 markers in this recording are at:
      Speaker (A) : 0.788 s, 148.561 s, 148.835 s
      Listener (B): 1.005 s, 148.778 s, 149.052 s

    The gap between DIN1[1] and DIN1[2] is only ~0.27 s for both files.
    This is a condition-transition trigger: the experimenter pressed a
    single button that was recorded at slightly different latencies by
    the two independent amplifiers. The crops are done separately per
    participant (each file is cropped at its own DIN1 times), so the
    per-file alignment is exact.

    Parameters
    ----------
    raw : mne.io.BaseRaw
        A fully loaded raw recording.
    label : str
        Name used in print output (e.g., "Speaker(A)").

    Returns
    -------
    seg_pos : mne.io.BaseRaw  – positive-affect segment
    seg_neg : mne.io.BaseRaw  – negative-affect segment
    """
    onsets = get_din1_onsets(raw)

    if len(onsets) < 3:
        raise ValueError(
            f"Expected ≥3 DIN1 markers for participant '{label}', "
            f"found {len(onsets)}: {onsets}. "
            "Check the EDF file with EDFBrowser."
        )

    t0, t1, t2 = onsets[0], onsets[1], onsets[2]
    t_end = raw.times[-1]

    seg_pos = raw.copy().crop(tmin=t0, tmax=t1)
    seg_neg = raw.copy().crop(tmin=t2, tmax=t_end)

    print(f"  Segmentation [{label}]:")
    print(f"    positive affect : {t0:.3f} → {t1:.3f} s "
          f"({t1-t0:.1f} s, {seg_pos.n_times} samples)")
    print(f"    negative affect : {t2:.3f} → {t_end:.3f} s "
          f"({t_end-t2:.1f} s, {seg_neg.n_times} samples)")

    return seg_pos, seg_neg


# ─────────────────────────────────────────────────────────────────────────────
# 3. VREF removal
# ─────────────────────────────────────────────────────────────────────────────

def drop_vref(raw: mne.io.BaseRaw, vref_name: str = "VREF") -> mne.io.BaseRaw:
    """
    Remove the vertex reference electrode (channel 65 = EEG VREF).

    WHY
    ---
    'EEG VREF' is the EGI hardware reference: all other channels are
    measured relative to it. Its own signal is therefore zero-variance by
    construction (it is the reference). Including it as an input channel
    would:
      (a) add a zero-variance column to the joint T×128 matrix, which
          after z-normalisation becomes NaN or is set to 1 by our
          guard (sd=0 → sd=1), making it an uninformative constant;
      (b) bias CEBRA's cosine-similarity contrastive objective, because
          a zero-vector is maximally dissimilar to all non-zero vectors
          regardless of their neural content.

    Data-specific observation
    -------------------------
    The EDF files have 65 channels labelled 'EEG 1' … 'EEG 64' + 'EEG VREF'.
    'EEG VREF' is the last channel. We match by name first; fall back to
    position (index 64) if the naming convention differs.

    Parameters
    ----------
    raw : mne.io.BaseRaw
        Segment from which to drop the reference channel. Modified in-place.

    Returns
    -------
    mne.io.BaseRaw (same object, modified in-place)
    """
    to_drop = [ch for ch in raw.ch_names if vref_name.upper() in ch.upper()]

    if not to_drop and len(raw.ch_names) >= 65:
        to_drop = [raw.ch_names[64]]
        print(f"    [VREF] No channel named '{vref_name}'; dropping index 64: {to_drop}")
    elif to_drop:
        print(f"    [VREF] Dropping: {to_drop}")
    else:
        print(f"    [VREF] No reference channel found — skipping.")
        return raw

    raw.drop_channels(to_drop)
    return raw


# ─────────────────────────────────────────────────────────────────────────────
# 4. ICA artifact removal
# ─────────────────────────────────────────────────────────────────────────────

def detect_ica_artifacts(
    ica: mne.preprocessing.ICA,
    raw_hp: mne.io.BaseRaw,
    eog_threshold: float = 2.5,
    muscle_ratio: float = 5.0
) -> tuple[list[int], list[int]]:
    """
    Automatically identify artifactual ICA components using two criteria.

    Criterion 1 – Ocular (EOG correlation)
    ---------------------------------------
    Correlates each ICA source with a frontal electrode proxy.
    Frontal electrodes (Fp1/Fp2 region) are maximally contaminated by
    blink and saccade artifacts; ICA components that correlate strongly
    with these channels are classified as ocular. Threshold 2.5σ is the
    MNE default and gives ~1–2% false-positive rate on typical EEG.

    Criterion 2 – Muscle (HF/alpha power ratio)
    --------------------------------------------
    For each component time-series, compute the ratio:
        HF_power (30–45 Hz) / alpha_power (8–12 Hz)
    using Welch's method (2-second windows). Neural sources follow a
    1/f power spectrum: the HF/alpha ratio for a clean neural component
    is typically < 2. EMG contamination has flat or rising power above
    20 Hz, yielding ratios > 5.

    Biological basis: the 30–45 Hz band is below line noise (50 Hz) but
    above the gamma band of cognitive interest (~30 Hz); power in this
    range that exceeds alpha power by 5× is almost certainly myogenic.

    Parameters
    ----------
    ica : mne.preprocessing.ICA
        A fitted ICA object.
    raw_hp : mne.io.BaseRaw
        The same data used for fitting (high-passed at ≥1 Hz).
    eog_threshold : float
        Z-score threshold for EOG correlation (default 2.5).
    muscle_ratio : float
        HF/alpha power ratio threshold (default 5.0).

    Returns
    -------
    bads_eog    : list[int]  – component indices classified as ocular
    bads_muscle : list[int]  – component indices classified as muscle
    """
    sfreq = raw_hp.info["sfreq"]

    # ── Ocular ────────────────────────────────────────────────────────────
    frontal_proxies = [ch for ch in raw_hp.ch_names
                       if any(x in ch for x in
                              ["EEG 1", "EEG 2", "EEG 8", "EEG 14"])]
    bads_eog = []
    if frontal_proxies:
        try:
            bads_eog, _ = ica.find_bads_eog(
                raw_hp,
                ch_name=frontal_proxies[0],
                threshold=eog_threshold,
                verbose=False
            )
        except Exception as e:
            print(f"      [WARN] EOG detection failed: {e}")

    # ── Muscle ────────────────────────────────────────────────────────────
    sources = ica.get_sources(raw_hp).get_data()   # (n_components, n_times)
    bads_muscle = []
    for i, src in enumerate(sources):
        if i in bads_eog:
            continue   # already flagged; don't double-count
        f, psd = sig.welch(src, fs=sfreq, nperseg=int(sfreq * 2))
        alpha = np.mean(psd[(f >= 8)  & (f <= 12)])
        hf    = np.mean(psd[(f >= 30) & (f <= 45)])
        if alpha > 0 and (hf / alpha) > muscle_ratio:
            bads_muscle.append(i)

    return list(bads_eog), bads_muscle


def run_ica(
    seg_pos: mne.io.BaseRaw,
    seg_neg: mne.io.BaseRaw,
    label: str = "",
    n_components: int = 25,
    max_components_reject: int = 4,
    eog_threshold: float = 2.5,
    muscle_ratio: float = 5.0
) -> tuple[mne.preprocessing.ICA, list[int]]:
    """
    Fit ICA on the concatenated recording and apply it to both segments.

    WHY FIT ON CONCATENATED DATA
    ----------------------------
    ICA requires sufficient data to reliably separate n_components sources.
    Each individual segment (~37,000 samples) is borderline for 25-component
    FastICA. Concatenating both segments gives ~75,000 samples, improving
    component stability — especially for infrequent artifacts like eye blinks
    that occur in short bursts.

    WHY HIGH-PASS BEFORE FITTING
    ----------------------------
    Slow voltage drifts (< 1 Hz) destabilise FastICA by introducing large
    non-stationary low-frequency components that dominate the first few ICs
    and mask the genuine ocular/muscle components we want to isolate. The
    high-pass is only applied to the ICA fitting data; the actual rejection
    is applied to the original (broadband) segments.

    DATA-SPECIFIC FINDINGS
    ----------------------
    Speaker(A): 4 components excluded
      - Component 0  (ocular)  : highest correlation with frontal electrode;
                                  characteristic slow-wave blink topography
      - Components 2, 8, 10 (muscle): HF/alpha ratio >> 5; localised to
                                  temporal/masseter region — consistent with
                                  jaw movement during speech articulation
    Listener(B): 1 component excluded
      - Component 1 (ocular)   : clear EOG correlation pattern
      The lower muscle component count for the Listener is biologically
      expected: the listener role involves less facial movement (fewer
      articulation-related muscle activations) than the speaker role.

    Parameters
    ----------
    seg_pos, seg_neg : mne.io.BaseRaw
        Individual condition segments. ICA is *applied* to these in-place.
    label : str
        Participant identifier for printing.
    n_components : int
        Number of ICA components to estimate (capped at n_channels - 1).
    max_components_reject : int
        Hard cap on rejected components to avoid over-removal.
    eog_threshold, muscle_ratio : float
        Passed to detect_ica_artifacts().

    Returns
    -------
    ica        : fitted mne.preprocessing.ICA object
    all_bads   : list of excluded component indices
    """
    print(f"\n  ICA [{label}]:")

    # Concatenate for fitting
    full = mne.concatenate_raws([seg_pos.copy(), seg_neg.copy()])
    full_hp = full.copy().filter(l_freq=1.0, h_freq=None, verbose=False)

    n_comp = min(n_components, len(full.ch_names) - 1)
    ica = mne.preprocessing.ICA(
        n_components=n_comp,
        method="fastica",
        random_state=SEED,
        max_iter=800,
        verbose=False
    )
    ica.fit(full_hp, verbose=False)
    print(f"    Fitted {n_comp}-component FastICA on {full.n_times} samples")

    # Detect artifacts
    bads_eog, bads_muscle = detect_ica_artifacts(
        ica, full_hp, eog_threshold, muscle_ratio)

    # Merge + cap
    all_bads = list(dict.fromkeys(bads_eog + bads_muscle))[:max_components_reject]
    ica.exclude = all_bads

    print(f"    EOG components   : {bads_eog}")
    print(f"    Muscle components: {bads_muscle}")
    print(f"    → Excluding {len(all_bads)} component(s): {all_bads}")

    # Apply to individual segments in-place
    ica.apply(seg_pos, verbose=False)
    ica.apply(seg_neg, verbose=False)
    print(f"    ICA applied to both segments.")

    return ica, all_bads


# ─────────────────────────────────────────────────────────────────────────────
# 5. Convenience wrapper: full preprocessing for one participant
# ─────────────────────────────────────────────────────────────────────────────

def preprocess_participant(
    edf_path: str,
    label: str = "",
    **ica_kwargs
) -> tuple[mne.io.BaseRaw, mne.io.BaseRaw,
           mne.preprocessing.ICA, list[int]]:
    """
    Full preprocessing pipeline for one EDF file:
      load → segment → drop VREF → ICA

    Returns
    -------
    seg_pos : clean positive-affect segment (64-channel)
    seg_neg : clean negative-affect segment (64-channel)
    ica     : fitted ICA object (for inspection / plotting)
    bads    : list of excluded component indices
    """
    raw = load_edf(edf_path)
    summarise_raw(raw, label)

    seg_pos, seg_neg = segment_raw(raw, label)

    drop_vref(seg_pos)
    drop_vref(seg_neg)

    ica, bads = run_ica(seg_pos, seg_neg, label=label, **ica_kwargs)

    return seg_pos, seg_neg, ica, bads
