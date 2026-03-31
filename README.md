# NeuroDyads Pre-Task — GSoC 2026
### Brain-to-Brain Decoder: Preprocessing, CEBRA Embedding & Interpretation

**ML4SCI | Dr. Evie Malaia (University of Alabama) & Dr. Brendan Ames (University of Southampton)**

---

## Results at a glance

| | Main model | Shuffled control |
|---|---|---|
| **Goodness-of-fit** (InfoNCE bits) | **0.8173** | −0.0000 |
| **KNN balanced accuracy** (k=5, 5-fold CV) | **1.000 ± 0.000** | 0.718 ± 0.003 |
| **Δ KNN** (label-driven signal) | **+0.282** | — |

The main model achieves perfect KNN separation of the two conversational conditions.
The shuffled control achieves 71.8% — the remainder is temporal autocorrelation,
not affect-specific structure. This ΔKNN = 0.282 is the core result to interpret.

---

## Repository structure

```
NeuroDyads_PreTask/
├── README.md                        ← this file
├── requirements.txt                 ← pinned dependencies
├── run_pipeline.py                  ← single entry-point: runs Parts 1–4
│
├── src/
│   ├── preprocessing.py             ← EDF loading, segmentation, VREF drop, ICA
│   ├── features.py                  ← joint T×128 matrix, z-normalisation
│   ├── cebra_model.py               ← CEBRA training, GoF scoring, KNN decoding
│   └── visualization.py             ← all 7 figures
│
├── notebooks/
│   └── NeuroDyads_PreTask_Full.ipynb  ← complete submission notebook (Parts 1–4)
│
├── outputs/
│   ├── figures/                     ← all generated plots (see below)
│   └── embeddings/                  ← saved .npy arrays
│
└── data/
    └── .gitkeep                     ← place EDF files here (not committed)
```

---

## Setup

```bash
git clone https://github.com/[your-username]/NeuroDyads_PreTask
cd NeuroDyads_PreTask

pip install -r requirements.txt

# Place the two EDF files (from the Box link) in the data/ directory:
#   data/Speaker.edf
#   data/Listener.edf

python run_pipeline.py --edf_a data/Speaker.edf --edf_b data/Listener.edf
```

All figures are saved to `outputs/figures/`. The notebook at
`notebooks/NeuroDyads_PreTask_Full.ipynb` is the primary submission artifact
and contains all code, figures, and written analysis inline.

---

## Dataset

- **Source:** EGI HydroCel Geodesic Sensor Net, 64 channels + VREF
- **Sampling rate:** 250 Hz
- **Duration:** ~303 s per participant
- **Participants:** One dyad — Speaker (A) and Listener (B)
- **Markers:** 3 × DIN1 per file
  - DIN1[0]: start of positive-affect conversation
  - DIN1[1]: end of positive-affect conversation
  - DIN1[2]: start of negative-affect conversation
  - EOF: end of recording (end of negative-affect conversation)

---

## Part 1: Preprocessing decisions

Every step is documented with a **data-specific** reason, not just a generic description.

### Segmentation
Crop positive affect: `DIN1[0]` → `DIN1[1]` (0.788–148.561 s = **147.8 s**)  
Crop negative affect: `DIN1[2]` → EOF (148.835–302.996 s = **154.2 s**)

**Why segmentation accuracy matters for CEBRA specifically:**  
The joint input matrix is T×128, where row *t* contains both participants'
EEG at the same instant. CEBRA's contrastive objective treats temporally
adjacent rows as positive pairs. A crop misalignment of even 100 ms (25 samples
at 250 Hz) would mean CEBRA is comparing EEG from different moments for the two
participants, creating a learned artefact: it would find "structure" that is
purely the temporal offset between the two streams.

**Data-specific observation:** The gap between DIN1[1] and DIN1[2] is only
0.274 s (Speaker) and 0.274 s (Listener). This is not a rest period — it is a
single condition-transition trigger recorded with slightly different latencies
by the two independent amplifiers. We crop each participant at *their own*
DIN1 times, guaranteeing exact within-participant alignment.

### VREF removal
`EEG VREF` (channel 65) is removed from all segments.

**Why:** The vertex reference electrode has zero variance by construction.
After z-normalisation (std = 0 → forced to 1), it becomes a constant-valued
column. CEBRA's cosine-similarity contrastive loss treats a constant vector as
maximally dissimilar to all non-constant vectors regardless of their content.
This would create a systematic bias toward the reference column in the embedding.

### ICA artifact removal

| Participant | Components excluded | Criterion |
|---|---|---|
| Speaker (A) | [0] | EOG correlation (frontal proxy, threshold 2.5σ) |
| Speaker (A) | [2, 8, 10] | HF/alpha power ratio > 5 (muscle artifact) |
| Listener (B) | [1] | EOG correlation |

**Data-specific observation:** The Speaker had 3 muscle components vs.
the Listener's 0. This is biologically expected: the speaker role involves
continuous jaw, lip, and facial muscle movement for articulation. These generate
EMG contamination in temporal and inferior frontal channels (EGI electrodes
near masseter and temporalis muscles). The Listener is mostly still.

**PSD validation:** After ICA, the Speaker's power in the gamma band
(30–45 Hz) dropped 3.60 dB and beta (13–30 Hz) dropped 2.82 dB.
The alpha peak (8–13 Hz) dropped only 0.97 dB. This pattern confirms that
ICA removed muscular artefact (flat/rising HF power), not neural oscillations
(1/f spectrum with an alpha peak).

**Why ICA over simple filtering:** A notch filter or high-pass filter would
remove the artifact frequency band from *all* channels equally, including genuine
neural gamma-band activity. ICA removes the artefact *spatially* — only from
the channels where the muscle source contributes — preserving neural gamma power
in channels not contaminated by the muscle component.

---

## Part 2: CEBRA architecture choices

| Parameter | Value | Justification |
|---|---|---|
| `model_architecture` | `offset10-model` | 40 ms receptive field at 250 Hz; captures P1/N200 ERP context |
| `output_dimension` | 3 | Task spec; minimum for 3D geometry analysis |
| `batch_size` | 512 | CPU-stable gradient at this dataset size |
| `temperature` | 1.0 | Default InfoNCE temperature; avoids embedding collapse |
| `learning_rate` | 3e-4 | Standard Adam default for normalised float32 |
| `distance` | `cosine` | Appropriate for per-channel z-normalised data |
| `max_iterations` | 1200 | GoF plateaus at ~800; 1200 provides convergence margin |

### Shuffled control — design rationale

The control randomly permutes the affect labels before training.
It keeps the EEG data and its temporal autocorrelation **intact** — only
the label-neural relationship is destroyed. If the control also produced
high KNN accuracy, it would mean CEBRA found temporal clusters (early vs.
late in the recording), not affect-dependent neural states.

**Result:** GoF drops from 0.8173 → −0.0000.
KNN drops from 1.000 → 0.718.
The ΔKNN = +0.282 is the label-driven signal.

---

## Part 3: Embedding geometry

Four geometric observations from the 3D embedding:

1. **Perfect condition separation** (KNN = 1.000): positive and negative affect
   occupy non-overlapping manifold regions. Each nearest neighbour shares its
   label — the local manifold geometry fully encodes condition identity.

2. **Compact, low-variance clusters**: both conditions have a tight core with
   thin periphery (visible in the KDE density plots). This indicates *recurrent*
   joint neural states — the two participants consistently return to similar
   co-activation patterns within a condition.

3. **Abrupt condition transition** (visible in temporal trajectory plot):
   the embedding trajectory jumps discontinuously at the condition boundary,
   rather than migrating gradually across a continuous surface. This is
   consistent with an abrupt experimental context switch rather than a gradual
   affect shift.

4. **Sparse outliers** in the positive-affect cluster (Dim 1 vs Dim 3 projection):
   a small number of positive-affect samples spill toward the negative-affect
   region. These may correspond to moments of atypical joint neural activity —
   laughter, overlapping speech, or emotional peaks — that temporarily drove the
   dyad's joint EEG state toward the negative-affect manifold.

---

## Part 4: Critical reflection

**The single biggest limitation of this analysis:**

The positive-affect and negative-affect segments are **temporally non-overlapping
by design** (one comes entirely before the other). CEBRA's time-delta conditional
objective naturally clusters temporally adjacent samples together.
Since the two conditions map perfectly onto early vs. late in the recording,
CEBRA may be learning a temporal position embedding — not affect-specific neural
structure.

**Evidence:** the shuffled control achieves KNN = 0.718. This means temporal
clustering alone (no affect labels) separates the conditions at 71.8% accuracy.
Only ΔKNN = 0.282 (28.2 percentage points) can be attributed to the label signal.

**What I would do differently:**

1. **Interleaved block design** — alternate short positive/negative blocks
   so that condition and time-of-recording are not perfectly correlated.
   CEBRA would then have to use the affect label, not temporal position,
   to organise the embedding.

2. **Epoch-shuffled CEBRA** — segment each condition into 5-second epochs,
   shuffle the epoch *order* before building the input matrix, then train.
   This preserves within-epoch neural dynamics but breaks the temporal confound.

3. **Unimodal baselines** — train separate 64-channel CEBRA models per
   participant. Any GoF excess in the joint 128-channel model represents genuine
   inter-brain information that neither participant encodes individually.

4. **Cross-dyad generalisation** (the 2026 NeuroDyads goal) — train on 39 dyads,
   test on the 40th. Embeddings that generalise across dyads cannot reflect
   idiosyncratic recording-session timing.

---

## Generated figures

| Figure | Description |
|---|---|
| `fig1_psd_before_after_ICA.png` | PSD before/after ICA — Speaker(A) **(required)** |
| `fig2_psd_both_participants.png` | Overlay: both participants, before/after |
| `fig3_embedding_3d.png` | 3D CEBRA embedding **(required)** |
| `fig4_2d_projections.png` | 2D projection panels, main + control |
| `fig5_metrics_summary.png` | GoF and KNN bar chart |
| `fig6_temporal_trajectory.png` | Time-coloured trajectory through manifold |
| `fig7_embedding_density.png` | KDE density per condition |

---

## Key references

- Schneider et al. (2023). *Learnable latent embeddings for joint behavioural and neural analysis.* **Nature**. [CEBRA]
- Roca et al. (2023). *Cross-entropy clustering…* **Cell Reports Methods**. [GoF metric]
- Crompton et al. (2025). *Communication differences depend on neurotype mismatch…* **Nature Human Behaviour**.
- NeuroDyads 2025 GSoC pilot: https://github.com/ML4SCI/NeuroDyads

---

*Submitted for ML4SCI GSoC 2026 — NeuroDyads project.*  
*Contact: ml4-sci@cern.ch*
