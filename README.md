# Self-Supervised Temporal Representation Learning for Energy-Efficient sEMG Gesture Decoding

**Status:** Ongoing research project

**Type:** Mini research project, Proof-of-thinking

**Focus:** Edge AI, Neuroengineering, Wearable computing

**Positioning:** Mechanistic study of representation learning under deployment constraints

---

## Overview

Wearable sEMG-based gesture recognition systems often fail in real-world deployment - not because models are insufficiently expressive, but because the **learned representations are brittle** under two structural constraints:

1. **Strong inter-subject variability**, which dominates generalization error
2. **Severely limited per-user labeling budgets**, which make extensive personalization impractical

In resource-constrained wearable systems, increasing model capacity is not a viable solution. Instead, **representation quality under fixed compute budgets** becomes the primary bottleneck.

This project investigates whether **self-supervised pretraining (SSL)** can improve the quality of temporal representations learned by **very small sEMG encoders**, such that:

* downstream classification becomes easier,
* user adaptation becomes more label-efficient, and
* inference cost remains unchanged.

The project is deliberately scoped to **isolate causal effects**, rather than to maximize benchmark performance.

---

## Central Hypothesis

> **H — Central Hypothesis**
> For a fixed tiny encoder architecture and a fixed inference budget, self-supervised pretraining improves
> **(a)** linear separability of sEMG representations and
> **(b)** label-efficient user adaptation,
> **without increasing inference cost**.

### Operationalization (Success Criteria)

* **H1 — Representation Quality**
  A *frozen* SSL-pretrained encoder with a linear probe achieves higher cross-subject performance than a supervised encoder trained from scratch, evaluated under **identical linear probing conditions**.

* **H2 — Adaptation Efficiency**
  SSL-pretrained representations require less calibration data (5–30 s) to reach a fixed target performance compared to supervised representations.

* **H3 — System Validity**
  Encoder parameters, MACs/sec, and batch-1 latency remain identical across supervised and SSL variants.

Negative or neutral outcomes are **explicitly acceptable and informative**.

---

## Scope (Strictly Limited by Design)

### Dataset

* NinaPro DB2
* sEMG only (12 channels, 2 kHz)
* No multimodality, no HD-sEMG

### Gesture Set

* Exercise B (17 gestures)
* Widely used, manageable, and representative

### Signal Processing

* Window length: 200 ms (400 samples)
* Hop size: 10 ms
* Raw signal only (no handcrafted features, no spectral transforms)

### Explicit Exclusions

* DB3, multimodal fusion, or cross-dataset transfer
* Transformers, attention mechanisms, large encoders
* Continual learning or online learning
* Augmentation-heavy pipelines

**Design principle:** clarity > coverage

---

## Evaluation Protocols (Leakage-Proof by Construction)

### A. Cross-Subject Generalization (Primary Protocol)

* Train: N−1 subjects
* Test: 1 held-out subject (LOSO)
* No labeled *or unlabeled* data from the test subject during training

### B. User Adaptation (Label-Efficient Personalization)

* Calibration data: 5 s / 10 s / 30 s
* Adaptation performed **only** on calibration data
* Evaluation on remaining data from the same subject

### Hard Leakage Safeguards (Non-Negotiable)

1. **Split-local normalization**

   * Cross-subject: statistics from training subjects only
   * Adaptation: statistics from calibration data only

2. **Time-block-based splits**

   * Calibration and evaluation data are contiguous time blocks
   * No window-level randomization
   * Transition windows at gesture boundaries discarded

3. **SSL pretraining variants**

   * Primary: pretraining on training subjects only
   * Secondary (upper bound): pretraining on full unlabeled dataset
     *(clearly labeled and separated in reporting)*

---

## Model Architecture (Fixed, Minimal, Auditable)

### Encoder (Study Object)

* Tiny Temporal Convolutional Network (TCN)
* 3–4 convolutional blocks
* Depthwise-separable 1D convolutions
* GroupNorm (batch-size invariant)
* ReLU or GELU activations
* Global average pooling

### Hard Constraints

* < 50 k parameters
* Receptive field ≥ 200 ms
* MACs/sec explicitly computed from window and hop size

### Classifier

* Linear softmax head
* No MLPs, no attention

**Rationale:**
The architecture is intentionally *boring* to prevent confounding effects and to keep the study focused on **representation learning**, not model expressivity.

---

## Self-Supervised Pretraining (Single Controlled Intervention)

**Method:** Masked Signal Modeling (MSM)

### Pretext Task

* Mask 10–20 % contiguous time segments
* Optional full-channel masking (single ablation only)
* Encoder → latent representation
* Lightweight decoder reconstructs masked samples
* Loss: Mean Squared Error (MSE)

### Design Rationale

* Stable on small datasets
* Label-free
* Encourages temporal and inter-channel structure modeling
* Decoder discarded after pretraining

No augmentation zoo. No spectral losses. One primary masking strategy.

---

## Comparison Conditions (Causally Controlled)

### Baseline A — Supervised from Scratch

* Identical encoder + linear head
* End-to-end training with cross-entropy loss

### Baseline B — Compute-Matched Supervised

* Supervised model trained for the **same total number of encoder updates**
  as SSL pretraining + linear probing
* Controls for “extra training time” criticism

### SSL Variant

* SSL pretraining
* Frozen encoder + linear probe

### Representation Fairness Check (Primary for H1)

* Train supervised model end-to-end
* Freeze encoder
* Train a fresh linear probe under the same protocol as SSL

**Invariant:**
The only difference between conditions is the **pretraining signal**.

---

## Metrics & Analyses

### Performance Metrics

* Primary: Balanced Accuracy *or* Macro-F1 (single decision metric)
* One secondary metric reported consistently

### System Metrics (Primary Constraints)

* Parameter count
* MACs/sec (window × hop)
* Batch-1 CPU latency

### Representation Analysis

* Intra- vs inter-subject feature variance
* Before and after adaptation
* Optional UMAP visualizations (illustrative, non-primary)

### Key Figures (Exactly Four)

1. Cross-subject performance: supervised vs SSL (frozen encoders)
2. Accuracy vs calibration time (5 / 10 / 30 s)
3. Accuracy vs MACs/sec
4. Representation variance pre- and post-adaptation

---

## Deployment-Oriented Sanity Check (Builder Bonus)

* Export encoder to ONNX
* Apply INT8 post-training quantization
* Measure batch-1 latency on a fixed CPU target
* Report relative latency and accuracy deltas

**Goal:** demonstrate deployment awareness, not hardware-specific optimization.

---

## Expected Outcomes (Falsifiable, Non-SoTA)

The project is considered successful if:

* SSL improves cross-subject linear separability
* SSL reduces required calibration data
* Inference cost remains unchanged

**Example claim (placeholder):**

> “With 30 s of user calibration, the SSL-pretrained encoder reaches X % of fully supervised performance at identical compute cost.”

Negative results are explicitly documented and analyzed.

---

## Deliverables

### Code

* Reproducible experiment configurations
* Fixed training budgets
* Deterministic seeds
* Explicit efficiency reporting

### Report

1. Problem and system constraints
2. Methods and experimental controls
3. Results
4. Threats to validity and limitations

---

## Why This Project Is Scientifically Solid

* Single, well-motivated intervention
* Compute- and leakage-controlled baselines
* Representation-focused evaluation
* System-aware metrics
* Narrow scope with clear falsifiability
* Negative results still meaningful
