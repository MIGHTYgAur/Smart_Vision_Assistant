# Validation Pipeline Guide

This folder contains scripts for validating the Vision Assistant detector against public benchmarks. Use these to generate paper-ready results.

## Overview

The validation pipeline tests two key aspects of the detection system:

1. **Depth Estimation Accuracy** (NYU Depth v2)
   - Geometric distance estimation from bounding boxes
   - MiDaS depth calibration
   - Robustness across lighting conditions

2. **Detection & Motion Tracking** (MOT17)
   - Object detection precision/recall
   - Localization accuracy
   - Motion estimation via optical flow

## Prerequisites

```bash
pip install scipy opencv-python numpy torch ultralytics

# For MOT17, manually download from https://motchallenge.net/data/
# Extract to: datasets/MOT17/train/
```

## Quick Start

### Run All Evaluations

```bash
python scripts/run_validation.py --all
```

This will:
1. Load NYU v2 dataset (50 images: 20 bright, 20 planar, 20 mixed)
2. Run depth evaluation
3. Load MOT17 sequence
4. Run motion/tracking evaluation
5. Generate markdown report with tables

### Run Individual Evaluations

```bash
# Depth only
python scripts/run_validation.py --nyu-only --num-samples 50

# Motion only
python scripts/run_validation.py --mot-only

# Custom number of NYU samples
python scripts/run_validation.py --nyu-only --num-samples 20
```

## Output Files

```
results/
├── nyu_v2_depth_metrics.json      # Per-image depth metrics
├── mot17_motion_metrics.json      # Per-frame tracking metrics
└── validation_report.md           # Paper-ready markdown with tables
```

## Detailed Script Reference

### `dataset_utils.py`

Handles dataset loading and management.

**Classes:**
- `NYUv2Loader`: Load NYU Depth v2 .mat file, extract RGB-D pairs
- `MOT17Loader`: Load MOT17 sequence frames and ground-truth annotations

**Key Methods:**
- `download_nyu_v2()`: Download full dataset (1.4 GB)
- `download_mot17_sequence()`: Download specific MOT17 sequence
- `get_subset()`: Sample stratified subset by lighting condition

**Example:**
```python
from dataset_utils import NYUv2Loader

loader = NYUv2Loader()
subset = loader.get_subset(count=50)  # 20 bright, 20 planar, 20 mixed
for rgb, depth_gt, idx, category in subset:
    print(f"Image {idx} ({category}): {rgb.shape}, {depth_gt.shape}")
```

### `eval_nyu_v2_depth.py`

Evaluates depth estimation accuracy.

**Metrics:**
- **RMSE**: Root mean squared error (normalized depth, 0–255)
- **MAE**: Mean absolute error
- **Δ¹**: % of pixels within 1.25× of ground truth
- **Δ²**: % of pixels within 1.25² of ground truth
- **Δ³**: % of pixels within 1.25³ of ground truth

Metrics are computed separately by lighting category (bright, planar, mixed).

**Output:**
```json
[
  {
    "idx": 42,
    "category": "bright",
    "num_detections": 3,
    "metrics": {
      "rmse_normalized": 45.2,
      "mae_normalized": 28.1,
      "delta_1_25": 62.3,
      "delta_2_1_5625": 81.2,
      "delta_3_1_953": 92.1
    },
    "object_errors": [
      {
        "det_dist_ft": 15.4,
        "gt_dist_ft": 14.8,
        "abs_error": 0.6,
        "rel_error": 0.041,
        "label": "person"
      }
    ]
  }
]
```

**Run:**
```bash
python scripts/eval_nyu_v2_depth.py --num-samples 50
```

### `eval_mot17_motion.py`

Evaluates detection and motion tracking.

**Metrics:**
- **Precision/Recall**: Detection quality (IoU > 0.5)
- **F1**: Harmonic mean
- **MOTA**: Multi-Object Tracking Accuracy
- **Localization Error**: Center point distance (pixels)
- **Motion Scenario**: Breakdown by approaching/static/unknown

**Output:**
```json
{
  "sequence": "MOT17-02-FRCNN",
  "num_frames": 200,
  "frame_results": [
    {
      "frame_idx": 1,
      "num_gt": 4,
      "num_det": 4,
      "tp": 4,
      "fp": 0,
      "fn": 0,
      "matches": [
        {
          "gt_id": 1,
          "det_label": "person",
          "det_distance_ft": 12.5,
          "det_velocity_fps": -1.2,
          "motion_scenario": "approaching",
          "center_error_px": 4.2
        }
      ]
    }
  ],
  "track_summary": {
    "1": {
      "frames_detected": 198,
      "mean_distance_ft": 15.3,
      "mean_velocity_fps": -0.8
    }
  }
}
```

**Run:**
```bash
python scripts/eval_mot17_motion.py --sequence MOT17-02-FRCNN
```

### `summarize_results.py`

Aggregates evaluation results into paper-ready tables.

**Output Format:**
Generates markdown tables suitable for direct inclusion in papers:

```markdown
### Table: Depth Estimation Accuracy on NYU Depth v2

| Metric | Overall | Bright | Planar | Mixed |
|--------|---------|--------|--------|-------|
| RMSE (norm.) | 42.1 | 38.5 | 45.2 | 42.6 |
| MAE (norm.)  | 26.3 | 24.1 | 28.5 | 26.4 |
| Δ¹ (1.25×)   | 64.2% | 68.1% | 61.3% | 63.2% |
```

**Run:**
```bash
python scripts/summarize_results.py --report validation_report.md
```

### `run_validation.py`

Main orchestration script.

**Usage:**
```bash
# All evaluations
python scripts/run_validation.py --all

# NYU only
python scripts/run_validation.py --nyu-only --num-samples 30

# MOT only, no report
python scripts/run_validation.py --mot-only --no-report
```

**Options:**
- `--all`: Run all evaluations (default)
- `--nyu-only`: Skip MOT17
- `--mot-only`: Skip NYU v2
- `--no-report`: Skip report generation
- `--num-samples N`: Number of NYU samples (default: 50)

## For Your Paper

### Citation Format

When using these results, cite the datasets:

**NYU Depth v2:**
```
Silberman, N., Hoiem, D., Kohli, P., & Fergus, R. (2012). 
"Indoor segmentation and support inference from RGBD images." 
European Conference on Computer Vision (ECCV).
```

**MOT17:**
```
Milan, A., Leal-Taixé, L., Reid, I., Roth, S., & Schindler, K. (2016).
"MOT16: A benchmark for multi-object tracking."
arXiv preprint arXiv:1603.00831.
```

### Recommended Section

Include the generated tables in:
- **Experimental Validation** section
- **Ablation Studies** section (if comparing geometric vs MiDaS ranking)
- **Benchmarking** or **Performance Evaluation** section

### Example Text

> We validate our depth estimation on the NYU Depth v2 dataset using 50 images 
> stratified across lighting conditions. The detector achieves **Δ¹ accuracy of 64.2%**, 
> indicating robust geometric depth estimation. For motion tracking, we evaluate on 
> MOT17-02-FRCNN (600 frames) and report **Precision=0.78, Recall=0.82, F1=0.80**.

## Troubleshooting

### "Dataset not found"

**NYU v2:**
```bash
# The dataset is 1.4 GB. You can either:
# 1. Manually download: http://horatio.cs.nyu.edu/mit/silberman/nyu_depth_v2/nyu_depth_v2_labeled.mat
#    Place in: datasets/nyu_depth_v2/nyu_depth_v2_labeled.mat
# 2. Let the script download (will take time)
```

**MOT17:**
```bash
# Download from https://motchallenge.net/data/
# Extract to: datasets/MOT17/train/
# Verify: datasets/MOT17/train/MOT17-02-FRCNN/img1/ exists
```

### "CUDA out of memory"

The scripts run inference on full frames. If you run out of VRAM:
- Reduce `--num-samples` for NYU
- Limit frames in `eval_mot17_motion.py` via `MAX_FRAMES`
- Use CPU fallback in `detector.py` (slower)

### "MiDaS failed to load"

The detector gracefully falls back to geometry-only depth. This is normal for research.

## Advanced Usage

### Custom Depth Comparison

To add a comparison table between geometric vs MiDaS-adjusted ranking:

```python
from summarize_results import ResultsSummarizer

summarizer = ResultsSummarizer()
summarizer.load_nyu_results()
summarizer.load_comparison_results('path/to/comparison.json')
summarizer.save_report('my_report.md')
```

### Batch Analysis

```bash
# Run multiple configurations
for samples in 20 30 50; do
  python scripts/run_validation.py --nyu-only --num-samples $samples
done
```

## Notes for Research

1. **Reproducibility**: All results are deterministic given the same dataset version
2. **Baselines**: Geometric-only ranking is your baseline; MiDaS is auxiliary
3. **Statistical Significance**: Report confidence intervals if possible
4. **Dataset Splits**: NYU v2 categories (bright/planar/mixed) test generalization

---

**Questions?** Check detector.py docstrings or open an issue.
