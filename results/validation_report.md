# Validation Results

## Depth Estimation (NYU v2 Benchmark)

### Table: Depth Estimation Accuracy on NYU Depth v2

| Metric | Overall | Bright | Planar | Mixed |
|--------|---------|--------|--------|-------|
RMSE (norm.) | 73.669 | 78.165 | 68.355 | 75.305 |
MAE (norm.)  | 59.533 | 64.365 | 54.450 | 60.036 |
Δ¹ (1.25×)   | 22.0% | 21.9% | 24.1% | 18.0% |
Δ² (1.56×)   | 39.7% | 38.0% | 42.3% | 37.7% |
Δ³ (1.95×)   | 53.1% | 50.6% | 56.1% | 52.1% |
MAE (ft, obj) | 4.29 | 4.57 | 3.88 | 4.71 |

*Notes: Evaluated on 50 NYU v2 images across three lighting conditions. RMSE/MAE are normalized depth values. Δᵏ is % of pixels within 1.25ᵏ ratio of GT.*

## Implementation Notes

### Evaluation Setup
- **Detector**: YOLOv8n + MiDaS Small + Lucas-Kanade Optical Flow
- **GPU**: NVIDIA GPU (CUDA)
- **NYU v2 Dataset**: Results loaded from nyu_v2_depth_metrics.json

### Key Metrics
- **Depth Accuracy**: RMSE, MAE on normalized depth maps; Δᵏ thresholds
