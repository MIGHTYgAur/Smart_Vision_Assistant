"""
eval_nyu_v2_depth.py — Validate depth estimation accuracy on NYU Depth v2 dataset

Tests the detector's geometric depth estimation against ground-truth depth maps.
Evaluates on 50 images (20 bright, 20 planar, 20 mixed lighting conditions).

Metrics:
  - RMSE: Root mean squared error (feet)
  - MAE: Mean absolute error (feet)
  - Δ1: % of pixels within 1.25x of GT
  - Δ2: % of pixels within 1.25²x of GT
  - Δ3: % of pixels within 1.25³x of GT
"""

import sys
import os
import json
from pathlib import Path

import numpy as np
import cv2

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from detector import ObjectDetector
import detector as detector_module
from dataset_utils import NYUv2Loader, ensure_datasets_dir

# ─────────────────────────────────────────────────────────────────────────────

RESULTS_DIR = Path(__file__).parent.parent / "results"
DEPTH_METRICS_FILE = RESULTS_DIR / "nyu_v2_depth_metrics.json"

# Stratified default split for 100-sample NYU evaluation.
# Note: "upright" in your plan maps to the existing "bright" bucket in this script.
N_BRIGHT = 35
N_PLANAR = 35
N_MIXED = 30
TOTAL_DEFAULT = 100

# ─────────────────────────────────────────────────────────────────────────────

class DepthEvaluator:
    """Evaluate depth estimation on NYU v2."""
    
    def __init__(self, focal_length_px: float | None = None, random_seed: int | None = None):
        if focal_length_px is not None:
            detector_module.FOCAL_LENGTH_PX = float(focal_length_px)
            print(f"[DepthEvaluator] Using focal length override: {detector_module.FOCAL_LENGTH_PX:.1f}px")

        self.random_seed = random_seed
        if random_seed is not None:
            print(f"[DepthEvaluator] Using random seed: {random_seed}")

        print("[DepthEvaluator] Initializing detector...")
        self.detector = ObjectDetector()
        self.results = []
    
    def evaluate_image(self, rgb: np.ndarray, depth_gt: np.ndarray, 
                      idx: int, category: str):
        """
        Evaluate depth on a single image.
        
        Args:
            rgb: (H, W, 3) uint8
            depth_gt: (H, W) float meters (ground truth)
            idx: Image index in dataset
            category: 'bright', 'planar', or 'mixed'
        
        Returns:
            dict with metrics
        """
        h, w = rgb.shape[:2]
        
        # Convert RGB (if needed) to BGR for OpenCV
        if rgb.shape[2] == 3:
            # NYU v2 images are already in correct format
            frame = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR) if np.mean(rgb[:,:,0]) > 100 else rgb
        else:
            frame = rgb
        
        # Run detector (primarily to get MiDaS depth map)
        _, detections, _ = self.detector.process(frame, sensitivity=1.0)
        
        # Get MiDaS depth map
        depth_midas = self.detector._last_depth_map
        
        if depth_midas is None:
            print(f"  ⚠️  Frame {idx}: No MiDaS depth map")
            return None
        
        # Normalize both depths to a comparable scale
        # MiDaS: 0–255 (normalized)
        # GT: 0–10 meters (typical NYU v2 range)
        
        # For geometric distance estimation via YOLO bbox width:
        # We'll measure how well the detector's per-object depth estimates match
        # the GT depth at those bounding boxes.
        
        object_errors = []
        if detections:
            for det in detections:
                x1, y1, x2, y2 = det.bbox
                # Clamp to valid region
                x1, y1 = max(0, x1), max(0, y1)
                x2, y2 = min(w, x2), min(h, y2)
                
                if x2 <= x1 or y2 <= y1:
                    continue
                
                # Extract GT depth in bounding box
                roi_gt = depth_gt[y1:y2, x1:x2]
                roi_midas = depth_midas[y1:y2, x1:x2]
                
                # Use median to avoid outliers
                gt_median = float(np.median(roi_gt))
                midas_median = float(np.median(roi_midas))
                
                # Detector's geometric distance (in feet)
                det_dist_ft = det.distance_ft
                
                # Convert GT depth to feet (assuming 1 meter ≈ 3.28 feet)
                gt_depth_ft = gt_median * 3.28084
                
                # Error
                if gt_depth_ft > 0:
                    abs_error = abs(det_dist_ft - gt_depth_ft)
                    rel_error = abs_error / gt_depth_ft
                    object_errors.append({
                        'det_dist_ft': det_dist_ft,
                        'gt_dist_ft': gt_depth_ft,
                        'abs_error': abs_error,
                        'rel_error': rel_error,
                        'label': det.label,
                    })
        
        # Pixel-level metrics (ignoring detections, full map comparison)
        # Normalize both to same range for comparison
        depth_gt_norm = (depth_gt - depth_gt.min()) / (depth_gt.max() - depth_gt.min() + 1e-6) * 255.0
        
        # RMSE and MAE on normalized scales
        squared_err = (depth_gt_norm - depth_midas) ** 2
        rmse = float(np.sqrt(np.mean(squared_err)))
        mae = float(np.mean(np.abs(depth_gt_norm - depth_midas)))
        
        # Threshold metrics: Δk = % of pixels within 1.25^k ratio
        ratio = depth_midas / (depth_gt_norm + 1e-6)
        delta_1 = float(100.0 * np.mean((ratio < 1.25) & (ratio > 1.0/1.25)))
        delta_2 = float(100.0 * np.mean((ratio < 1.25**2) & (ratio > 1.0/1.25**2)))
        delta_3 = float(100.0 * np.mean((ratio < 1.25**3) & (ratio > 1.0/1.25**3)))
        
        result = {
            'idx': idx,
            'category': category,
            'frame_shape': (h, w),
            'num_detections': len(detections),
            'metrics': {
                'rmse_normalized': rmse,
                'mae_normalized': mae,
                'delta_1_25': delta_1,
                'delta_2_1_5625': delta_2,
                'delta_3_1_953': delta_3,
            },
            'object_errors': object_errors,
            'mean_object_abs_error_ft': float(np.mean([e['abs_error'] for e in object_errors])) if object_errors else None,
            'mean_object_rel_error': float(np.mean([e['rel_error'] for e in object_errors])) if object_errors else None,
        }
        
        return result
    
    def evaluate_dataset(self, num_samples: int = TOTAL_DEFAULT):
        """
        Evaluate on NYU v2 subset.
        
        Args:
            num_samples: Total images.
                If 100, uses fixed split: 35 bright, 35 planar, 30 mixed.
                Otherwise falls back to proportional split.
        """
        print("\n[DepthEvaluator] Loading NYU v2 dataset...")
        loader = NYUv2Loader()
        if not loader.load():
            print("[DepthEvaluator] ❌ NYU v2 dataset not available.")
            print("[DepthEvaluator] Run: python scripts/dataset_utils.py --download-nyu")
            print("[DepthEvaluator] Then verify: python scripts/dataset_utils.py --status")
            return False

        # Use requested fixed split for 100-sample runs.
        # For other counts, retain proportional fallback.
        if num_samples == TOTAL_DEFAULT:
            categories = {
                'bright': N_BRIGHT,
                'planar': N_PLANAR,
                'mixed': N_MIXED,
            }
        else:
            bright_n = int(round(num_samples * 0.4))
            planar_n = int(round(num_samples * 0.4))
            mixed_n = max(0, num_samples - bright_n - planar_n)
            categories = {
                'bright': bright_n,
                'planar': planar_n,
                'mixed': mixed_n,
            }

        if self.random_seed is not None:
            np.random.seed(self.random_seed)

        subset = loader.get_subset(count=num_samples, categories=categories)
        
        if not subset:
            print("[DepthEvaluator] ❌ Failed to load dataset")
            print("[DepthEvaluator] Verify dataset file exists and is readable:")
            print("[DepthEvaluator]   datasets/nyu_depth_v2/nyu_depth_v2_labeled.mat")
            return False
        
        print(f"[DepthEvaluator] Evaluating {len(subset)} images...")
        self.results = []
        
        for i, (rgb, depth_gt, idx, category) in enumerate(subset):
            print(f"  [{i+1}/{len(subset)}] Frame {idx} ({category})...", end=" ")
            result = self.evaluate_image(rgb, depth_gt, idx, category)
            
            if result:
                self.results.append(result)
                rmse = result['metrics']['rmse_normalized']
                n_det = result['num_detections']
                print(f"✓ RMSE={rmse:.2f}, Detections={n_det}")
            else:
                print("✗ Skipped")
        
        return len(self.results) > 0
    
    def summarize(self):
        """Print summary statistics."""
        if not self.results:
            print("[DepthEvaluator] ❌ No results to summarize")
            return
        
        print("\n" + "="*70)
        print("DEPTH EVALUATION SUMMARY (NYU Depth v2)")
        print("="*70)
        
        # Overall metrics
        rmse_vals = [r['metrics']['rmse_normalized'] for r in self.results]
        mae_vals = [r['metrics']['mae_normalized'] for r in self.results]
        delta1_vals = [r['metrics']['delta_1_25'] for r in self.results]
        delta2_vals = [r['metrics']['delta_2_1_5625'] for r in self.results]
        delta3_vals = [r['metrics']['delta_3_1_953'] for r in self.results]
        
        print(f"\nPixel-level Depth Accuracy (n={len(self.results)}):")
        print(f"  RMSE (normalized):    {np.mean(rmse_vals):.3f} ± {np.std(rmse_vals):.3f}")
        print(f"  MAE (normalized):     {np.mean(mae_vals):.3f} ± {np.std(mae_vals):.3f}")
        print(f"  Δ¹ (1.25×):           {np.mean(delta1_vals):.1f}%")
        print(f"  Δ² (1.5625×):         {np.mean(delta2_vals):.1f}%")
        print(f"  Δ³ (1.953×):          {np.mean(delta3_vals):.1f}%")
        
        # By category
        categories = {}
        for r in self.results:
            cat = r['category']
            if cat not in categories:
                categories[cat] = []
            categories[cat].append(r)
        
        print(f"\nBy Lighting Condition:")
        for cat in ['bright', 'planar', 'mixed']:
            if cat not in categories:
                continue
            cat_results = categories[cat]
            cat_rmse = [r['metrics']['rmse_normalized'] for r in cat_results]
            cat_delta1 = [r['metrics']['delta_1_25'] for r in cat_results]
            print(f"  {cat:8s} (n={len(cat_results):2d}): RMSE={np.mean(cat_rmse):.3f}, "
                  f"Δ¹={np.mean(cat_delta1):.1f}%")
        
        # Object-level errors
        all_obj_errors = []
        for r in self.results:
            all_obj_errors.extend(r['object_errors'])
        
        if all_obj_errors:
            obj_abs_errors = [e['abs_error'] for e in all_obj_errors]
            obj_rel_errors = [e['rel_error'] for e in all_obj_errors]
            print(f"\nObject-level Depth Estimates (n={len(all_obj_errors)} detections):")
            print(f"  MAE (absolute):       {np.mean(obj_abs_errors):.2f} ft")
            print(f"  Mean Abs Error:       {np.mean(obj_abs_errors):.2f} ft")
            print(f"  Median Abs Error:     {np.median(obj_abs_errors):.2f} ft")
            print(f"  Mean Rel Error:       {np.mean(obj_rel_errors):.1%}")
            print(f"  Median Rel Error:     {np.median(obj_rel_errors):.1%}")
        
        print("\n" + "="*70)
    
    def save_results(self, output_file: str | None = None):
        """Save results to JSON."""
        RESULTS_DIR.mkdir(parents=True, exist_ok=True)

        output_path = Path(output_file) if output_file else DEPTH_METRICS_FILE
        
        # Serialize for JSON
        serializable = []
        for r in self.results:
            obj_errors_simple = [
                {k: v for k, v in e.items() if isinstance(v, (int, float, str))}
                for e in r['object_errors']
            ]
            serializable.append({
                **r,
                'object_errors': obj_errors_simple,
            })

        def _json_default(obj):
            if isinstance(obj, np.integer):
                return int(obj)
            if isinstance(obj, np.floating):
                return float(obj)
            if isinstance(obj, np.ndarray):
                return obj.tolist()
            raise TypeError(f"Object of type {obj.__class__.__name__} is not JSON serializable")
        
        with open(output_path, 'w', encoding='utf-8') as f:
            json.dump(serializable, f, indent=2, default=_json_default)
        
        print(f"\n[DepthEvaluator] ✅ Results saved: {output_path}")

# ─────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="Evaluate depth on NYU v2")
    parser.add_argument('--num-samples', type=int, default=TOTAL_DEFAULT, help='Number of samples to evaluate')
    parser.add_argument('--focal-length-px', type=float, default=None,
                        help='Override focal length in pixels for geometric distance estimation')
    parser.add_argument('--random-seed', type=int, default=None,
                        help='Optional random seed for reproducible NYU sample selection')
    parser.add_argument('--output-file', type=str, default=None,
                        help='Optional output JSON path (default: results/nyu_v2_depth_metrics.json)')
    args = parser.parse_args()
    
    evaluator = DepthEvaluator(
        focal_length_px=args.focal_length_px,
        random_seed=args.random_seed,
    )
    
    if evaluator.evaluate_dataset(num_samples=args.num_samples):
        evaluator.summarize()
        evaluator.save_results(output_file=args.output_file)
    else:
        print("[DepthEvaluator] ❌ Evaluation failed")
        sys.exit(1)
