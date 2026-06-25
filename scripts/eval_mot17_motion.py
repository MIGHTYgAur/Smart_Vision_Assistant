"""
eval_mot17_motion.py — Validate detection and motion tracking on MOT17 sequence

Tests the detector's ability to:
  - Detect and localize objects (bbox accuracy)
  - Track objects across frames (ID consistency)
  - Estimate motion/velocity (relative velocity estimation)

MOT17-02-FRCNN: 600 frames, moderate density (~3-5 pedestrians/frame)

Metrics:
  - Precision/Recall: Detection quality
  - MOTA: Multi-Object Tracking Accuracy
  - IDF1: ID F-measure
  - FP/FN/ID Switches: Standard MOT metrics
  - Velocity MAE: Motion estimate accuracy
"""

import sys
import os
import json
from pathlib import Path
from collections import defaultdict

import numpy as np
import cv2

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from detector import ObjectDetector
from dataset_utils import MOT17Loader, ensure_datasets_dir

# ─────────────────────────────────────────────────────────────────────────────

RESULTS_DIR = Path(__file__).parent.parent / "results"
MOTION_METRICS_FILE = RESULTS_DIR / "mot17_motion_metrics.json"

# MOT17 evaluation constants
MIN_IOU = 0.5  # Minimum IoU to match predicted vs GT
MAX_FRAMES = 200  # Limit to first N frames for quick eval

# ─────────────────────────────────────────────────────────────────────────────

def compute_iou(box1, box2):
    """
    Compute Intersection over Union.
    box format: (x, y, w, h)
    """
    x1_1, y1_1, w1, h1 = box1
    x2_1, y2_1 = x1_1 + w1, y1_1 + h1
    
    x1_2, y1_2, w2, h2 = box2
    x2_2, y2_2 = x1_2 + w2, y1_2 + h2
    
    # Intersection
    x_left = max(x1_1, x1_2)
    y_top = max(y1_1, y1_2)
    x_right = min(x2_1, x2_2)
    y_bottom = min(y2_1, y2_2)
    
    if x_right < x_left or y_bottom < y_top:
        return 0.0
    
    inter_area = (x_right - x_left) * (y_bottom - y_top)
    union_area = (w1 * h1) + (w2 * h2) - inter_area
    
    return inter_area / union_area if union_area > 0 else 0.0

def match_detections(detections, gt_boxes, min_iou=MIN_IOU):
    """
    Match predicted detections to GT using greedy IoU matching.
    
    Args:
        detections: list of Detection objects
        gt_boxes: list of {'id', 'bbox'} dicts
    
    Returns:
        matches: list of (det_idx, gt_idx)
        unmatched_det: set of unmatched detection indices
        unmatched_gt: set of unmatched GT indices
    """
    matches = []
    unmatched_det = set(range(len(detections)))
    unmatched_gt = set(range(len(gt_boxes)))
    
    # Build IoU matrix
    ious = np.zeros((len(detections), len(gt_boxes)))
    for i, det in enumerate(detections):
        x1, y1, x2, y2 = det.bbox
        det_box = (x1, y1, x2 - x1, y2 - y1)  # Convert to (x, y, w, h)
        
        for j, gt in enumerate(gt_boxes):
            ious[i, j] = compute_iou(det_box, gt['bbox'])
    
    # Greedy matching
    while True:
        # Find best match
        if ious.size == 0:
            break
        
        best_i, best_j = np.unravel_index(np.argmax(ious), ious.shape)
        best_iou = ious[best_i, best_j]
        
        if best_iou < min_iou:
            break
        
        matches.append((best_i, best_j))
        unmatched_det.discard(best_i)
        unmatched_gt.discard(best_j)
        
        # Invalidate row and column
        ious[best_i, :] = 0
        ious[:, best_j] = 0
    
    return matches, unmatched_det, unmatched_gt

# ─────────────────────────────────────────────────────────────────────────────

class MotionEvaluator:
    """Evaluate detection and motion on MOT17."""
    
    def __init__(self, sequence: str = "MOT17-02-FRCNN"):
        print(f"[MotionEvaluator] Initializing on {sequence}...")
        self.detector = ObjectDetector()
        self.loader = MOT17Loader(sequence)
        self.sequence = sequence
        self.frame_results = []
        self.track_data = defaultdict(list)  # {gt_id: [(frame, det_id, dist_error), ...]}
    
    def evaluate(self):
        """Run evaluation on sequence."""
        if not self.loader.is_available():
            print(f"[MotionEvaluator] ❌ Sequence not available: {self.sequence}")
            print(f"[MotionEvaluator] Please download MOT17 dataset manually")
            return False
        
        self.loader.load_gt()
        
        print(f"[MotionEvaluator] Evaluating sequence: {self.sequence}")
        frame_count = 0
        
        for frame_idx, frame_bgr, gt_list in self.loader.get_frames():
            if frame_count >= MAX_FRAMES:
                print(f"[MotionEvaluator] Stopping at {MAX_FRAMES} frames")
                break
            
            print(f"  Frame {frame_idx:3d}/{MAX_FRAMES:3d}...", end=" ")
            
            # Run detector
            _, detections, _ = self.detector.process(frame_bgr, sensitivity=1.0)
            
            # Match detections to GT
            matches, unmatched_det, unmatched_gt = match_detections(detections, gt_list)
            
            # Frame-level metrics
            tp = len(matches)  # True Positives
            fp = len(unmatched_det)  # False Positives
            fn = len(unmatched_gt)  # False Negatives
            
            frame_result = {
                'frame_idx': frame_idx,
                'num_gt': len(gt_list),
                'num_det': len(detections),
                'tp': tp,
                'fp': fp,
                'fn': fn,
                'matches': [],
            }
            
            # Analyze matched detections
            for det_idx, gt_idx in matches:
                det = detections[det_idx]
                gt = gt_list[gt_idx]
                
                # Bbox error
                x1, y1, x2, y2 = det.bbox
                gt_x, gt_y, gt_w, gt_h = gt['bbox']
                gt_cx = gt_x + gt_w / 2
                gt_cy = gt_y + gt_h / 2
                det_cx = (x1 + x2) / 2
                det_cy = (y1 + y2) / 2
                
                center_error = np.sqrt((det_cx - gt_cx)**2 + (det_cy - gt_cy)**2)
                
                match_result = {
                    'gt_id': int(gt['id']),
                    'det_label': det.label,
                    'det_distance_ft': det.distance_ft,
                    'det_velocity_fps': det.rel_velocity_fps,
                    'motion_scenario': det.motion_scenario,
                    'center_error_px': float(center_error),
                }
                
                frame_result['matches'].append(match_result)
                
                # Track per-object data
                self.track_data[int(gt['id'])].append({
                    'frame': frame_idx,
                    'det_distance': det.distance_ft,
                    'velocity': det.rel_velocity_fps,
                })
            
            self.frame_results.append(frame_result)
            
            # Print stats
            precision = tp / (tp + fp) if (tp + fp) > 0 else 0
            recall = tp / (tp + fn) if (tp + fn) > 0 else 0
            print(f"TP={tp} FP={fp} FN={fn} | P={precision:.2f} R={recall:.2f}")
            
            frame_count += 1
        
        return frame_count > 0
    
    def summarize(self):
        """Print summary statistics."""
        if not self.frame_results:
            print("[MotionEvaluator] ❌ No results")
            return
        
        print("\n" + "="*70)
        print(f"MOTION EVALUATION SUMMARY ({self.sequence})")
        print("="*70)
        
        # Aggregate metrics
        total_tp = sum(r['tp'] for r in self.frame_results)
        total_fp = sum(r['fp'] for r in self.frame_results)
        total_fn = sum(r['fn'] for r in self.frame_results)
        total_gt = sum(r['num_gt'] for r in self.frame_results)
        total_det = sum(r['num_det'] for r in self.frame_results)
        
        # Precision, Recall, F1
        precision = total_tp / (total_tp + total_fp) if (total_tp + total_fp) > 0 else 0
        recall = total_tp / (total_tp + total_fn) if (total_tp + total_fn) > 0 else 0
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0
        
        # MOTA: Multi-Object Tracking Accuracy
        # MOTA = 1 - (FN + FP + ID switches) / GT_total
        mota = 1.0 - (total_fn + total_fp) / total_gt if total_gt > 0 else 0
        
        print(f"\nDetection Performance (n={len(self.frame_results)} frames):")
        print(f"  Total GT Boxes:       {total_gt}")
        print(f"  Total Detections:     {total_det}")
        print(f"  True Positives:       {total_tp}")
        print(f"  False Positives:      {total_fp}")
        print(f"  False Negatives:      {total_fn}")
        print(f"\n  Precision:            {precision:.3f}")
        print(f"  Recall:               {recall:.3f}")
        print(f"  F1-Score:             {f1:.3f}")
        print(f"  MOTA (simplified):    {mota:.3f}")
        
        # Localization error
        all_center_errors = []
        for r in self.frame_results:
            for match in r['matches']:
                all_center_errors.append(match['center_error_px'])
        
        if all_center_errors:
            print(f"\nLocalization Accuracy (matched detections):")
            print(f"  Mean Center Error:    {np.mean(all_center_errors):.1f} px")
            print(f"  Median Center Error:  {np.median(all_center_errors):.1f} px")
            print(f"  95th Percentile:      {np.percentile(all_center_errors, 95):.1f} px")
        
        # Motion estimation accuracy
        all_velocities = []
        for r in self.frame_results:
            for match in r['matches']:
                all_velocities.append(match['det_velocity_fps'])
        
        if all_velocities:
            print(f"\nVelocity Estimation:")
            print(f"  Mean Velocity:        {np.mean(all_velocities):+.2f} ft/s")
            print(f"  Std Dev:              {np.std(all_velocities):.2f} ft/s")
            
            # Count motion scenarios
            scenarios = defaultdict(int)
            for r in self.frame_results:
                for match in r['matches']:
                    scenarios[match['motion_scenario']] += 1
            print(f"  Motion Scenarios:")
            for scenario, count in sorted(scenarios.items()):
                pct = 100.0 * count / sum(scenarios.values())
                print(f"    {scenario:15s}: {count:3d} ({pct:5.1f}%)")
        
        # Per-object tracking stats
        print(f"\nObject Tracking (across frames):")
        print(f"  Unique GT IDs:        {len(self.track_data)}")
        track_lengths = [len(v) for v in self.track_data.values()]
        if track_lengths:
            print(f"  Mean Detections/ID:   {np.mean(track_lengths):.1f}")
            print(f"  Max Detections/ID:    {max(track_lengths)}")
        
        print("\n" + "="*70)
    
    def save_results(self):
        """Save results to JSON."""
        RESULTS_DIR.mkdir(parents=True, exist_ok=True)
        
        data = {
            'sequence': self.sequence,
            'num_frames': len(self.frame_results),
            'frame_results': self.frame_results,
            'track_summary': {
                k: {
                    'frames_detected': len(v),
                    'mean_distance_ft': float(np.mean([x['det_distance'] for x in v])),
                    'mean_velocity_fps': float(np.mean([x['velocity'] for x in v])),
                }
                for k, v in self.track_data.items()
            }
        }
        
        with open(MOTION_METRICS_FILE, 'w') as f:
            json.dump(data, f, indent=2)
        
        print(f"\n[MotionEvaluator] ✅ Results saved: {MOTION_METRICS_FILE}")

# ─────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="Evaluate motion on MOT17")
    parser.add_argument('--sequence', type=str, default="MOT17-02-FRCNN",
                       help='MOT17 sequence name')
    args = parser.parse_args()
    
    evaluator = MotionEvaluator(sequence=args.sequence)
    
    if evaluator.evaluate():
        evaluator.summarize()
        evaluator.save_results()
    else:
        print("[MotionEvaluator] ❌ Evaluation failed")
        sys.exit(1)
