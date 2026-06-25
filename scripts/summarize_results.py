"""
summarize_results.py — Aggregate and format validation results for paper

Reads evaluation outputs from NYU v2 and MOT17 runs, and generates:
  - Summary tables for inclusion in paper
  - Comparison tables (geometric vs MiDaS ranking, if available)
  - Markdown and LaTeX-formatted output
"""

import json
import sys
from pathlib import Path
from collections import defaultdict
from typing import Dict, Any

import numpy as np

# ─────────────────────────────────────────────────────────────────────────────

RESULTS_DIR = Path(__file__).parent.parent / "results"

# ─────────────────────────────────────────────────────────────────────────────

class ResultsSummarizer:
    """Aggregate and format validation results."""
    
    def __init__(self):
        self.nyu_results = None
        self.mot_results = None
        self.comparison_results = None  # Optional: depth ranking comparison
    
    def load_nyu_results(self):
        """Load NYU v2 depth evaluation results."""
        nyu_file = RESULTS_DIR / "nyu_v2_depth_metrics.json"
        
        if not nyu_file.exists():
            print(f"[Summarizer] ⚠️  NYU results not found: {nyu_file}")
            return False
        
        try:
            with open(nyu_file, 'r') as f:
                self.nyu_results = json.load(f)
            print(f"[Summarizer] ✅ Loaded NYU results ({len(self.nyu_results)} samples)")
            return True
        except Exception as e:
            print(f"[Summarizer] ❌ Failed to load NYU results: {e}")
            return False
    
    def load_mot_results(self):
        """Load MOT17 motion evaluation results."""
        mot_file = RESULTS_DIR / "mot17_motion_metrics.json"
        
        if not mot_file.exists():
            print(f"[Summarizer] ⚠️  MOT results not found: {mot_file}")
            return False
        
        try:
            with open(mot_file, 'r') as f:
                self.mot_results = json.load(f)
            print(f"[Summarizer] ✅ Loaded MOT results ({self.mot_results['num_frames']} frames)")
            return True
        except Exception as e:
            print(f"[Summarizer] ❌ Failed to load MOT results: {e}")
            return False
    
    def load_comparison_results(self, filepath=None):
        """Load optional depth ranking comparison results."""
        if filepath is None:
            filepath = RESULTS_DIR / "depth_comparison.json"
        
        if not Path(filepath).exists():
            print(f"[Summarizer] ℹ️  Comparison results not found (optional): {filepath}")
            return False
        
        try:
            with open(filepath, 'r') as f:
                self.comparison_results = json.load(f)
            print(f"[Summarizer] ✅ Loaded comparison results")
            return True
        except Exception as e:
            print(f"[Summarizer] ⚠️  Failed to load comparison results: {e}")
            return False
    
    def generate_nyu_table(self):
        """Generate markdown table for NYU v2 results."""
        if not self.nyu_results:
            return ""
        
        lines = [
            "### Table: Depth Estimation Accuracy on NYU Depth v2",
            "",
            "| Metric | Overall | Bright | Planar | Mixed |",
            "|--------|---------|--------|--------|-------|",
        ]
        
        # Categorize results
        by_category = defaultdict(list)
        for r in self.nyu_results:
            cat = r['category']
            by_category[cat].append(r)
        
        # Compute aggregate statistics
        metrics = {
            'rmse': [],
            'mae': [],
            'delta_1': [],
            'delta_2': [],
            'delta_3': [],
            'mae_ft_obj': [],
        }
        cat_metrics = {
            'bright': {k: [] for k in metrics},
            'planar': {k: [] for k in metrics},
            'mixed': {k: [] for k in metrics},
        }
        
        for r in self.nyu_results:
            m = r['metrics']
            metrics['rmse'].append(m['rmse_normalized'])
            metrics['mae'].append(m['mae_normalized'])
            metrics['delta_1'].append(m['delta_1_25'])
            metrics['delta_2'].append(m['delta_2_1_5625'])
            metrics['delta_3'].append(m['delta_3_1_953'])
            if r.get('mean_object_abs_error_ft') is not None:
                metrics['mae_ft_obj'].append(r['mean_object_abs_error_ft'])
            
            cat = r['category']
            cat_metrics[cat]['rmse'].append(m['rmse_normalized'])
            cat_metrics[cat]['mae'].append(m['mae_normalized'])
            cat_metrics[cat]['delta_1'].append(m['delta_1_25'])
            cat_metrics[cat]['delta_2'].append(m['delta_2_1_5625'])
            cat_metrics[cat]['delta_3'].append(m['delta_3_1_953'])
            if r.get('mean_object_abs_error_ft') is not None:
                cat_metrics[cat]['mae_ft_obj'].append(r['mean_object_abs_error_ft'])
        
        # Format rows
        rmse_row = f"RMSE (norm.) | {np.mean(metrics['rmse']):.3f} | " \
                   f"{np.mean(cat_metrics['bright']['rmse']):.3f} | " \
                   f"{np.mean(cat_metrics['planar']['rmse']):.3f} | " \
                   f"{np.mean(cat_metrics['mixed']['rmse']):.3f} |"
        lines.append(rmse_row)
        
        mae_row = f"MAE (norm.)  | {np.mean(metrics['mae']):.3f} | " \
                  f"{np.mean(cat_metrics['bright']['mae']):.3f} | " \
                  f"{np.mean(cat_metrics['planar']['mae']):.3f} | " \
                  f"{np.mean(cat_metrics['mixed']['mae']):.3f} |"
        lines.append(mae_row)
        
        d1_row = f"Δ¹ (1.25×)   | {np.mean(metrics['delta_1']):.1f}% | " \
                 f"{np.mean(cat_metrics['bright']['delta_1']):.1f}% | " \
                 f"{np.mean(cat_metrics['planar']['delta_1']):.1f}% | " \
                 f"{np.mean(cat_metrics['mixed']['delta_1']):.1f}% |"
        lines.append(d1_row)
        
        d2_row = f"Δ² (1.56×)   | {np.mean(metrics['delta_2']):.1f}% | " \
                 f"{np.mean(cat_metrics['bright']['delta_2']):.1f}% | " \
                 f"{np.mean(cat_metrics['planar']['delta_2']):.1f}% | " \
                 f"{np.mean(cat_metrics['mixed']['delta_2']):.1f}% |"
        lines.append(d2_row)
        
        d3_row = f"Δ³ (1.95×)   | {np.mean(metrics['delta_3']):.1f}% | " \
                 f"{np.mean(cat_metrics['bright']['delta_3']):.1f}% | " \
                 f"{np.mean(cat_metrics['planar']['delta_3']):.1f}% | " \
                 f"{np.mean(cat_metrics['mixed']['delta_3']):.1f}% |"
        lines.append(d3_row)

        def _safe_mean(arr):
            return float(np.mean(arr)) if arr else None

        mae_ft_overall = _safe_mean(metrics['mae_ft_obj'])
        mae_ft_bright = _safe_mean(cat_metrics['bright']['mae_ft_obj'])
        mae_ft_planar = _safe_mean(cat_metrics['planar']['mae_ft_obj'])
        mae_ft_mixed = _safe_mean(cat_metrics['mixed']['mae_ft_obj'])

        if mae_ft_overall is not None:
            mae_ft_row = (
                f"MAE (ft, obj) | {mae_ft_overall:.2f} | "
                f"{mae_ft_bright:.2f} | "
                f"{mae_ft_planar:.2f} | "
                f"{mae_ft_mixed:.2f} |"
            )
            lines.append(mae_ft_row)
        
        lines.append("")
        lines.append(f"*Notes: Evaluated on {len(self.nyu_results)} NYU v2 images across three lighting conditions. "
                    "RMSE/MAE are normalized depth values. Δᵏ is % of pixels within 1.25ᵏ ratio of GT.*")
        lines.append("")
        
        return "\n".join(lines)
    
    def generate_mot_table(self):
        """Generate markdown table for MOT17 results."""
        if not self.mot_results:
            return ""
        
        frame_results = self.mot_results['frame_results']
        
        total_tp = sum(r['tp'] for r in frame_results)
        total_fp = sum(r['fp'] for r in frame_results)
        total_fn = sum(r['fn'] for r in frame_results)
        total_gt = sum(r['num_gt'] for r in frame_results)
        
        precision = total_tp / (total_tp + total_fp) if (total_tp + total_fp) > 0 else 0
        recall = total_tp / (total_tp + total_fn) if (total_tp + total_fn) > 0 else 0
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0
        
        # Compute localization error
        all_errors = []
        for r in frame_results:
            for match in r['matches']:
                all_errors.append(match['center_error_px'])
        
        mean_error = np.mean(all_errors) if all_errors else 0
        median_error = np.median(all_errors) if all_errors else 0
        
        lines = [
            "### Table: Detection and Motion Tracking on MOT17",
            "",
            f"| Metric | Value |",
            f"|--------|-------|",
            f"| Sequence | {self.mot_results['sequence']} |",
            f"| Frames Evaluated | {self.mot_results['num_frames']} |",
            f"| Total GT Objects | {total_gt} |",
            f"| True Positives | {total_tp} |",
            f"| False Positives | {total_fp} |",
            f"| False Negatives | {total_fn} |",
            f"| Precision | {precision:.3f} |",
            f"| Recall | {recall:.3f} |",
            f"| F1-Score | {f1:.3f} |",
            f"| Mean Localization Error | {mean_error:.1f} px |",
            f"| Median Localization Error | {median_error:.1f} px |",
            f"| Unique Tracked Objects | {len(self.mot_results['track_summary'])} |",
            "",
            "*Notes: Evaluation uses IoU > 0.5 for detection matching. "
            "Localization error is center point distance in pixels.*",
            "",
        ]
        
        return "\n".join(lines)
    
    def generate_comparison_table(self):
        """Generate depth ranking comparison table (if available)."""
        if not self.comparison_results:
            return ""
        
        # Structure depends on how comparison data was generated
        # This is a placeholder that formats generic comparison results
        
        lines = [
            "### Table: Depth Ranking Comparison (Geometric vs MiDaS-Adjusted)",
            "",
            "| Aspect | Geometric-Only | MiDaS-Adjusted |",
            "|--------|---|---|",
        ]
        
        if 'rank_agreement' in self.comparison_results:
            agreement = self.comparison_results['rank_agreement']
            lines.append(f"| Rank Agreement | N/A | {agreement:.1%} |")
        
        if 'top1_match_rate' in self.comparison_results:
            top1 = self.comparison_results['top1_match_rate']
            lines.append(f"| Top-1 Match Rate | N/A | {top1:.1%} |")
        
        if 'avg_rank_shift' in self.comparison_results:
            shift = self.comparison_results['avg_rank_shift']
            lines.append(f"| Average Rank Shift | 0.0 | {shift:.2f} |")
        
        lines.append("")
        lines.append("*Notes: Comparison table generated from private video data. "
                    "Geometric ranking serves as baseline.*")
        lines.append("")
        
        return "\n".join(lines)
    
    def generate_full_report(self, include_nyu: bool = True, include_mot: bool = True):
        """Generate complete evaluation report."""
        sections = [
            "# Validation Results",
            "",
        ]

        if include_nyu and self.nyu_results:
            sections.extend([
                "## Depth Estimation (NYU v2 Benchmark)",
                "",
                self.generate_nyu_table(),
            ])

        if include_mot and self.mot_results:
            sections.extend([
                "## Detection and Motion Tracking (MOT17 Benchmark)",
                "",
                self.generate_mot_table(),
            ])
        
        if self.comparison_results:
            sections.extend([
                "## Depth Ranking Comparison",
                "",
                self.generate_comparison_table(),
            ])
        
        sections.extend([
            "## Implementation Notes",
            "",
            "### Evaluation Setup",
            "- **Detector**: YOLOv8n + MiDaS Small + Lucas-Kanade Optical Flow",
            "- **GPU**: NVIDIA GPU (CUDA)",
        ])

        if include_nyu and self.nyu_results:
            sections.append("- **NYU v2 Dataset**: Results loaded from nyu_v2_depth_metrics.json")
        if include_mot and self.mot_results:
            sections.append("- **MOT17 Dataset**: Results loaded from mot17_motion_metrics.json")

        sections.extend([
            "",
            "### Key Metrics",
        ])

        if include_nyu and self.nyu_results:
            sections.append("- **Depth Accuracy**: RMSE, MAE on normalized depth maps; Δᵏ thresholds")
        if include_mot and self.mot_results:
            sections.extend([
                "- **Detection**: Precision, Recall, F1 using IoU > 0.5 matching",
                "- **Motion**: Localization error (center point distance), velocity MAE",
            ])

        sections.append("")
        
        return "\n".join(sections)
    
    def save_report(self, filename=None, include_nyu: bool = True, include_mot: bool = True):
        """Save report to file."""
        if filename is None:
            filename = RESULTS_DIR / "validation_report.md"
        
        report = self.generate_full_report(include_nyu=include_nyu, include_mot=include_mot)
        
        Path(filename).parent.mkdir(parents=True, exist_ok=True)
        with open(filename, 'w', encoding='utf-8') as f:
            f.write(report)
        
        print(f"\n[Summarizer] ✅ Report saved: {filename}")
        return str(filename)

# ─────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="Summarize validation results")
    parser.add_argument('--report', type=str, default=None,
                       help='Output report filename')
    parser.add_argument('--comparison', type=str, default=None,
                       help='Optional comparison results JSON file')
    parser.add_argument('--nyu-only', action='store_true',
                       help='Generate report with NYU section only')
    parser.add_argument('--mot-only', action='store_true',
                       help='Generate report with MOT17 section only')
    args = parser.parse_args()

    if args.nyu_only and args.mot_only:
        print("[Summarizer] ❌ Use only one of --nyu-only or --mot-only")
        sys.exit(1)

    include_nyu = not args.mot_only
    include_mot = not args.nyu_only
    
    summarizer = ResultsSummarizer()
    
    # Load requested results
    nyu_ok = summarizer.load_nyu_results() if include_nyu else False
    mot_ok = summarizer.load_mot_results() if include_mot else False
    comp_ok = summarizer.load_comparison_results(args.comparison) if args.comparison else False

    if include_nyu and not nyu_ok:
        print("[Summarizer] ❌ NYU results required but not found")
        sys.exit(1)

    if include_mot and not mot_ok:
        print("[Summarizer] ❌ MOT17 results required but not found")
        sys.exit(1)

    if not include_nyu and not include_mot:
        print("[Summarizer] ❌ Nothing selected to summarize")
        sys.exit(1)
    
    # Generate and save report
    report_path = summarizer.save_report(
        args.report,
        include_nyu=include_nyu,
        include_mot=include_mot,
    )
    
    # Print summary to console
    print("\n" + "="*70)
    print(summarizer.generate_full_report(include_nyu=include_nyu, include_mot=include_mot))
    print("="*70)
