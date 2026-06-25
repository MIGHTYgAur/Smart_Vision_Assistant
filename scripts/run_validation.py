"""
run_validation.py — Main validation pipeline

Orchestrates:
  1. Dataset download/preparation
  2. NYU v2 depth evaluation
  3. MOT17 motion evaluation
  4. Results aggregation and reporting

Usage:
  python scripts/run_validation.py --all
  python scripts/run_validation.py --nyu-only
  python scripts/run_validation.py --mot-only
"""

import sys
import os
import argparse
import subprocess
from pathlib import Path

NYU_MIN_VALID_SIZE_MB = 200


def _has_nyu_dataset(root: Path) -> bool:
    nyu_path = root / "datasets" / "nyu_depth_v2" / "nyu_depth_v2_labeled.mat"
    if not nyu_path.exists():
        return False
    size_mb = nyu_path.stat().st_size / (1024 * 1024)
    return size_mb >= NYU_MIN_VALID_SIZE_MB


def _has_mot_dataset(root: Path, sequence: str = "MOT17-02-FRCNN") -> bool:
    base = root / "datasets" / "MOT17" / "train" / sequence
    return (base / "img1").exists() and (base / "gt" / "gt.txt").exists()

# ─────────────────────────────────────────────────────────────────────────────

def run_command(cmd, description):
    """Run a command and report status."""
    print(f"\n{'='*70}")
    print(f"[Validation] {description}")
    print(f"{'='*70}")
    print(f"$ {' '.join(cmd)}\n")
    
    result = subprocess.run(cmd, cwd=Path(__file__).parent.parent)
    
    if result.returncode != 0:
        print(f"\n❌ {description} failed")
        return False
    
    print(f"\n✅ {description} completed")
    return True

def main():
    parser = argparse.ArgumentParser(
        description="Run full validation pipeline",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python scripts/run_validation.py --all                    # Run all evaluations
  python scripts/run_validation.py --nyu-only              # Only NYU v2 depth
  python scripts/run_validation.py --mot-only              # Only MOT17 motion
  python scripts/run_validation.py --nyu-only --num-samples 20  # NYU with 20 samples
        """
    )
    
    parser.add_argument('--all', action='store_true',
                       help='Run all evaluations (default)')
    parser.add_argument('--nyu-only', action='store_true',
                       help='Run only NYU v2 depth evaluation')
    parser.add_argument('--mot-only', action='store_true',
                       help='Run only MOT17 motion evaluation')
    parser.add_argument('--no-report', action='store_true',
                       help='Skip final report generation')
    parser.add_argument('--num-samples', type=int, default=100,
                       help='Number of NYU v2 samples (default: 100)')
    parser.add_argument('--focal-length-px', type=float, default=None,
                       help='Optional focal length override (px) forwarded to NYU evaluation')
    parser.add_argument('--random-seed', type=int, default=None,
                       help='Optional random seed forwarded to NYU evaluation for reproducible sampling')
    parser.add_argument('--nyu-output-file', type=str, default=None,
                       help='Optional NYU output JSON path (forwarded to eval_nyu_v2_depth.py)')
    parser.add_argument('--prepare-datasets', action='store_true',
                       help='Try downloading/validating datasets before evaluation')
    
    args = parser.parse_args()
    
    script_dir = Path(__file__).parent
    repo_root = script_dir.parent
    
    # Determine what to run
    run_all = args.all or (not args.nyu_only and not args.mot_only)
    run_nyu = run_all or args.nyu_only
    run_mot = run_all or args.mot_only
    
    print("\n" + "="*70)
    print("VISION ASSISTANT VALIDATION PIPELINE")
    print("="*70)
    print(f"\nConfiguration:")
    print(f"  NYU v2 Evaluation:     {run_nyu}")
    print(f"  MOT17 Evaluation:      {run_mot}")
    print(f"  Generate Report:       {not args.no_report}")
    
    if run_nyu:
        print(f"  NYU Samples:           {args.num_samples}")
        print(f"  NYU Focal Override:    {args.focal_length_px if args.focal_length_px is not None else 'default'}")
        print(f"  NYU Random Seed:       {args.random_seed if args.random_seed is not None else 'none'}")
        print(f"  NYU Output File:       {args.nyu_output_file if args.nyu_output_file else 'results/nyu_v2_depth_metrics.json'}")
    print(f"  Prepare Datasets:      {args.prepare_datasets}")
    
    success = True

    # ─── Optional Dataset Preparation ───────────────────────────────────────
    if args.prepare_datasets:
        if run_nyu:
            cmd = [sys.executable, str(script_dir / "dataset_utils.py"), "--download-nyu"]
            if not run_command(cmd, "NYU v2 Dataset Download"):
                success = False
                print("[Validation] ⚠️  NYU v2 download not completed.")

        if run_mot:
            cmd = [
                sys.executable, str(script_dir / "dataset_utils.py"),
                "--download-mot17", "--sequence", "MOT17-02-FRCNN"
            ]
            if not run_command(cmd, "MOT17 Dataset Setup Check"):
                success = False
                print("[Validation] ⚠️  MOT17 requires manual download; continuing if files already exist.")

    # ─── Dataset Presence Preflight ─────────────────────────────────────────
    if run_nyu and not _has_nyu_dataset(repo_root):
        success = False
        print("\n[Validation] ❌ NYU v2 dataset file missing.")
        print("[Validation] Expected: datasets/nyu_depth_v2/nyu_depth_v2_labeled.mat")
        print("[Validation] Run: python scripts/dataset_utils.py --download-nyu")

    if run_mot and not _has_mot_dataset(repo_root, "MOT17-02-FRCNN"):
        success = False
        print("\n[Validation] ❌ MOT17 sequence missing.")
        print("[Validation] Expected: datasets/MOT17/train/MOT17-02-FRCNN/img1 and gt/gt.txt")
        print("[Validation] Run: python scripts/dataset_utils.py --download-mot17")
        print("[Validation] Then manually place/extract MOT17 files as instructed.")

    if (run_nyu and not _has_nyu_dataset(repo_root)) or (run_mot and not _has_mot_dataset(repo_root, "MOT17-02-FRCNN")):
        print("\n[Validation] Stopping before evaluations because required datasets are missing.")
        sys.exit(1)
    
    # ─── NYU v2 Evaluation ──────────────────────────────────────────────────
    if run_nyu:
        cmd = [
            sys.executable, str(script_dir / "eval_nyu_v2_depth.py"),
            "--num-samples", str(args.num_samples),
        ]
        if args.focal_length_px is not None:
            cmd.extend(["--focal-length-px", str(args.focal_length_px)])
        if args.random_seed is not None:
            cmd.extend(["--random-seed", str(args.random_seed)])
        if args.nyu_output_file:
            cmd.extend(["--output-file", str(args.nyu_output_file)])
        if not run_command(cmd, "NYU v2 Depth Evaluation"):
            success = False
            print("[Validation] ⚠️  NYU v2 evaluation failed, continuing...")
    
    # ─── MOT17 Evaluation ───────────────────────────────────────────────────
    if run_mot:
        cmd = [
            sys.executable, str(script_dir / "eval_mot17_motion.py"),
        ]
        if not run_command(cmd, "MOT17 Motion Evaluation"):
            success = False
            print("[Validation] ⚠️  MOT17 evaluation failed, continuing...")
    
    # ─── Results Summary ────────────────────────────────────────────────────
    if not args.no_report:
        cmd = [
            sys.executable, str(script_dir / "summarize_results.py"),
        ]
        if run_nyu and not run_mot:
            cmd.append("--nyu-only")
        elif run_mot and not run_nyu:
            cmd.append("--mot-only")
        if not run_command(cmd, "Results Summary & Report"):
            success = False
    
    # ─── Final Summary ──────────────────────────────────────────────────────
    print("\n" + "="*70)
    if success:
        print("✅ VALIDATION PIPELINE COMPLETED SUCCESSFULLY")
        print("="*70)
        print("\nOutput files:")
        print(f"  - {Path('results/nyu_v2_depth_metrics.json')}")
        print(f"  - {Path('results/mot17_motion_metrics.json')}")
        print(f"  - {Path('results/validation_report.md')}")
        print("\nRecommendation: Use the generated tables in your paper under")
        print("'Experimental Validation' or 'Benchmarking' section.")
        sys.exit(0)
    else:
        print("❌ VALIDATION PIPELINE COMPLETED WITH ERRORS")
        print("="*70)
        print("\nSome evaluations failed. Check output above for details.")
        sys.exit(1)

if __name__ == "__main__":
    main()
