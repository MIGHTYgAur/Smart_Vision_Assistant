"""
dataset_utils.py — Download and manage public datasets for validation
Supports: NYU Depth v2, MOT17
"""

import os
import sys
import urllib.request
import zipfile
import json
import numpy as np
from pathlib import Path
import argparse

# ─────────────────────────────────────────────────────────────────────────────

DATASETS_DIR = Path(__file__).parent.parent / "datasets"
NYU_MIN_VALID_SIZE_MB = 200

NYU_V2_INFO = {
    "name": "NYU Depth Dataset v2",
    "url": "https://cs.nyu.edu/~fergus/datasets/nyu_depth_v2/nyu_depth_v2_labeled.mat",
    "fallback_urls": [
        "http://horatio.cs.nyu.edu/mit/silberman/nyu_depth_v2/nyu_depth_v2_labeled.mat",
        "https://cs.nyu.edu/~fergus/datasets/nyu_depth_v2/nyu_depth_v2_labeled.mat",
    ],
    "size_mb": 1440,
    "description": "Indoor RGB-D images with depth ground truth",
}

MOT17_INFO = {
    "name": "MOT17 Dataset",
    "url": "https://motchallenge.net/data/",
    "size_mb": 2800,
    "description": "Multi-object tracking benchmark with ground truth tracks",
    "sequence": "MOT17-02-FRCNN",  # 600-frame sequence, moderate density
}

# ─────────────────────────────────────────────────────────────────────────────

def ensure_datasets_dir():
    """Create datasets directory if it doesn't exist."""
    DATASETS_DIR.mkdir(parents=True, exist_ok=True)
    return DATASETS_DIR

def download_nyu_v2():
    """
    Download NYU Depth v2 dataset.
    Note: Full dataset is 1.4 GB. For quick validation, we subset to 50 images.
    
    Returns:
        bool: True if successful, False otherwise
    """
    ensure_datasets_dir()
    nyu_dir = DATASETS_DIR / "nyu_depth_v2"
    nyu_dir.mkdir(exist_ok=True)
    
    mat_path = nyu_dir / "nyu_depth_v2_labeled.mat"
    
    if mat_path.exists():
        print(f"[NYU v2] Already downloaded: {mat_path}")
        return True
    
    print(f"[NYU v2] Downloading dataset ({NYU_V2_INFO['size_mb']} MB)...")

    last_error = None
    for url in NYU_V2_INFO.get("fallback_urls", [NYU_V2_INFO["url"]]):
        print(f"[NYU v2] Trying URL: {url}")
        try:
            urllib.request.urlretrieve(
                url,
                mat_path,
                reporthook=_download_progress_hook
            )
            print(f"\n[NYU v2] ✅ Downloaded to {mat_path}")
            return True
        except Exception as e:
            last_error = e
            if mat_path.exists():
                try:
                    mat_path.unlink()
                except OSError:
                    pass
            print(f"\n[NYU v2] ⚠️  Failed with URL: {url}")
            print(f"[NYU v2] Reason: {e}")

    print(f"[NYU v2] ❌ Download failed from all known URLs")
    print(f"[NYU v2] Last error: {last_error}")
    print("[NYU v2] Manual fallback:")
    print(f"  1) Download nyu_depth_v2_labeled.mat from: {NYU_V2_INFO['url']}")
    print(f"  2) Save it at: {mat_path}")
    return False

def download_mot17_sequence(sequence_name: str = "MOT17-02-FRCNN"):
    """
    Download specific MOT17 sequence.
    
    Returns:
        bool: True if successful, False otherwise
    """
    ensure_datasets_dir()
    mot_dir = DATASETS_DIR / "MOT17" / "train"
    mot_dir.mkdir(parents=True, exist_ok=True)
    
    seq_dir = mot_dir / sequence_name
    if (seq_dir / "img1").exists():
        print(f"[MOT17] Already downloaded: {sequence_name}")
        return True
    
    print(f"[MOT17] Downloading {sequence_name}...")
    print(f"[MOT17] Visit {MOT17_INFO['url']} to manually download MOT17 dataset")
    print(f"[MOT17] Extract to: {DATASETS_DIR / 'MOT17'}")
    return False

def _download_progress_hook(block_num, block_size, total_size):
    """Show download progress."""
    downloaded = block_num * block_size
    if total_size > 0:
        percent = min(100.0 * downloaded / total_size, 100.0)
        mb_done = downloaded / (1024 * 1024)
        mb_total = total_size / (1024 * 1024)
        print(f"\r[Download] {mb_done:.1f}/{mb_total:.1f} MB ({percent:.0f}%)", end="")


def dataset_status(sequence_name: str = "MOT17-02-FRCNN"):
    """Print availability status of expected dataset files."""
    ensure_datasets_dir()

    nyu_path = DATASETS_DIR / "nyu_depth_v2" / "nyu_depth_v2_labeled.mat"
    mot_img_dir = DATASETS_DIR / "MOT17" / "train" / sequence_name / "img1"
    mot_gt = DATASETS_DIR / "MOT17" / "train" / sequence_name / "gt" / "gt.txt"

    print("\n=== Dataset Status ===")
    print(f"NYU v2 file: {nyu_path}")
    print(f"  Exists: {nyu_path.exists()}")
    if nyu_path.exists():
        size_mb = nyu_path.stat().st_size / (1024 * 1024)
        print(f"  Size: {size_mb:.1f} MB")
        print(f"  Looks complete: {size_mb >= NYU_MIN_VALID_SIZE_MB}")

    print(f"MOT17 sequence: {sequence_name}")
    print(f"  Images dir exists: {mot_img_dir.exists()}")
    print(f"  GT file exists:    {mot_gt.exists()}")
    if mot_img_dir.exists():
        frame_count = len(list(mot_img_dir.glob("*.jpg")))
        print(f"  Frame count: {frame_count}")

# ─────────────────────────────────────────────────────────────────────────────

class NYUv2Loader:
    """Load NYU Depth v2 data from .mat file."""
    
    def __init__(self):
        self.data = None
        self.images = None
        self.depths = None
        self._loaded = False
    
    def load(self):
        """Load .mat file using scipy."""
        sio = None
        try:
            import scipy.io as sio_module
            sio = sio_module
        except ImportError:
            # v7.3 path can still work via h5py, so don't fail here.
            pass
        
        mat_path = DATASETS_DIR / "nyu_depth_v2" / "nyu_depth_v2_labeled.mat"
        if not mat_path.exists():
            print(f"[NYUv2Loader] ❌ File not found: {mat_path}")
            return False

        size_mb = mat_path.stat().st_size / (1024 * 1024)
        if size_mb < NYU_MIN_VALID_SIZE_MB:
            print(f"[NYUv2Loader] ❌ File appears incomplete ({size_mb:.1f} MB)")
            print("[NYUv2Loader] Re-run download and wait for completion.")
            return False
        
        print(f"[NYUv2Loader] Loading {mat_path}...")
        try:
            if sio is not None:
                try:
                    self.data = sio.loadmat(mat_path)
                    self.images = np.array(self.data['images'])
                    self.depths = np.array(self.data['depths'])
                except NotImplementedError as e:
                    # MATLAB v7.3 files need HDF5 reader (h5py)
                    if "Please use HDF reader for matlab v7.3 files" not in str(e):
                        raise
                    self._load_v73_hdf5(mat_path)
            else:
                self._load_v73_hdf5(mat_path)

            self.images, self.depths = self._normalize_nyu_arrays(self.images, self.depths)
            self._loaded = True
            print(f"[NYUv2Loader] ✅ Loaded {len(self.images)} RGB-D pairs")
            return True
        except Exception as e:
            print(f"[NYUv2Loader] ❌ Load error: {e}")
            return False

    def _load_v73_hdf5(self, mat_path: Path):
        """Load MATLAB v7.3 (.mat HDF5) NYU file with h5py."""
        try:
            import h5py
        except ImportError:
            raise RuntimeError("MATLAB v7.3 file detected. Install h5py: pip install h5py")

        with h5py.File(mat_path, 'r') as f:
            if 'images' not in f or 'depths' not in f:
                raise RuntimeError("NYU file missing required datasets: images/depths")
            self.images = np.array(f['images'])
            self.depths = np.array(f['depths'])

    @staticmethod
    def _normalize_nyu_arrays(images: np.ndarray, depths: np.ndarray):
        """
        Normalize NYU arrays into expected shapes:
          images -> (N, H, W, 3)
          depths -> (N, H, W)
        Handles common scipy/h5py axis layouts.
        """
        # images common layouts:
        #  (N,H,W,3)            -> keep
        #  (H,W,3,N)            -> transpose to (N,H,W,3)
        #  (3,H,W,N)            -> transpose to (N,H,W,3)
        #  (N,3,H,W)            -> transpose to (N,H,W,3)
        if images.ndim != 4:
            raise RuntimeError(f"Unexpected images ndim={images.ndim}, expected 4")

        if images.shape[-1] == 3:
            pass
        elif images.shape[2] == 3:
            images = np.transpose(images, (3, 0, 1, 2))
        elif images.shape[0] == 3:
            images = np.transpose(images, (3, 1, 2, 0))
        elif images.shape[1] == 3:
            images = np.transpose(images, (0, 2, 3, 1))
        else:
            raise RuntimeError(f"Cannot infer image channel axis from shape {images.shape}")

        # depths common layouts:
        #  (N,H,W)   -> keep
        #  (H,W,N)   -> transpose
        if depths.ndim != 3:
            raise RuntimeError(f"Unexpected depths ndim={depths.ndim}, expected 3")

        if depths.shape[0] == images.shape[0]:
            pass
        elif depths.shape[-1] == images.shape[0]:
            depths = np.transpose(depths, (2, 0, 1))
        else:
            # Last attempt for odd layouts where middle axis is sample count
            if depths.shape[1] == images.shape[0]:
                depths = np.transpose(depths, (1, 0, 2))
            else:
                raise RuntimeError(
                    f"Cannot align depths shape {depths.shape} with images count {images.shape[0]}"
                )

        images = images.astype(np.uint8, copy=False)
        depths = depths.astype(np.float32, copy=False)
        return images, depths
    
    def get_subset(self, count: int = 50, categories: dict = None):
        """
        Get stratified subset (bright, planar, mixed).
        
        Args:
            count: Total images to return
            categories: {'bright': 20, 'planar': 20, 'mixed': 10}
        
        Returns:
            List of tuples: [(rgb, depth, idx, category), ...]
        """
        if not self._loaded:
            self.load()
        
        if categories is None:
            categories = {'bright': 20, 'planar': 20, 'mixed': 10}
        
        total = sum(categories.values())
        if total != count:
            print(f"[NYUv2Loader] Warning: categories sum to {total}, not {count}")
        
        # Simple heuristic: brightness ~ mean intensity
        result = []
        n = len(self.images)
        brightness = np.array([
            np.mean(self.images[i]) for i in range(n)
        ])
        
        # Quantiles: bright (top 1/3), dark (bottom 1/3), mixed (middle)
        q33, q67 = np.percentile(brightness, [33, 67])
        
        bright_idx = np.where(brightness > q67)[0]
        dark_idx = np.where(brightness < q33)[0]
        mixed_idx = np.where((brightness >= q33) & (brightness <= q67))[0]
        
        # Sample from each category
        cat_samples = {
            'bright': np.random.choice(bright_idx, size=min(categories['bright'], len(bright_idx)), replace=False),
            'planar': np.random.choice(dark_idx, size=min(categories['planar'], len(dark_idx)), replace=False),
            'mixed': np.random.choice(mixed_idx, size=min(categories['mixed'], len(mixed_idx)), replace=False),
        }
        
        for cat, indices in cat_samples.items():
            for idx in indices:
                rgb = self.images[idx]  # (480, 640, 3) uint8
                depth = self.depths[idx]  # (480, 640) float meters
                result.append((rgb, depth, idx, cat))
        
        return result

# ─────────────────────────────────────────────────────────────────────────────

class MOT17Loader:
    """Load MOT17 sequence frames and ground-truth annotations."""
    
    def __init__(self, sequence_name: str = "MOT17-02-FRCNN"):
        self.sequence_name = sequence_name
        self.seq_dir = DATASETS_DIR / "MOT17" / "train" / sequence_name
        self.img_dir = self.seq_dir / "img1"
        self.gt_path = self.seq_dir / "gt" / "gt.txt"
        self._gt_data = None
    
    def is_available(self) -> bool:
        """Check if sequence is available locally."""
        return self.img_dir.exists() and self.gt_path.exists()
    
    def load_gt(self):
        """
        Load ground truth from MOT17 format.
        Format: <frame>, <id>, <x>, <y>, <w>, <h>, <conf>, <class>, <vis>
        
        Returns:
            dict: {frame_id: [{'id', 'bbox', 'conf'}, ...]}
        """
        if not self.gt_path.exists():
            print(f"[MOT17] ❌ GT file not found: {self.gt_path}")
            return {}
        
        gt_dict = {}
        with open(self.gt_path, 'r') as f:
            for line in f:
                parts = line.strip().split(',')
                frame_id = int(parts[0])
                track_id = int(parts[1])
                x, y, w, h = map(float, parts[2:6])
                conf = float(parts[6])
                
                if conf >= 0:  # Filter out ignored detections
                    if frame_id not in gt_dict:
                        gt_dict[frame_id] = []
                    gt_dict[frame_id].append({
                        'id': track_id,
                        'bbox': (x, y, w, h),  # (x, y, width, height)
                        'conf': conf,
                    })
        
        print(f"[MOT17] ✅ Loaded GT for {len(gt_dict)} frames")
        self._gt_data = gt_dict
        return gt_dict
    
    def get_frames(self, start: int = 1, end: int = None):
        """
        Generator yielding frames and their ground truth.
        
        Yields:
            (frame_idx, frame_bgr, gt_list)
        """
        import cv2
        
        if not self.is_available():
            print(f"[MOT17] ❌ Sequence not available: {self.sequence_name}")
            return
        
        if self._gt_data is None:
            self.load_gt()
        
        if end is None:
            end = len(list(self.img_dir.glob("*.jpg")))
        
        for frame_idx in range(start, end + 1):
            img_path = self.img_dir / f"{frame_idx:06d}.jpg"
            if not img_path.exists():
                print(f"[MOT17] ⚠️  Missing frame: {img_path}")
                continue
            
            frame = cv2.imread(str(img_path))
            gt = self._gt_data.get(frame_idx, [])
            
            yield frame_idx, frame, gt

# ─────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Dataset utilities for validation")
    parser.add_argument("--download-nyu", action="store_true", help="Download NYU v2 .mat file")
    parser.add_argument("--download-mot17", action="store_true", help="Show MOT17 download instructions")
    parser.add_argument("--status", action="store_true", help="Show dataset availability status")
    parser.add_argument("--sequence", type=str, default="MOT17-02-FRCNN", help="MOT17 sequence name")
    args = parser.parse_args()

    print("=== Dataset Utilities ===\n")
    ensure_datasets_dir()
    print(f"Datasets directory: {DATASETS_DIR}\n")

    did_action = False
    if args.download_nyu:
        did_action = True
        ok = download_nyu_v2()
        if not ok:
            sys.exit(1)

    if args.download_mot17:
        did_action = True
        ok = download_mot17_sequence(args.sequence)
        if not ok:
            # MOT17 typically requires manual download; keep non-zero so caller knows setup incomplete
            sys.exit(1)

    if args.status:
        did_action = True
        dataset_status(args.sequence)

    if not did_action:
        print(f"[INFO] {NYU_V2_INFO['name']}")
        print(f"[INFO] {MOT17_INFO['name']}")
        print("\nCommands:")
        print("  python scripts/dataset_utils.py --download-nyu")
        print("  python scripts/dataset_utils.py --download-mot17")
        print("  python scripts/dataset_utils.py --status")
