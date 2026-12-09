#!/usr/bin/env python3

"""Build a PINHOLE undistorted COLMAP scan (images/ + sparse/0/) from a folder of raw images."""

import argparse
import shutil
import struct
import subprocess
import tempfile
from pathlib import Path

IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".webp"}


def parse_args():
	p = argparse.ArgumentParser(description=__doc__)
	p.add_argument("--images", required=True, help="Directory of input photos (.jpg/.png).")
	p.add_argument("--out", required=True, help="Output COLMAP scan directory (writes images/ and sparse/0/).")
	p.add_argument("--camera-model", default="OPENCV", help="COLMAP camera model before undistortion (default: OPENCV).")
	p.add_argument("--matcher", choices=["exhaustive", "sequential"], default="exhaustive",
	               help="Feature matching strategy (use sequential for long video captures).")
	p.add_argument("--cpu", action="store_true", help="Run SIFT extraction and matching on CPU.")
	return p.parse_args()


def run_colmap(*args):
	subprocess.run(["colmap", *args], check=True)


def colmap_has_cuda() -> bool:
	out = subprocess.run(["colmap", "-h"], capture_output=True, text=True)
	return "with CUDA" in (out.stdout + out.stderr)


def registered_image_count(model_dir: Path) -> int:
	with open(model_dir / "images.bin", "rb") as f:
		return struct.unpack("<Q", f.read(8))[0]


def largest_model(sparse_root: Path):
	models = [d for d in sparse_root.iterdir() if d.is_dir() and (d / "images.bin").exists()]
	if not models:
		raise RuntimeError(f"COLMAP mapper produced no reconstruction in {sparse_root}")
	best = max(models, key=registered_image_count)
	return best, registered_image_count(best)


def paths_overlap(a: Path, b: Path) -> bool:
	return a == b or a in b.parents or b in a.parents


def main():
	args = parse_args()
	images = Path(args.images).resolve()
	out = Path(args.out).resolve()
	if not images.is_dir():
		raise FileNotFoundError(f"images directory not found: {images}")
	if paths_overlap(images, out):
		raise ValueError(f"--images ({images}) and --out ({out}) must not overlap")

	n_input = sum(1 for p in images.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTS)
	if n_input == 0:
		raise FileNotFoundError(f"no images found in {images}")

	out.mkdir(parents=True, exist_ok=True)
	use_gpu = (not args.cpu) and colmap_has_cuda()
	gpu = "1" if use_gpu else "0"

	with tempfile.TemporaryDirectory(prefix="colmap_sfm_", dir=str(out)) as tmp:
		tmp_path = Path(tmp)
		db = tmp_path / "database.db"
		distorted_sparse = tmp_path / "sparse"
		undistorted = tmp_path / "undistorted"
		distorted_sparse.mkdir()

		run_colmap(
			"feature_extractor",
			"--database_path", str(db),
			"--image_path", str(images),
			"--ImageReader.camera_model", args.camera_model,
			"--ImageReader.single_camera", "1",
			"--FeatureExtraction.use_gpu", gpu,
		)
		if args.matcher == "exhaustive":
			run_colmap("exhaustive_matcher", "--database_path", str(db), "--FeatureMatching.use_gpu", gpu)
		else:
			run_colmap("sequential_matcher", "--database_path", str(db), "--FeatureMatching.use_gpu", gpu)

		run_colmap(
			"mapper",
			"--database_path", str(db),
			"--image_path", str(images),
			"--output_path", str(distorted_sparse),
		)
		best, n_reg = largest_model(distorted_sparse)

		# Undistort to PINHOLE cameras (required by scan2nerf.py and da3.py).
		run_colmap(
			"image_undistorter",
			"--image_path", str(images),
			"--input_path", str(best),
			"--output_path", str(undistorted),
			"--output_type", "COLMAP",
		)

		dst_images = out / "images"
		dst_sparse = out / "sparse" / "0"
		if dst_images.exists():
			shutil.rmtree(dst_images)
		if dst_sparse.exists():
			shutil.rmtree(dst_sparse)
		shutil.move(str(undistorted / "images"), str(dst_images))
		dst_sparse.parent.mkdir(parents=True, exist_ok=True)
		shutil.move(str(undistorted / "sparse"), str(dst_sparse))

		run_colmap(
			"model_converter",
			"--input_path", str(dst_sparse),
			"--output_path", str(dst_sparse),
			"--output_type", "TXT",
		)

	print(f"COLMAP scan ready: registered {n_reg}/{n_input} images -> {out}", flush=True)


if __name__ == "__main__":
	main()
