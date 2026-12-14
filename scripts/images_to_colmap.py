#!/usr/bin/env python3

"""Build a PINHOLE undistorted COLMAP scan (images/ + sparse/0/) from a folder of photos or a video file."""

import argparse
import shutil
import struct
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from video_to_frames import (  # noqa: E402
	DEFAULT_NUM_FRAMES,
	extract_frames,
	paths_overlap,
	validate_video_paths,
)

IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".webp"}


def parse_args():
	p = argparse.ArgumentParser(description=__doc__)
	src = p.add_mutually_exclusive_group(required=True)
	src.add_argument("--images", help="Directory of input photos (.jpg/.png).")
	src.add_argument("--video", help="Input video file (.mp4/.mov/.mkv/.avi/.webm).")
	p.add_argument("--out", required=True, help="Output COLMAP scan directory (writes images/ and sparse/0/).")
	p.add_argument(
		"--num-frames", type=int, default=None,
		help=f"Target number of frames to extract from --video (default: {DEFAULT_NUM_FRAMES}).",
	)
	p.add_argument("--camera-model", default="OPENCV", help="COLMAP camera model before undistortion (default: OPENCV).")
	p.add_argument("--matcher", choices=["exhaustive", "sequential"], default="exhaustive",
	               help="Feature matching strategy (default: exhaustive; use sequential for long ordered captures).")
	p.add_argument("--cpu", action="store_true", help="Run SIFT extraction and matching on CPU.")

	args = p.parse_args()
	if args.images and args.num_frames is not None:
		p.error("--num-frames requires --video")
	if args.num_frames is not None and args.num_frames < 1:
		p.error("--num-frames must be >= 1")
	return args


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


def main():
	args = parse_args()
	out = Path(args.out).resolve()
	if args.video:
		video = Path(args.video).resolve()
		validate_video_paths(video, out)
		images = None
		n_input = None
	else:
		video = None
		images = Path(args.images).resolve()
		if not images.is_dir():
			raise FileNotFoundError(f"images directory not found: {images}")
		if paths_overlap(images, out):
			raise ValueError(f"--images ({images}) and --out ({out}) must not overlap")
		if out.exists() and not out.is_dir():
			raise ValueError(f"--out ({out}) exists and is not a directory")
		n_input = sum(1 for p in images.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTS)
		if n_input == 0:
			raise FileNotFoundError(f"no images found in {images}")

	out_existed = out.exists()
	out.mkdir(parents=True, exist_ok=True)
	use_gpu = (not args.cpu) and colmap_has_cuda()
	gpu = "1" if use_gpu else "0"

	try:
		with tempfile.TemporaryDirectory(prefix="colmap_sfm_", dir=str(out)) as tmp:
			tmp_path = Path(tmp)
			db = tmp_path / "database.db"
			distorted_sparse = tmp_path / "sparse"
			undistorted = tmp_path / "undistorted"
			distorted_sparse.mkdir()

			if video is not None:
				src_images = tmp_path / "frames"
				n_input = extract_frames(video, src_images, num_frames=args.num_frames or DEFAULT_NUM_FRAMES)
			else:
				src_images = images

			run_colmap(
				"feature_extractor",
				"--database_path", str(db),
				"--image_path", str(src_images),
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
				"--image_path", str(src_images),
				"--output_path", str(distorted_sparse),
			)
			best, n_reg = largest_model(distorted_sparse)

			# Undistort to PINHOLE cameras (required by scan2nerf.py and da3.py).
			run_colmap(
				"image_undistorter",
				"--image_path", str(src_images),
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
	except BaseException:
		if not out_existed:
			shutil.rmtree(out, ignore_errors=True)
		raise

	print(f"COLMAP scan ready: registered {n_reg}/{n_input} images -> {out}", flush=True)


if __name__ == "__main__":
	main()
