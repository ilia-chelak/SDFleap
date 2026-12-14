#!/usr/bin/env python3

"""Extract sharp JPEG frames evenly from a video file."""

import argparse
import json
import math
import os
import shutil
import subprocess
from pathlib import Path

import cv2

DEFAULT_NUM_FRAMES = 100
JPEG_QUALITY = 95

ROTATE_CODES = {
	90: cv2.ROTATE_90_CLOCKWISE,
	180: cv2.ROTATE_180,
	270: cv2.ROTATE_90_COUNTERCLOCKWISE,
}


def paths_overlap(a: Path, b: Path) -> bool:
	return a == b or a in b.parents or b in a.parents


def normalize_rotation(angle: float) -> int:
	"""Round an angle in degrees to {0, 90, 180, 270} clockwise."""
	if not math.isfinite(angle):
		return 0
	return (round(angle / 90.0) * 90) % 360


def find_ffprobe():
	"""Locate ffprobe on PATH or alongside colmap (optional fallback for stream rotate tags)."""
	ffprobe = shutil.which("ffprobe")
	if ffprobe:
		return ffprobe
	colmap = shutil.which("colmap")
	if colmap:
		candidate = Path(colmap).resolve().parent / "ffprobe"
		if candidate.is_file() and os.access(candidate, os.X_OK):
			return str(candidate)
	return None


def probe_rotation_ffprobe(video: Path) -> int:
	"""Read clockwise rotation in {0, 90, 180, 270} via ffprobe if available, else 0."""
	ffprobe = find_ffprobe()
	if not ffprobe:
		return 0
	try:
		res = subprocess.run(
			[
				ffprobe, "-v", "error", "-select_streams", "v:0",
				"-show_entries", "stream_tags:stream_side_data",
				"-of", "json", str(video),
			],
			capture_output=True, text=True, check=False,
		)
		if res.returncode != 0 or not res.stdout.strip():
			return 0
		streams = json.loads(res.stdout).get("streams") or []
		if not streams:
			return 0
		stream = streams[0]
		# Display Matrix side_data rotation is counter-clockwise in FFmpeg; negate to convert to clockwise.
		for sd in stream.get("side_data_list") or []:
			if "rotation" in sd:
				return normalize_rotation(-float(sd["rotation"]))
		# Legacy stream tag (e.g. MKV/WebM "rotate"/"ROTATE") specifies clockwise rotation.
		for k, v in (stream.get("tags") or {}).items():
			if k.lower() == "rotate":
				return normalize_rotation(float(v))
	except (OSError, ValueError, TypeError, json.JSONDecodeError):
		return 0
	return 0


def detect_rotation(cap: cv2.VideoCapture, video: Path) -> int:
	"""Return clockwise rotation {0, 90, 180, 270} to apply manually to decoded frames."""
	cv_meta = 0
	if hasattr(cv2, "CAP_PROP_ORIENTATION_META"):
		cv_meta = normalize_rotation(cap.get(cv2.CAP_PROP_ORIENTATION_META))

	# Disable OpenCV's per-frame auto-rotation when supported so only kept frames are rotated.
	auto_on = False
	if hasattr(cv2, "CAP_PROP_ORIENTATION_AUTO"):
		cap.set(cv2.CAP_PROP_ORIENTATION_AUTO, 0)
		auto_on = bool(cap.get(cv2.CAP_PROP_ORIENTATION_AUTO))

	if auto_on:
		# OpenCV already rotates by cv_meta; only apply an ffprobe-only tag if OpenCV saw none.
		return 0 if cv_meta else probe_rotation_ffprobe(video)
	return cv_meta if cv_meta else probe_rotation_ffprobe(video)


def rotate_frame(frame, rotation: int):
	code = ROTATE_CODES.get(rotation)
	return cv2.rotate(frame, code) if code is not None else frame


def sharpness_score(frame) -> float:
	"""Variance of the grayscale Laplacian (higher = sharper)."""
	gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
	lap = cv2.Laplacian(gray, cv2.CV_32F)
	_, std = cv2.meanStdDev(lap)
	return float(std[0, 0] ** 2)


def count_frames_fallback(video: Path) -> int:
	cap = cv2.VideoCapture(str(video))
	if not cap.isOpened():
		raise RuntimeError(f"failed to open video: {video}")
	n = 0
	try:
		while cap.grab():
			n += 1
	finally:
		cap.release()
	return n


def validate_video_paths(video: Path, out: Path):
	if not video.exists():
		raise FileNotFoundError(f"video file not found: {video}")
	if not video.is_file():
		raise ValueError(f"video path is not a file: {video}")
	if paths_overlap(video, out):
		raise ValueError(f"--video ({video}) and --out ({out}) must not overlap")
	if out.exists() and not out.is_dir():
		raise ValueError(f"--out ({out}) exists and is not a directory")


def extract_frames(video: Path, out: Path, num_frames: int = DEFAULT_NUM_FRAMES) -> int:
	"""Extract up to `num_frames` sharp JPEG frames from `video` into `out` as frame_000001.jpg, ...; returns saved count."""
	video = Path(video).resolve()
	out = Path(out).resolve()
	validate_video_paths(video, out)
	if num_frames < 1:
		raise ValueError("--num-frames must be >= 1")

	cap = cv2.VideoCapture(str(video))
	if not cap.isOpened():
		raise RuntimeError(f"failed to open video: {video}")

	try:
		rotation = detect_rotation(cap, video)
		raw_count = float(cap.get(cv2.CAP_PROP_FRAME_COUNT))
		total_frames = int(round(raw_count)) if math.isfinite(raw_count) else 0
		if total_frames <= 0:
			cap.release()
			total_frames = count_frames_fallback(video)
			cap = cv2.VideoCapture(str(video))
			if not cap.isOpened():
				raise RuntimeError(f"failed to reopen video: {video}")
			rotation = detect_rotation(cap, video)
		if total_frames <= 0:
			raise RuntimeError(f"no readable video frames found in: {video}")
		num_bins = min(num_frames, total_frames)

		out_created = False
		saved = 0
		out_shape = None

		def flush(frame):
			nonlocal out_created, saved, out_shape
			if not out_created:
				out.mkdir(parents=True, exist_ok=True)
				out_created = True
			frame = rotate_frame(frame, rotation)
			out_shape = frame.shape[:2]
			saved += 1
			dst = out / f"frame_{saved:06d}.jpg"
			if not cv2.imwrite(str(dst), frame, [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY]):
				raise RuntimeError(f"failed to write frame: {dst}")

		decoded = 0
		cur_win = None
		best_frame = None
		best_score = None
		while True:
			ok, frame = cap.read()
			if not ok:
				break
			win = min(num_bins - 1, (decoded * num_bins) // total_frames)
			decoded += 1
			if cur_win is None:
				cur_win = win
				best_frame = frame
				best_score = None
			elif win != cur_win:
				flush(best_frame)
				cur_win = win
				best_frame = frame
				best_score = None
			else:
				if best_score is None:
					best_score = sharpness_score(best_frame)
				score = sharpness_score(frame)
				if score > best_score:
					best_frame = frame
					best_score = score
		if best_frame is not None:
			flush(best_frame)
	finally:
		cap.release()

	if decoded == 0 or saved == 0:
		raise RuntimeError(f"no readable video frames found in: {video}")

	h, w = out_shape
	rot_note = f", rotated {rotation}deg" if rotation else ""
	print(f"Extracted {saved}/{decoded} frames ({w}x{h}{rot_note}) -> {out}", flush=True)
	return saved


def parse_args():
	p = argparse.ArgumentParser(description=__doc__)
	p.add_argument("--video", required=True, help="Input video file (.mp4/.mov/.mkv/.avi/.webm).")
	p.add_argument("--out", required=True, help="Output directory for extracted frames.")
	p.add_argument(
		"--num-frames", type=int, default=DEFAULT_NUM_FRAMES,
		help=f"Target number of frames to extract across the video (default: {DEFAULT_NUM_FRAMES}).",
	)
	args = p.parse_args()
	if args.num_frames < 1:
		p.error("--num-frames must be >= 1")
	return args


def main():
	args = parse_args()
	extract_frames(Path(args.video), Path(args.out), num_frames=args.num_frames)


if __name__ == "__main__":
	main()
