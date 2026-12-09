#!/usr/bin/env python3

"""Segment an object by text prompt and write RGBA PNG masks (alpha = object mask).

Supports two backends (both via HuggingFace transformers):
  - gdino-sam2 (default, ungated): GroundingDINO + SAM 2.1
  - sam3 (gated on HuggingFace, requires `hf auth login` / HF_TOKEN): SAM 3 image or --video tracking

Pass either --images/--out for a plain image folder, or --scan/--out to create a masked copy of a
COLMAP scan (converting images to RGBA PNG and updating sparse/0 filenames if extensions changed).
"""

import argparse
import re
import shutil
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch
from PIL import Image

IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".webp"}


def natural_key(path: Path):
	return [int(tok) if tok.isdigit() else tok.lower() for tok in re.split(r"(\d+)", path.name)]


def parse_args():
	p = argparse.ArgumentParser(description=__doc__)
	src = p.add_mutually_exclusive_group(required=True)
	src.add_argument("--images", help="Input directory of images.")
	src.add_argument("--scan", help="Input COLMAP scan directory (with images/ and sparse/0/).")
	p.add_argument("--out", required=True, help="Output image directory (with --images) or masked scan directory (with --scan).")
	p.add_argument("--prompt", required=True, help="Text prompt naming the foreground object, e.g. 'dragon' or 'ceramic vase'.")
	p.add_argument("--model", choices=["gdino-sam2", "sam3"], default="gdino-sam2",
	               help="Segmentation backend: gdino-sam2 (ungated default) or sam3 (requires HF access to facebook/sam3).")
	p.add_argument("--video", action="store_true",
	               help="With --model sam3: use Sam3VideoModel to track the object across filename-ordered frames.")
	p.add_argument("--threshold", type=float, default=None,
	               help="Detection/mask confidence threshold (default: 0.35 for gdino-sam2, 0.5 for sam3).")
	p.add_argument("--largest", action="store_true",
	               help="Keep only the largest instance in each frame instead of the union of all instances matching the prompt.")
	p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
	args = p.parse_args()
	if args.video and args.model != "sam3":
		p.error("--video is only supported with --model sam3")
	if args.threshold is None:
		args.threshold = 0.5 if args.model == "sam3" else 0.35
	return args


def merge_instances(pred, largest):
	"""One bool (H, W) mask from instance masks pred (N, H, W): their union, or with largest the one with the most pixels."""
	if largest:
		return (pred[max(range(len(pred)), key=lambda i: int((pred[i] > 0).sum()))] > 0).cpu().numpy().copy()
	return (pred > 0).any(dim=0).cpu().numpy().copy()


def segment_gdino_sam2(image_paths, prompt, threshold, device, largest):
	from transformers import (AutoModelForZeroShotObjectDetection, AutoProcessor,
	                          Sam2Model, Sam2Processor)

	det_id = "IDEA-Research/grounding-dino-base"
	sam_id = "facebook/sam2.1-hiera-large"
	det_proc = AutoProcessor.from_pretrained(det_id)
	det_model = AutoModelForZeroShotObjectDetection.from_pretrained(det_id).to(device).eval()
	sam_proc = Sam2Processor.from_pretrained(sam_id)
	sam_model = Sam2Model.from_pretrained(sam_id).to(device).eval()

	# GroundingDINO expects lowercase prompts ending with a period.
	text = prompt.strip().lower()
	if not text.endswith("."):
		text += "."

	masks = []
	for i, path in enumerate(image_paths):
		im = Image.open(path).convert("RGB")
		w, h = im.size
		with torch.inference_mode():
			inputs = det_proc(images=im, text=text, return_tensors="pt").to(device)
			outputs = det_model(**inputs)
			res = det_proc.post_process_grounded_object_detection(
				outputs, inputs.input_ids, threshold=threshold, text_threshold=threshold, target_sizes=[(h, w)]
			)[0]
			boxes = res["boxes"]
			if len(boxes) == 0:
				masks.append(np.zeros((h, w), dtype=bool))
				print(f"[{i + 1}/{len(image_paths)}] {path.name}: no detection (empty mask)", flush=True)
				continue

			sam_inputs = sam_proc(images=im, input_boxes=[boxes.cpu().tolist()], return_tensors="pt").to(device)
			sam_out = sam_model(**sam_inputs, multimask_output=False)
			pred_masks = sam_proc.post_process_masks(
				sam_out.pred_masks.cpu(), sam_inputs["original_sizes"]
			)[0]
			# pred_masks: (num_boxes, 1, H, W)
			mask = merge_instances(pred_masks[:, 0], largest)
			masks.append(mask)
			print(f"[{i + 1}/{len(image_paths)}] {path.name}: {len(boxes)} box(es), {100 * mask.mean():.1f}% fg", flush=True)
	return masks


def segment_sam3_image(image_paths, prompt, threshold, device, largest):
	from transformers import Sam3Model, Sam3Processor

	model_id = "facebook/sam3"
	processor = Sam3Processor.from_pretrained(model_id)
	model = Sam3Model.from_pretrained(model_id).to(device).eval()

	masks = []
	for i, path in enumerate(image_paths):
		im = Image.open(path).convert("RGB")
		w, h = im.size
		with torch.inference_mode():
			inputs = processor(images=im, text=prompt, return_tensors="pt").to(device)
			outputs = model(**inputs)
			res = processor.post_process_instance_segmentation(
				outputs, threshold=threshold, mask_threshold=0.5, target_sizes=[(h, w)]
			)[0]
			pred = res["masks"]
			if len(pred) == 0:
				mask = np.zeros((h, w), dtype=bool)
			else:
				mask = merge_instances(pred, largest)
			masks.append(mask)
			print(f"[{i + 1}/{len(image_paths)}] {path.name}: {len(pred)} instance(s), {100 * mask.mean():.1f}% fg", flush=True)
	return masks


def segment_sam3_video(image_paths, prompt, threshold, device, largest):
	from transformers import Sam3VideoModel, Sam3VideoProcessor

	model_id = "facebook/sam3"
	dtype = torch.bfloat16 if device.startswith("cuda") else torch.float32
	processor = Sam3VideoProcessor.from_pretrained(model_id)
	model = Sam3VideoModel.from_pretrained(model_id).to(device, dtype=dtype).eval()

	frames = [Image.open(p).convert("RGB") for p in image_paths]
	masks = [np.zeros((im.height, im.width), dtype=bool) for im in frames]
	with torch.inference_mode():
		session = processor.init_video_session(
			video=frames, inference_device=device, processing_device="cpu", video_storage_device="cpu", dtype=dtype
		)
		session = processor.add_text_prompt(inference_session=session, text=prompt)
		for out in model.propagate_in_video_iterator(inference_session=session, max_frame_num_to_track=len(frames)):
			processed = processor.postprocess_outputs(session, out)
			idx = int(out.frame_idx)
			pred = processed["masks"]
			scores = processed.get("scores")
			if scores is not None and len(pred) > 0:
				keep = scores >= threshold
				pred = pred[keep]
			if len(pred) > 0:
				masks[idx] = merge_instances(pred, largest)
			print(f"[{idx + 1}/{len(frames)}] {image_paths[idx].name}: {len(pred)} track(s), {100 * masks[idx].mean():.1f}% fg", flush=True)
	return masks


def paths_overlap(a: Path, b: Path) -> bool:
	return a == b or a in b.parents or b in a.parents


def coverage_summary(image_paths, masks):
	"""Print the foreground share per frame; raise if every mask is empty."""
	fg = np.array([100 * mask.mean() for mask in masks])
	empty = [path.name for path, mask in zip(image_paths, masks) if not mask.any()]
	print(f"frames={len(masks)} empty_frames={len(empty)} fg% min={fg.min():.1f} median={np.median(fg):.1f} max={fg.max():.1f}", flush=True)
	if len(empty) == len(masks):
		raise RuntimeError("every mask is empty; check --prompt and --threshold")
	if empty:
		print(f"WARNING: {len(empty)} frames have an empty mask: {', '.join(empty)}", flush=True)


def save_rgba_images(image_paths, masks, out_dir: Path):
	out_dir.mkdir(parents=True, exist_ok=True)

	def save(path, mask):
		rgb = np.asarray(Image.open(path).convert("RGB"))
		alpha = np.where(mask, 255, 0).astype(np.uint8)
		Image.fromarray(np.dstack([rgb, alpha]), mode="RGBA").save(out_dir / (path.stem + ".png"), compress_level=1)

	with ThreadPoolExecutor() as pool:
		list(pool.map(save, image_paths, masks))
	return {path.name: path.stem + ".png" for path in image_paths if path.suffix != ".png"}


def copy_and_update_sparse(src_scan: Path, dst_scan: Path, renames: dict):
	src_sparse = src_scan / "sparse" / "0"
	dst_sparse = dst_scan / "sparse" / "0"
	if dst_sparse.exists():
		shutil.rmtree(dst_sparse)
	dst_sparse.parent.mkdir(parents=True, exist_ok=True)
	shutil.copytree(src_sparse, dst_sparse)

	# Ensure TXT model exists (required by da3.py and scan2nerf.py).
	images_txt = dst_sparse / "images.txt"
	if not images_txt.exists():
		subprocess.run(["colmap", "model_converter", "--input_path", str(dst_sparse),
		                "--output_path", str(dst_sparse), "--output_type", "TXT"], check=True)
	if not renames:
		return

	lines = images_txt.read_text().splitlines()
	out_lines = []
	is_header_line = True
	for line in lines:
		if line.startswith("#"):
			out_lines.append(line)
			continue
		if is_header_line and line.strip():
			parts = line.split()
			name = " ".join(parts[9:])
			if name in renames:
				line = " ".join(parts[:9] + [renames[name]])
		out_lines.append(line)
		is_header_line = not is_header_line
	images_txt.write_text("\n".join(out_lines) + "\n")

	# COLMAP reads .bin before .txt, so remove stale .bin files before regenerating BIN from the edited TXT.
	had_bin = any(dst_sparse.glob("*.bin"))
	for p in dst_sparse.glob("*.bin"):
		p.unlink()
	if had_bin and shutil.which("colmap"):
		subprocess.run(["colmap", "model_converter", "--input_path", str(dst_sparse),
		                "--output_path", str(dst_sparse), "--output_type", "BIN"], check=True)


def main():
	args = parse_args()
	if args.scan:
		src_scan = Path(args.scan).resolve()
		dst_scan = Path(args.out).resolve()
		if paths_overlap(src_scan, dst_scan):
			raise ValueError(f"--scan ({src_scan}) and --out ({dst_scan}) must not overlap")
		in_images = src_scan / "images"
		out_images = dst_scan / "images"
	else:
		src_scan = None
		in_images = Path(args.images).resolve()
		out_images = Path(args.out).resolve()

	if out_images.is_symlink() or paths_overlap(in_images.resolve(), out_images.resolve()):
		raise ValueError(f"output images path ({out_images}) must not be a symlink or overlap input images ({in_images})")

	image_paths = sorted(
		(p for p in in_images.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTS),
		key=natural_key,
	)
	if not image_paths:
		raise FileNotFoundError(f"no images found in {in_images}")
	stems = [p.stem for p in image_paths]
	if len(set(stems)) != len(stems):
		raise ValueError(f"duplicate image stems in {in_images} would collide when saved as .png")

	if args.model == "gdino-sam2":
		masks = segment_gdino_sam2(image_paths, args.prompt, args.threshold, args.device, args.largest)
	elif args.video:
		masks = segment_sam3_video(image_paths, args.prompt, args.threshold, args.device, args.largest)
	else:
		masks = segment_sam3_image(image_paths, args.prompt, args.threshold, args.device, args.largest)
	coverage_summary(image_paths, masks)

	renames = save_rgba_images(image_paths, masks, out_images)
	if src_scan is not None:
		copy_and_update_sparse(src_scan, dst_scan, renames)
		print(f"Masked COLMAP scan ready ({len(image_paths)} RGBA images) -> {dst_scan}", flush=True)
	else:
		print(f"Saved {len(image_paths)} RGBA images -> {out_images}", flush=True)


if __name__ == "__main__":
	main()
