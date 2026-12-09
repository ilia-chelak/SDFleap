#!/usr/bin/env python3

# Convert a COLMAP scan to transforms.json normalized to [-1, 1]^3 via either a dense point cloud
# (--bounds cloud) or benchmark bounds (--bounds benchmark).

import argparse
import json
import math
import os
import sys

import numpy as np
import trimesh
from PIL import Image

sys.path.append(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(os.path.join(os.path.dirname(os.path.abspath(__file__)), "eval_tnt"))
from align import gof_to_gt
from nerf_frame import (OFFSET, SCALE, bbox_aabb, normalize_pose, read_cameras,
                        read_point_cloud, read_views, sparse_dir)


def parse_args():
	parser = argparse.ArgumentParser(description="Convert a COLMAP scan to transforms.json.")
	parser.add_argument("--scan", required=True, help="Scan directory containing sparse/0 and images/.")
	parser.add_argument("--out", required=True, help="Output scene directory.")
	parser.add_argument("--images", default="images", help="Image subdirectory of the scan. Default: images.")
	parser.add_argument("--cloud", default=None,
	                     help="Dense .ply in the scan's COLMAP frame (required when --bounds cloud).")
	parser.add_argument("--margin", type=float, default=0.9,
	                     help="Cube fill fraction for --bounds cloud (radius = half_extent / margin; >1 shrinks tighter, <1 adds padding).")
	parser.add_argument("--bounds", choices=["cloud", "benchmark", "tnt"], default="cloud",
	                     help="cloud: fit the cloud's bbox. benchmark: origin with --benchmark_radius (DTU/Skoltech3D/NeRF Synthetic). tnt: Tanks & Temples GT sphere.")
	parser.add_argument("--benchmark_radius", type=float, default=1.0,
	                     help="Half-width for --bounds benchmark: 1.0 for DTU/Skoltech3D, 1.5 for NeRF Synthetic.")
	parser.add_argument("--downscale", type=int, default=1,
	                     help="Train at 1/N of the image size.")
	return parser.parse_args()


def camera_intrinsics(cameras, size):
	if len(cameras) != 1:
		raise ValueError(f"expected a single shared camera in cameras.txt, found {len(cameras)}")
	(fx, fy, cx, cy, w, h), = cameras.values()
	sx, sy = size[0] / w, size[1] / h
	fx, cx, fy, cy = fx * sx, cx * sx, fy * sy, cy * sy
	w, h = size
	return {
		"w": w, "h": h, "fl_x": fx, "fl_y": fy, "cx": cx, "cy": cy,
		"camera_angle_x": 2.0 * math.atan(w / (2.0 * fx)),
		"camera_angle_y": 2.0 * math.atan(h / (2.0 * fy)),
	}


def resize_images(src, dst, names, n):
	os.makedirs(dst, exist_ok=True)
	for name in names:
		with Image.open(os.path.join(src, name)) as im:
			size = (round(im.width / n), round(im.height / n))
			Image.merge(im.mode, [b.resize(size) for b in im.split()]).save(
				os.path.join(dst, os.path.splitext(name)[0] + ".png"), compress_level=0
			)


def gt_sphere(scan):
	"""TnT: bounding sphere of the ground truth in the scan's COLMAP frame (bbox center, max radius x 1.01)."""
	T = gof_to_gt(scan)
	gt = trimesh.load(os.path.join(scan, os.path.basename(scan) + ".ply"), process=False).vertices
	pts = np.linalg.solve(T[:3, :3], (gt - T[:3, 3]).T).T
	center = (pts.min(0) + pts.max(0)) / 2
	return center, float(np.linalg.norm(pts - center, axis=1).max() * 1.01)


def build_frames(views, image_dir, center, radius):
	frames = []
	for rot, tvec, _, name in views:
		c2w = normalize_pose(rot, tvec, center, radius)
		frames.append({"file_path": f"./{image_dir}/{name}", "transform_matrix": c2w.tolist()})
	frames.sort(key=lambda f: f["file_path"])
	return frames


if __name__ == "__main__":
	args = parse_args()
	scan = os.path.abspath(args.scan.rstrip("/"))
	sparse = sparse_dir(scan)

	if args.bounds == "tnt":
		trans_path = os.path.join(scan, os.path.basename(scan) + "_trans.txt")
		gt_ply = os.path.join(scan, os.path.basename(scan) + ".ply")
		if not (os.path.exists(trans_path) and os.path.exists(gt_ply)):
			raise FileNotFoundError(f"TnT bounds require {trans_path} and {gt_ply}")
		center, radius = gt_sphere(scan)
	elif args.bounds == "benchmark":
		center, radius = np.zeros(3), args.benchmark_radius
	else:
		if not args.cloud:
			raise ValueError("--bounds cloud requires --cloud <depth_points.ply>")
		xyz, _ = read_point_cloud(args.cloud)
		if len(xyz) == 0:
			raise ValueError(f"empty point cloud: {args.cloud}")
		center, radius = bbox_aabb(xyz, args.margin)
	print(f"normalization ({args.bounds}): center={center}, radius={radius:.4f}", flush=True)

	cameras = read_cameras(os.path.join(sparse, "cameras.txt"))
	views = read_views(os.path.join(sparse, "images.txt"), cameras)

	out_dir = os.path.abspath(args.out)
	os.makedirs(out_dir, exist_ok=True)
	image_dir, image_root = args.images, scan
	if args.downscale > 1:
		image_dir, image_root = f"{args.images}_{args.downscale}", out_dir
		if os.path.isdir(os.path.join(scan, image_dir)):
			link = os.path.join(out_dir, image_dir)
			if os.path.islink(link):
				os.unlink(link)
			os.symlink(os.path.join(scan, image_dir), link)
		else:
			resize_images(os.path.join(scan, args.images), os.path.join(out_dir, image_dir), [v[3] for v in views], args.downscale)
			views = [(*v[:3], os.path.splitext(v[3])[0] + ".png") for v in views]
	with Image.open(os.path.join(image_root, image_dir, views[0][3])) as im:
		size = im.size

	out = camera_intrinsics(cameras, size)
	out["aabb_scale"] = 1
	out["scale"] = SCALE
	out["offset"] = OFFSET
	out["dense_center"] = center.tolist()
	out["dense_radius"] = float(radius)
	out["scene_name"] = os.path.basename(scan)
	out["ngp_mesh_frame"] = "dense_cloud_normalized"
	out["frames"] = build_frames(views, image_dir, center, radius)

	link = os.path.join(out_dir, args.images)
	if os.path.islink(link):
		os.unlink(link)
	if not os.path.exists(link):
		os.symlink(os.path.join(scan, args.images), link)

	out_path = os.path.join(out_dir, "transforms.json")
	with open(out_path, "w") as f:
		json.dump(out, f, indent=2)
	print(f"{len(out['frames'])} frames -> {out_path}", flush=True)
