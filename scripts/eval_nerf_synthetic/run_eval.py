#!/usr/bin/env python3

"""NeRF Synthetic Chamfer distance (Blender units x1e-3) via virtual scanning from the 200 test views."""

import argparse
import json
import os
import time

import numpy as np
import open3d as o3d
from PIL import Image
from scipy.spatial import cKDTree

SCENES = ["chair", "drums", "ficus", "hotdog", "lego", "materials", "mic", "ship"]


def parse_args():
	parser = argparse.ArgumentParser(description=__doc__)
	parser.add_argument("--mesh", required=True, help="PLY in the Blender frame (mesh.ply). With --scene all, use a {scene} placeholder.")
	parser.add_argument("--scene", required=True, help="Scene name, or 'all' for all 8 scenes.")
	parser.add_argument("--out_dir", "--out", required=True, help="Output directory for <scene>.json results.")
	parser.add_argument("--data_root", required=True,
	                    help="NeRF Synthetic dataset root (either SDFleap zip layout with eval/<scene>/transforms_test.json and gt/<scene>.ply, or raw NeRF Synthetic root).")
	parser.add_argument("--gt", default=None,
	                    help="Optional ground-truth PLY path with {scene} placeholder (default: <data_root>/gt/{scene}.ply).")
	parser.add_argument("--points", type=int, default=2500000, help="Points per mesh, split evenly over the 200 test views.")
	parser.add_argument("--seed", type=int, default=0)
	return parser.parse_args()


def test_rays(data_root, scene):
	# Support both SDFleap package layout (<root>/eval/<scene>/transforms_test.json) and raw NeRF Synthetic (<root>/<scene>/transforms_test.json).
	eval_json = os.path.join(data_root, "eval", scene, "transforms_test.json")
	raw_json = os.path.join(data_root, scene, "transforms_test.json")
	meta_path = eval_json if os.path.exists(eval_json) else raw_json
	meta = json.load(open(meta_path))

	width, height = 800, 800
	candidates = [
		os.path.join(os.path.dirname(meta_path), meta["frames"][0]["file_path"] + ".png"),
		os.path.join(data_root, "scans", scene, "images", "r_0.png"),
	]
	for p in candidates:
		if os.path.exists(p):
			with Image.open(p) as image:
				width, height = image.size
			break

	focal = width / (2 * np.tan(meta["camera_angle_x"] / 2))
	pixel_y, pixel_x = np.mgrid[:height, :width] + 0.5
	dirs_camera = np.stack([(pixel_x - width / 2) / focal, -(pixel_y - height / 2) / focal, -np.ones_like(pixel_x)], -1).reshape(-1, 3)
	for frame in meta["frames"]:
		c2w = np.array(frame["transform_matrix"], dtype=np.float64)
		origins = np.broadcast_to(c2w[:3, 3], dirs_camera.shape)
		yield np.hstack([origins, dirs_camera @ c2w[:3, :3].T]).astype(np.float32)


def sample_surface(mesh_path, views, n, rng):
	mesh = o3d.io.read_triangle_mesh(mesh_path)
	if not mesh.has_triangles():
		raise SystemExit(f"no triangles in {mesh_path}")
	scene = o3d.t.geometry.RaycastingScene()
	scene.add_triangles(np.asarray(mesh.vertices, np.float32), np.asarray(mesh.triangles, np.uint32))
	per_view, points, short = n // len(views), [], 0
	for rays in views:
		t = scene.cast_rays(o3d.core.Tensor(rays))["t_hit"].numpy()
		hit = np.isfinite(t)
		p = rays[hit, :3].astype(np.float64) + t[hit, None] * rays[hit, 3:]
		short += len(p) < per_view
		points.append(p[rng.choice(len(p), min(per_view, len(p)), replace=False)])
	return np.concatenate(points), short


def eval_one(mesh_path, gt_path, data_root, scene, n, seed):
	views = list(test_rays(data_root, scene))
	rng = np.random.default_rng(seed)
	gt, gt_short = sample_surface(gt_path, views, n, rng)
	pred, pred_short = sample_surface(mesh_path, views, n, rng)
	acc = float(cKDTree(gt).query(pred, workers=-1)[0].mean()) if len(pred) else float("inf")
	comp = float(cKDTree(pred).query(gt, workers=-1)[0].mean()) if len(pred) else float("inf")
	return {"accuracy": 1e3 * acc, "completeness": 1e3 * comp, "overall": 1e3 * (acc + comp) / 2,
	        "unit": "1e-3 Blender units", "points_gt": int(len(gt)), "points_pred": int(len(pred)),
	        "short_views_gt": int(gt_short), "short_views_pred": int(pred_short),
	        "views": len(views), "seed": seed, "gt": gt_path}


if __name__ == "__main__":
	args = parse_args()
	scenes = SCENES if args.scene == "all" else [args.scene]
	os.makedirs(args.out_dir, exist_ok=True)
	gt_pattern = args.gt or os.path.join(args.data_root, "gt", "{scene}.ply")

	results = {}
	for scene in scenes:
		t0 = time.time()
		mesh = os.path.abspath(args.mesh.format(scene=scene))
		gt = os.path.abspath(gt_pattern.format(scene=scene))
		r = results[scene] = {**eval_one(mesh, gt, args.data_root, scene, args.points, args.seed), "seconds": round(time.time() - t0, 1)}
		with open(os.path.join(args.out_dir, f"{scene}.json"), "w") as f:
			json.dump(r, f, indent=2)
		print(f"{scene} acc={r['accuracy']:.3f} comp={r['completeness']:.3f} chamfer={r['overall']:.3f} x1e-3 ({r['seconds']:.0f} s)", flush=True)

	if len(results) > 1:
		mean = {k: float(np.mean([r[k] for r in results.values()])) for k in ("accuracy", "completeness", "overall")}
		print(f"mean acc={mean['accuracy']:.3f} comp={mean['completeness']:.3f} chamfer={mean['overall']:.3f} x1e-3")
