#!/usr/bin/env python3

"""Skoltech3D evaluation: precision, recall, and F1-score at 0.5 mm (mesh in the scan's scale_mat frame)."""

import argparse
import json
import os
import sys
import time

import numpy as np
import open3d as o3d
from scipy.spatial.transform import Rotation

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.append(os.path.dirname(HERE))
from sk3d_fetch import SCENES

TAU, STEP, VOXEL, SUBSURF, EPS_OCC = 0.5e-3, 0.1e-3, 0.25e-3, 3e-3, 0.1e-3


def parse_args():
	parser = argparse.ArgumentParser(description=__doc__)
	parser.add_argument("--mesh", required=True, help="PLY in the scan's scale_mat frame (mesh.ply). With --scene all, use a {scene} placeholder.")
	parser.add_argument("--scene", required=True, help="Scene name, or 'all' for all 10 benchmark scenes.")
	parser.add_argument("--out_dir", required=True, help="Output directory for <scene>.json results.")
	parser.add_argument("--data_root", required=True, help="Skoltech3D root containing dataset/ and scans/<scene>/norm.json.")
	return parser.parse_args()


def voxel_down(p):
	k = np.floor(p / VOXEL).astype(np.int64)
	k -= k.min(0)
	_, i = np.unique(k @ np.array([1 << 42, 1 << 21, 1]), return_index=True)
	return p[i]


def sample(mesh):
	tri = np.asarray(mesh.vertices)[np.asarray(mesh.triangles)]
	out = []
	for t in np.array_split(tri, len(tri) // 1000000 + 1):
		n = np.maximum(np.ceil(np.linalg.norm(t - np.roll(t, 1, axis=1), axis=2).max(1) / STEP), 1).astype(int)
		for k in np.unique(n):
			i, j = np.mgrid[:k + 1, :k + 1]
			m = i + j <= k
			a, b = i[m][None, :, None] / k, j[m][None, :, None] / k
			tk = t[n == k][:, None]
			out.append(voxel_down((tk[..., 0, :] + a * (tk[..., 1, :] - tk[..., 0, :]) + b * (tk[..., 2, :] - tk[..., 0, :])).reshape(-1, 3)))
	return voxel_down(np.concatenate(out))


def raycasting(*meshes):
	scene = o3d.t.geometry.RaycastingScene()
	for m in meshes:
		scene.add_triangles(o3d.t.geometry.TriangleMesh.from_legacy(m))
	return scene


def distance(scene, p):
	return scene.compute_distance(o3d.core.Tensor(p.astype(np.float32))).numpy()


def cameras(root, scene):
	line = [l.split() for l in open(os.path.join(root, "dataset/calibration/tis_right/rgb/cameras.txt")) if l.strip() and not l.startswith("#")][0]
	w, h, fx, fy, cx, cy = int(line[2]), int(line[3]), *map(float, line[4:8])
	cams = []
	for l in open(os.path.join(root, "dataset", scene, "tis_right/rgb/images.txt")):
		e = l.split()
		if len(e) >= 10 and e[9].endswith(".png"):
			R = Rotation.from_quat(np.roll(np.array(e[1:5], float), -1)).as_matrix()
			cams.append((R, -R.T @ np.array(e[5:8], float)))
	return cams, (w, h, fx, fy, cx, cy)


def free_space(p, cams, intr, scene):
	w, h, fx, fy, cx, cy = intr
	keep = np.zeros(len(p), bool)
	for R, c in cams:
		idx = np.flatnonzero(~keep)
		x = (p[idx] - c) @ R.T
		u, v = fx * x[:, 0] / x[:, 2] + cx, fy * x[:, 1] / x[:, 2] + cy
		idx = idx[(x[:, 2] > 0) & (u >= 0) & (u < w) & (v >= 0) & (v < h)]
		d = p[idx] - c
		r = np.linalg.norm(d, axis=1)
		rays = np.hstack([np.broadcast_to(c, d.shape), d / r[:, None]]).astype(np.float32)
		t = scene.cast_rays(o3d.core.Tensor(rays))["t_hit"].numpy()
		keep[idx[r < t + SUBSURF]] = True
	return keep


def eval_one(mesh_path, scene, root):
	norm = json.load(open(os.path.join(root, "scans", scene, "norm.json")))
	gt = o3d.io.read_triangle_mesh(os.path.join(root, "dataset", scene, "stl/reconstruction/cleaned.ply"))
	occ = o3d.io.read_triangle_mesh(os.path.join(root, "dataset", scene, "stl/occluded_space.ply"))
	mesh = o3d.io.read_triangle_mesh(mesh_path)
	mesh.vertices = o3d.utility.Vector3dVector(np.asarray(mesh.vertices) * norm["scale_mat_radius"] + np.array(norm["scale_mat_center"]))
	lo, hi = gt.get_min_bound(), gt.get_max_bound()
	in_box = lambda x: np.all((x >= lo) & (x <= hi), axis=1)
	mesh.remove_triangles_by_mask(~in_box(np.asarray(mesh.vertices))[np.asarray(mesh.triangles)].any(1))

	p = sample(mesh)
	p = p[in_box(p)]
	cams, intr = cameras(root, scene)
	p = p[free_space(p, cams, intr, raycasting(gt, occ))]
	good = distance(raycasting(gt), p) < TAU
	far = ~good
	far[far] = distance(raycasting(occ), p[far]) + EPS_OCC > TAU
	precision = good.sum() / (good.sum() + far.sum())

	recall = (distance(raycasting(mesh), voxel_down(np.asarray(gt.vertices))) < TAU).mean()
	fscore = 2 * precision * recall / (precision + recall) if precision + recall else 0
	return {"precision": float(100 * precision), "recall": float(100 * recall), "fscore": float(100 * fscore),
	        "tau_mm": TAU * 1e3, "points": int(len(good)), "judgeable": int(good.sum() + far.sum())}


if __name__ == "__main__":
	args = parse_args()
	scenes = SCENES if args.scene == "all" else [args.scene]
	os.makedirs(args.out_dir, exist_ok=True)

	results = {}
	for scene in scenes:
		t0 = time.time()
		mesh = os.path.abspath(args.mesh.format(scene=scene))
		r = results[scene] = {**eval_one(mesh, scene, args.data_root), "seconds": round(time.time() - t0, 1)}
		with open(os.path.join(args.out_dir, f"{scene}.json"), "w") as f:
			json.dump(r, f, indent=2)
		print(f"{scene} P={r['precision']:.2f} R={r['recall']:.2f} F={r['fscore']:.2f} ({r['seconds']:.0f} s)", flush=True)

	if len(results) > 1:
		mean = {k: float(np.mean([r[k] for r in results.values()])) for k in ("precision", "recall", "fscore")}
		print(f"mean P={mean['precision']:.2f} R={mean['recall']:.2f} F={mean['fscore']:.2f}")
