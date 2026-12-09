#!/usr/bin/env python3

"""DTU Chamfer evaluation (mm). Culls to faces inside the visual hull seen by >= min_views views, maps to DTU mm, and runs eval.py."""

import argparse
import json
import os
import subprocess
import sys

import numpy as np
import trimesh

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.append(HERE)
sys.path.append(os.path.dirname(HERE))
from cull_mesh import cull
from mesh_to_idr import to_raw_frame
from nerf_frame import UNCYCLE

SCANS = [24, 37, 40, 55, 63, 65, 69, 83, 97, 105, 106, 110, 114, 118, 122]


def parse_args():
	parser = argparse.ArgumentParser(description=__doc__)
	parser.add_argument("--mesh", required=True, help="PLY in the scan's raw COLMAP / scale_mat frame (mesh.ply). With --scan all, use a {scan} placeholder.")
	parser.add_argument("--scan", required=True, help="Scan ID (e.g. 24), or 'all' for the 15 official DTU scans.")
	parser.add_argument("--scene_dir", required=True, help="Prepared scene directory holding transforms.json (accepts {scan}).")
	parser.add_argument("--out_dir", required=True, help="Output directory for culled meshes and chamfer.json.")
	parser.add_argument("--dtu_root", required=True, help="DTU root containing scan<ID>/cameras.npz, Points/stl, and ObsMask.")
	parser.add_argument("--gt_dir", default=None, help="Ground-truth root holding Points/stl and ObsMask (default: --dtu_root).")
	parser.add_argument("--no_cull", action="store_true", help="Skip visual-hull mask culling.")
	parser.add_argument("--no_hull", action="store_true", help="Skip the 2DGS visual-hull dilation test.")
	parser.add_argument("--largest_component", action="store_true", help="Keep only the largest connected component after culling (paper default keeps all components).")
	parser.add_argument("--min_views", type=int, default=3, help="Keep a face only if at least this many views see it inside their masks (paper default: 3).")
	parser.add_argument("--depth_tol_mm", type=float, default=1.0, help="Depth test tolerance in mm.")
	return parser.parse_args()


def from_raw_frame(points, center, radius):
	return (UNCYCLE @ ((np.asarray(points, dtype=np.float64) - center) / radius).T).T


def eval_one(mesh_path, scan, scene_dir, out_dir, dtu_root, gt_dir, no_cull, depth_tol_mm, hull, largest, min_views):
	os.makedirs(out_dir, exist_ok=True)
	with open(os.path.join(scene_dir, "transforms.json")) as f:
		meta = json.load(f)

	center, radius = np.array(meta["dense_center"]), meta["dense_radius"]
	scale_mat = np.load(os.path.join(dtu_root, f"scan{scan}", "cameras.npz"))["scale_mat_0"]
	geometry = trimesh.load(mesh_path, process=False)

	if not no_cull:
		# cull_mesh operates in normalized ngp world space, then map back to raw scale_mat frame.
		geometry.vertices = from_raw_frame(geometry.vertices, center, radius)
		depth_tol = depth_tol_mm / (radius * scale_mat[0, 0])
		geometry = cull(geometry, scene_dir, masks=True, keep_largest_component=largest, depth_tol=depth_tol, hull=hull, min_views=min_views)
		geometry.vertices = to_raw_frame(geometry.vertices, center, radius)

	geometry.vertices = geometry.vertices * scale_mat[0, 0] + scale_mat[:3, 3][None]
	data_path = os.path.join(out_dir, "culled_mesh.ply")
	geometry.export(data_path)

	out = subprocess.check_output([
		sys.executable, os.path.join(HERE, "eval.py"),
		"--data", data_path, "--scan", str(scan), "--mode", "mesh",
		"--dataset_dir", gt_dir, "--vis_out_dir", out_dir,
	])
	return [float(v) for v in out.decode("utf-8").split()]


if __name__ == "__main__":
	args = parse_args()
	gt_dir = args.gt_dir or args.dtu_root
	scans = SCANS if args.scan == "all" else [int(args.scan)]

	results = {}
	for scan in scans:
		out_dir = os.path.join(args.out_dir, f"scan{scan}") if len(scans) > 1 else args.out_dir
		d2s, s2d, overall = eval_one(
			args.mesh.format(scan=scan), scan, args.scene_dir.format(scan=scan),
			out_dir, args.dtu_root, gt_dir, args.no_cull, args.depth_tol_mm,
			not args.no_hull, args.largest_component, args.min_views,
		)
		results[scan] = {"d2s": d2s, "s2d": s2d, "overall": overall}
		print(f"scan{scan} d2s={d2s:.3f} s2d={s2d:.3f} overall={overall:.3f}", flush=True)

	if len(results) > 1:
		results["mean"] = {k: float(np.mean([r[k] for r in results.values()])) for k in ("d2s", "s2d", "overall")}
		print(f"mean d2s={results['mean']['d2s']:.3f} s2d={results['mean']['s2d']:.3f} overall={results['mean']['overall']:.3f}")

	os.makedirs(args.out_dir, exist_ok=True)
	with open(os.path.join(args.out_dir, "chamfer.json"), "w") as f:
		json.dump(results, f, indent=2)
