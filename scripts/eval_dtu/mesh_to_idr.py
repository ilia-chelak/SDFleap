#!/usr/bin/env python3

# ngp world frame (marching-cubes PLY, scan2nerf points.ply) -> the scan's raw COLMAP frame.
# For DTU that raw frame is IDR's scale_mat-normalized one; run_eval.py then applies
# scale_mat to reach DTU millimetres.

import argparse
import json
import os
import sys

import numpy as np
import trimesh

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from nerf_frame import UNCYCLE


def parse_args():
	parser = argparse.ArgumentParser(description="Map a mesh or cloud from ngp world space back to the scan's raw COLMAP frame.")
	parser.add_argument("--mesh", required=True, help="PLY in ngp world space.")
	parser.add_argument("--scene_dir", required=True, help="Scene directory holding transforms.json.")
	parser.add_argument("--out", required=True, help="Output PLY.")
	return parser.parse_args()


def to_raw_frame(points, center, radius):
	return (UNCYCLE.T @ np.asarray(points, dtype=np.float64).T).T * radius + center


if __name__ == "__main__":
	args = parse_args()

	with open(os.path.join(args.scene_dir, "transforms.json")) as f:
		meta = json.load(f)
	center, radius = np.array(meta["dense_center"]), meta["dense_radius"]

	geometry = trimesh.load(args.mesh, process=False)
	geometry.vertices = to_raw_frame(geometry.vertices, center, radius)

	os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
	geometry.export(args.out)
	print(f"{len(geometry.vertices)} vertices -> {args.out} (raw COLMAP frame, center={center}, radius={radius:.4f})")
