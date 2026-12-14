#!/usr/bin/env python3

"""Extract a TnT mesh over the ground-truth oriented bounding cube in the GOF COLMAP frame (<run>/mesh_gof.ply)."""

import argparse
import json
import os
import sys

import numpy as np
import trimesh

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(ROOT, "build"))
sys.path.append(os.path.dirname(HERE))
sys.path.append(os.path.join(os.path.dirname(HERE), "eval_dtu"))
from align import gof_to_gt  # noqa: E402
import pyngp as ngp  # noqa: E402
from config import VRAM_MODES, resolve_vram_mode  # noqa: E402
from mesh_extract import block_size_for_mode, marching_cubes_mesh  # noqa: E402
from mesh_to_idr import to_raw_frame  # noqa: E402
from nerf_frame import OFFSET, SCALE  # noqa: E402


def parse_args():
	parser = argparse.ArgumentParser(description=__doc__)
	parser.add_argument("--run", required=True, help="Run dir holding final.msgpack and run_config.json; writes mesh_gof.ply.")
	parser.add_argument("--gt_root", required=True, help="TnT dataset root holding <Scene>/ with GT .ply, _trans.txt, and logs.")
	parser.add_argument("--res", type=int, default=2048, help="Marching-cubes resolution per axis over the GT cube.")
	parser.add_argument("--scene", default=None, help="Scene name (default: inferred from run_config.json's scene folder name).")
	parser.add_argument("--vram-mode", choices=VRAM_MODES, default="auto",
	                    help="VRAM budget mode: 'auto' (low on <=16 GB GPUs, full on >16 GB), 'low' (12 GB), or 'full'.")
	return parser.parse_args()


if __name__ == "__main__":
	args = parse_args()
	vram_mode = resolve_vram_mode(args.vram_mode)
	with open(os.path.join(args.run, "run_config.json")) as f:
		rc = json.load(f)
	scene_dir = rc["scene"]
	with open(os.path.join(scene_dir, "transforms.json")) as f:
		meta = json.load(f)
	scene = args.scene or rc.get("scene_name") or meta.get("scene_name") or os.path.basename(os.path.normpath(scene_dir))
	c, r = np.array(meta["dense_center"]), meta["dense_radius"]

	T = gof_to_gt(os.path.join(args.gt_root, scene))
	s = np.cbrt(np.linalg.det(T[:3, :3]))
	R = T[:3, :3] / s
	lo, hi = trimesh.load(os.path.join(args.gt_root, scene, scene + ".ply"), process=False).bounds
	mid, L = (lo + hi) / 2, (hi - lo).max()
	center = R @ (SCALE * (np.linalg.solve(T[:3, :3], mid - T[:3, 3]) - c) / r + OFFSET)
	half = SCALE * L / 2 / (s * r)

	tb = ngp.Testbed(ngp.TestbedMode.Nerf)
	tb.load_snapshot(os.path.join(args.run, "final.msgpack"))
	tb.render_aabb_to_local = R
	tb.render_aabb = ngp.BoundingBox(center - half, center + half)
	mesh = marching_cubes_mesh(tb, args.res, block=block_size_for_mode(vram_mode))
	print(f"{scene}: {len(mesh.faces)} faces", flush=True)
	mesh.vertices = to_raw_frame(mesh.vertices, c, r)
	mesh.export(os.path.join(args.run, "mesh_gof.ply"))
