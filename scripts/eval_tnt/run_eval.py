#!/usr/bin/env python3

"""Tanks & Temples virtual-scan evaluation (run in the `tnteval` conda env)."""

import argparse
import json
import os
import resource
import subprocess
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
SCENES = ["Barn", "Caterpillar", "Courthouse", "Ignatius", "Meetingroom", "Truck"]


def parse_args():
	parser = argparse.ArgumentParser(description=__doc__)
	parser.add_argument("--mesh", required=True, help="Mesh .ply in the GOF COLMAP frame (mesh_gof.ply). With --scene all, use a {scene} placeholder.")
	parser.add_argument("--scene", required=True, help="Scene name, or 'all' for the 6 benchmark scenes.")
	parser.add_argument("--out_dir", required=True, help="Output directory for evaluation files and summary.")
	parser.add_argument("--gt_root", required=True, help="TnT root holding <Scene>/ with GT .ply, .json, _trans.txt, official log, and GOF sparse/0 + images/.")
	return parser.parse_args()


def gt_folder(gt_root, scene, out_dir):
	# TNTUniScanEvals reads <Scene>_COLMAP_SfM.log as the reference log (official log).
	d = os.path.join(out_dir, "gt", scene)
	os.makedirs(d, exist_ok=True)
	links = {scene + "_COLMAP_SfM.log": scene + "_COLMAP_SfM.log.official"}
	links.update({scene + ext: scene + ext for ext in (".ply", ".json", "_trans.txt")})
	for name, target in links.items():
		link = os.path.join(d, name)
		if os.path.lexists(link):
			os.remove(link)
		os.symlink(os.path.abspath(os.path.join(gt_root, scene, target)), link)
	return d


def score(gt_dir, gof_log, mesh, out_dir):
	scene_dir = os.path.dirname(gof_log)
	subprocess.run([
		sys.executable, os.path.join(HERE, "TNTUniScanEvals", "virtual_scan_sampling_eval.py"),
		"--dataset-dir", gt_dir,
		"--traj-path", gof_log,
		"--ply-path", mesh,
		"--out-dir", out_dir,
		"--save_point_clouds",
		"-s", scene_dir,
		"-r", "2",
		"--data_device", "cpu",
	], check=True)
	precision, recall, fscore, tau, _ = np.loadtxt(os.path.join(out_dir, os.path.basename(gt_dir) + ".prf_tau_plotstr.txt"))
	return {"precision": float(precision), "recall": float(recall), "fscore": float(fscore), "tau": float(tau)}


if __name__ == "__main__":
	args = parse_args()
	# TNTUniScanEvals keeps image handles open; Courthouse has 1,106 images.
	resource.setrlimit(resource.RLIMIT_NOFILE, (resource.getrlimit(resource.RLIMIT_NOFILE)[1],) * 2)
	scenes = SCENES if args.scene == "all" else [args.scene]
	os.makedirs(args.out_dir, exist_ok=True)

	results = {}
	for scene in scenes:
		out_dir = os.path.join(args.out_dir, scene) if len(scenes) > 1 else args.out_dir
		mesh = os.path.abspath(args.mesh.format(scene=scene))
		gt_dir = gt_folder(args.gt_root, scene, args.out_dir)
		gof_log = os.path.join(args.gt_root, scene, scene + "_COLMAP_SfM.log")
		eval_dir = os.path.abspath(os.path.join(out_dir, "virtual_scan"))
		r = results[scene] = score(gt_dir, gof_log, mesh, eval_dir)
		print(f"{scene} tau={r['tau']} P={r['precision']:.4f} R={r['recall']:.4f} F={r['fscore']:.4f}", flush=True)

	if len(results) > 1:
		mean = {k: float(np.mean([r[k] for r in results.values()])) for k in ("precision", "recall", "fscore")}
		results["mean"] = mean
		print(f"mean P={mean['precision']:.4f} R={mean['recall']:.4f} F={mean['fscore']:.4f}")

	with open(os.path.join(args.out_dir, "tnt_eval.json"), "w") as f:
		json.dump(results, f, indent=2)
