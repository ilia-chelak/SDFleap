#!/usr/bin/env python3

"""Prepare a COLMAP scan for SDFleap training using settings from a config JSON.

Runs DA3 depth prediction, scan2nerf normalization, and enveloped Poisson mesh initialization.
"""

import argparse
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from config import VRAM_MODES, format_vram_mode, load_config, resolve_vram_mode  # noqa: E402


def parse_args():
	p = argparse.ArgumentParser(description=__doc__)
	p.add_argument("--scan", required=True, help="COLMAP scan directory (with images/ and sparse/0/).")
	p.add_argument("--config", required=True, help="Config JSON (e.g. configs/object_womask.json, configs/skoltech3d.json).")
	p.add_argument("--out", required=True, help="Output prepared scene directory.")
	p.add_argument("--reuse-depth", action="store_true", help="Skip DA3 inference and reuse existing depth_maps/.")
	p.add_argument("--vram-mode", choices=VRAM_MODES, default=None,
	               help="VRAM budget mode: 'auto' (low on <=16 GB GPUs, full on >16 GB), 'low' (12 GB), or 'full'. Overrides config.")
	return p.parse_args()


def run(cmd):
	print("+", " ".join(str(c) for c in cmd), flush=True)
	subprocess.run([str(c) for c in cmd], check=True)


def main():
	args = parse_args()
	cfg = load_config(args.config)
	requested_vram = args.vram_mode if args.vram_mode is not None else cfg.get("vram_mode", "auto")
	vram_mode = resolve_vram_mode(args.vram_mode, cfg)
	print(f"[prepare] {format_vram_mode(vram_mode, requested_vram)}", flush=True)
	prep = cfg["prepare"]
	scan = Path(args.scan).resolve()
	out = Path(args.out).resolve()
	out.mkdir(parents=True, exist_ok=True)

	bounds = prep.get("bounds", "cloud")

	da3_cmd = [
		sys.executable, HERE / "dense_init" / "da3.py",
		"--colmap_sparse_dir", scan,
		"--output_dir", out,
		"--conf_thresh_percentile", str(prep.get("conf_percentile", 40.0)),
		"--chunk_size", str(prep.get("da3_chunk_size", 64)),
		"--vram-mode", vram_mode,
	]
	mask_bounds = prep.get("mask_bounds", False)
	if mask_bounds and prep.get("alpha_mask", False):
		raise ValueError('"mask_bounds" and "alpha_mask" exclude each other')
	if args.reuse_depth and mask_bounds:
		raise ValueError("--reuse-depth is not supported with prepare.mask_bounds")
	if prep.get("alpha_mask", False):
		da3_cmd.append("--alpha_mask")
	if mask_bounds:
		da3_cmd.append("--mask_bounds")
	if bounds in ("benchmark", "tnt"):
		da3_cmd.append("--no_cloud")
	if args.reuse_depth:
		da3_cmd.append("--reuse_depth")
	run(da3_cmd)

	s2n_cmd = [
		sys.executable, HERE / "scan2nerf.py",
		"--scan", scan,
		"--out", out,
		"--bounds", bounds,
		"--benchmark_radius", str(prep.get("benchmark_radius", 1.0)),
		"--margin", str(prep.get("margin", 0.9)),
		"--downscale", str(prep.get("downscale", 1)),
	]
	if bounds == "cloud":
		s2n_cmd += ["--cloud", out / "da3_colmap_workspace" / "depth_points.ply"]
	run(s2n_cmd)

	if cfg.get("train", {}).get("init", "mesh") == "mesh":
		run([
			sys.executable, HERE / "depth_poisson.py",
			"--scene", out,
			"--scale", prep.get("scale", "object"),
			"--vram-mode", vram_mode,
		])


if __name__ == "__main__":
	main()
