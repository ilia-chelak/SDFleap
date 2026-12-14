#!/usr/bin/env python3

"""End-to-end SDFleap reconstruction from a COLMAP scan: prepare (DA3 + Poisson), train, then cull the mesh to the
alpha masks when the config has a "cull" block."""

import argparse
import os
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from config import VRAM_MODES, load_config, resolve_vram_mode  # noqa: E402


def parse_args():
	p = argparse.ArgumentParser(description=__doc__)
	p.add_argument("--scan", required=True, help="COLMAP scan directory (with images/ and sparse/0/).")
	p.add_argument("--config", required=True, help="Config JSON (e.g. configs/object_womask.json, configs/object_masked.json, configs/large.json).")
	p.add_argument("--out", required=True, help="Output directory (writes mesh.ply, final.msgpack, previews).")
	p.add_argument("--scene-dir", default=None, help="Directory for prepared scene data (default: <out>/scene).")
	p.add_argument("--skip-prepare", action="store_true", help="Reuse an existing prepared scene directory.")
	p.add_argument("--vram-mode", choices=VRAM_MODES, default=None,
	               help="VRAM budget mode: 'auto' (low on <=16 GB GPUs, full on >16 GB), 'low' (12 GB), or 'full'. Overrides config.")
	return p.parse_args()


def main():
	args = parse_args()
	out = Path(args.out).resolve()
	scene_dir = Path(args.scene_dir).resolve() if args.scene_dir else out / "scene"
	cfg = load_config(args.config)
	vram_mode = resolve_vram_mode(args.vram_mode, cfg)

	if not args.skip_prepare:
		subprocess.run([
			sys.executable, str(HERE / "prepare.py"),
			"--scan", str(Path(args.scan).resolve()),
			"--config", str(Path(args.config).resolve()),
			"--out", str(scene_dir),
			"--vram-mode", vram_mode,
		], check=True)

	subprocess.run([
		sys.executable, str(HERE / "train.py"),
		"--scene", str(scene_dir),
		"--config", str(Path(args.config).resolve()),
		"--out", str(out),
		"--vram-mode", vram_mode,
	], check=True)

	cull = cfg.get("cull")
	if cull is not None:
		flags = []
		for k, v in cull.items():
			if v is False or v is None:
				continue
			elif v is True:
				flags.append(f"--{k}")
			else:
				flags.extend([f"--{k}", str(v)])
		tmp_mesh = out / "mesh_culled.tmp.ply"
		try:
			subprocess.run([
				sys.executable, str(HERE / "cull_mesh.py"),
				"--mesh", str(out / "mesh.ply"),
				"--scene", str(scene_dir),
				"--out", str(tmp_mesh),
				"--raw_frame",
				*flags,
			], check=True)
		except BaseException:
			tmp_mesh.unlink(missing_ok=True)
			raise
		os.replace(out / "mesh.ply", out / "mesh_raw.ply")
		os.replace(tmp_mesh, out / "mesh.ply")


if __name__ == "__main__":
	main()
