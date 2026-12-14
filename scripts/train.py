#!/usr/bin/env python3

"""SDFleap training: SDF pretraining, RGB pretraining, joint refinement, and mesh extraction.

All hyperparameters come from --config (configs/*.json). Writes mesh.ply in the scan's original
COLMAP frame alongside final.msgpack and preview renders.
"""

import argparse
import json
import sys
import time
from pathlib import Path

import imageio
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "build"))
sys.path.insert(0, str(ROOT / "scripts"))


def check_build():
	built_files = list((ROOT / "build").glob("pyngp*.so"))
	if not built_files:
		sys.exit(f"pyngp module not found in {ROOT / 'build'}; run ./setup.sh first")
	built = built_files[0].stat().st_mtime
	dirs = ("src", "include", "dependencies/tiny-cuda-nn/include", "dependencies/tiny-cuda-nn/src")
	stale = next((p for d in dirs for p in (ROOT / d).rglob("*") if p.is_file() and p.stat().st_mtime > built), None)
	if stale:
		sys.exit(f"build/ is older than {stale.relative_to(ROOT)}; run `cmake --build build -j` in {ROOT}")


check_build()

import pyngp as ngp  # noqa: E402
from config import VRAM_MODES, format_vram_mode, load_config, resolve_vram_mode  # noqa: E402
from dense_init.da3 import read_map  # noqa: E402
from eval_dtu.mesh_to_idr import to_raw_frame  # noqa: E402
from mesh_extract import block_size_for_mode, export_binary_ply, marching_cubes_mesh  # noqa: E402
from mesh_init import CYCLE, load_init_mesh, to_ngp  # noqa: E402
from nerf_frame import UNCYCLE, load_colmap_sparse  # noqa: E402

RENDER_SPP = 1
PRETRAIN_MESH_RES = 512
LOW_VRAM_MAX_GPU_IMAGE_BYTES = 3 * 1024 ** 3  # 3 GiB GPU image budget in low-VRAM mode; overflow uses mapped pinned host RAM


def parse_args():
	p = argparse.ArgumentParser(description=__doc__)
	p.add_argument("--scene", required=True, help="Prepared scene directory holding transforms.json.")
	p.add_argument("--config", required=True, help="Config JSON (e.g. configs/object_womask.json, configs/skoltech3d.json).")
	p.add_argument("--out", required=True, help="Output run directory.")
	p.add_argument("--vram-mode", choices=VRAM_MODES, default=None,
	               help="VRAM budget mode: 'auto' (low on <=16 GB GPUs, full on >16 GB), 'low' (12 GB), or 'full'. Overrides config.")
	return p.parse_args()


def save_image(path, image):
	imageio.imwrite(str(path), (image.clip(0, 1) * 255).astype("uint8"))


def depth_pixel_cloud(scene):
	"""(N, 6) float32 oriented points in ngp space from all filtered DA3 depth pixels inside [0, 1]^3."""
	import torch
	from depth_poisson import depth_points, load_views
	meta = json.loads((scene / "transforms.json").read_text())
	cloud = []
	for view in load_views(str(scene), torch.device("cpu")):
		pts, normals = (x.cpu().numpy() @ UNCYCLE.T for x in depth_points({**view, "filt": view["filt"].cuda()}))
		pts, normals = to_ngp(pts, meta["scale"], meta["offset"]), normals @ CYCLE.T
		keep = ((pts >= 0) & (pts <= 1)).all(1)
		cloud.append(np.concatenate([pts[keep], normals[keep]], 1).astype(np.float32))
	torch.cuda.empty_cache()
	return np.concatenate(cloud)


def pretrain(tb, scene, init_mode, inside_out, cloud=None):
	if init_mode == "sphere":
		return tb.init_sdf_to_sphere(inside_out=inside_out)
	if init_mode == "points":
		return tb.init_sdf_to_pointcloud(cloud)
	mesh = scene / "poisson.ply"
	if not mesh.exists():
		raise FileNotFoundError(f"{mesh} not found; run scripts/prepare.py first")
	with (scene / "transforms.json").open() as f:
		metadata = json.load(f)
	return tb.pretrain_from_mesh(*load_init_mesh(str(mesh), metadata["scale"], metadata["offset"]))


def load_da3_depth(tb, scene):
	"""Load native-resolution DA3 z-depths as network-unit depth targets aligned to C++'s natural-sorted dataset.paths."""
	meta = json.loads((scene / "transforms.json").read_text())
	c, r, s = np.array(meta["dense_center"]), meta["dense_radius"], meta["scale"]
	ws = scene / "da3_colmap_workspace"
	views = load_colmap_sparse(str(ws))
	by_name = {Path(n).name: n for n in views}
	by_stem = {Path(n).stem: n for n in views}
	dataset_paths = list(tb.nerf.training.dataset.paths)
	if len(dataset_paths) != len(views):
		raise ValueError(f"dataset has {len(dataset_paths)} views but DA3 workspace has {len(views)}")
	seen = set()
	for i, path in enumerate(dataset_paths):
		p = Path(path)
		name = by_name.get(p.name) or by_stem.get(p.stem)
		if name is None or name in seen:
			raise ValueError(f"cannot uniquely match training image {path} to DA3 depth map")
		seen.add(name)
		z = read_map(ws / "stereo/depth_maps" / f"{name}.geometric.bin")[..., 0]
		h, w = z.shape
		K = views[name]["K"].copy()
		K[0] *= w / views[name]["w"]
		K[1] *= h / views[name]["h"]
		jj, ii = np.mgrid[:h, :w] + 0.5
		X = np.stack(((ii - K[0, 2]) / K[0, 0] * z, (jj - K[1, 2]) / K[1, 1] * z, z), -1)
		Xw = (X - views[name]["t"]) @ views[name]["R"]
		z = np.where((z > 0) & (np.abs(Xw - c).max(-1) <= r), z * s / r, 0)
		tb.nerf.training.set_depth(i, np.ascontiguousarray(z, np.float32))


def rgb_stage(tb, steps):
	"""Train only the RGB MLP with geometry frozen, then reset step count for the main loop."""
	t = tb.nerf.training
	n_density, n_rgb = tb.param_block_sizes()[:2]
	saved = {k: getattr(t, k) for k in (
		"c2f_steps", "rgb_blur_steps", "inv_s_floor_ramp_start", "depth_supervision_lambda",
		"sample_focal_plane_proportional_to_error", "sample_image_proportional_to_error",
	)}
	t.c2f_steps = 0
	t.depth_supervision_lambda = 0.0
	t.rgb_blur_steps = 0
	t.inv_s_floor_ramp_start += steps
	t.anneal_start = 0.0
	t.anneal_steps = steps
	t.sample_focal_plane_proportional_to_error = False
	t.sample_image_proportional_to_error = False
	t.freeze_density_grid = True
	tb.set_trainable_param_ranges([(n_density, n_density + n_rgb)])
	for step in range(steps):
		tb.frame()
		if (step + 1) % 500 == 0:
			print(f"rgb_step={step + 1} loss={tb.loss:.8f} inv_s={tb.neus_inv_s():.1f}", flush=True)
	tb.set_trainable_param_ranges([])
	for k, v in saved.items():
		setattr(t, k, v)
	t.freeze_density_grid = False
	t.anneal_start, t.anneal_steps = (0.0, t.c2f_steps) if t.c2f_steps > 0 else (1.0, steps)
	tb.start_main_loop()


def main_loop(tb, steps, depth_decay=None):
	for step in range(steps):
		if depth_decay:
			lam, start, end = depth_decay
			tb.nerf.training.depth_supervision_lambda = lam * (
				min(1.0, max(0.0, (end - step) / (end - start))) if end > start else float(step < end)
			)
		tb.frame()
		if (step + 1) % 500 == 0:
			print(f"main_step={step + 1} loss={tb.loss:.8f} inv_s={tb.neus_inv_s():.1f} fd_offset={tb.fd_offset():.3g}", flush=True)


def export_raw_mesh(tb, res, meta, out_path, block=None):
	mesh = marching_cubes_mesh(tb, res, block=block)
	vertices = to_raw_frame(mesh.vertices, np.array(meta["dense_center"]), meta["dense_radius"])
	if str(out_path).lower().endswith(".ply"):
		export_binary_ply(out_path, vertices, mesh.faces)
	else:
		mesh.vertices = vertices
		mesh.export(str(out_path))


def main():
	args = parse_args()
	scene, out = Path(args.scene).resolve(), Path(args.out).resolve()
	out.mkdir(parents=True, exist_ok=True)

	cfg = load_config(args.config)
	requested_vram = args.vram_mode if args.vram_mode is not None else cfg.get("vram_mode", "auto")
	vram_mode = resolve_vram_mode(args.vram_mode, cfg)
	mc_block = block_size_for_mode(vram_mode)
	print(f"[train] {format_vram_mode(vram_mode, requested_vram)} mc_block={mc_block}", flush=True)

	train_cfg = cfg.get("train", {})
	init_mode = train_cfg.get("init", "mesh")
	inside_out = bool(train_cfg.get("inside_out", False))
	if inside_out and init_mode != "sphere":
		raise ValueError("train.inside_out is only valid with train.init = 'sphere'")
	rgb_steps = int(train_cfg.get("rgb_steps", 2000))
	mesh_res = int(train_cfg.get("mesh_res", 2048))

	network = {k: v for k, v in cfg.items() if k not in ("prepare", "train", "cull", "vram_mode")}
	if train_cfg.get("appearance_embeddings", False):
		network.setdefault("n_latent_dims", 8)
	else:
		network.pop("n_latent_dims", None)
	network_path = out / "network.json"
	network_path.write_text(json.dumps(network, indent=2))

	main_steps = int(network["neus"]["main_steps"])
	bg_pretrain_steps = int(network.get("background", {}).get("pretrain_steps", 0))
	if init_mode == "sphere" or rgb_steps == 0:
		bg_pretrain_steps = 0

	tb = ngp.Testbed(ngp.TestbedMode.Nerf)
	tb.nerf.training.max_gpu_image_bytes = LOW_VRAM_MAX_GPU_IMAGE_BYTES if vram_mode == "low" else 0
	tb.load_training_data(str(scene))
	meta = json.loads((scene / "transforms.json").read_text())
	size = (int(meta["w"]), int(meta["h"]))
	tb.reload_network_from_file(str(network_path))
	tb.shall_train = True

	t = tb.nerf.training
	if t.depth_supervision_lambda > 0:
		load_da3_depth(tb, scene)

	cloud = None
	if init_mode == "points":
		cloud = depth_pixel_cloud(scene)
		print(f"points_cloud_size={len(cloud)}", flush=True)

	started = time.time()
	pretrain_loss = pretrain(tb, scene, init_mode, inside_out, cloud)
	del cloud
	pretrain_seconds = time.time() - started
	print(f"pretrain_seconds={pretrain_seconds:.3f} loss={pretrain_loss:.8f}", flush=True)

	if bg_pretrain_steps > 0:
		bg_started = time.time()
		bg_loss = tb.pretrain_background(bg_pretrain_steps)
		print(f"bg_pretrain_seconds={time.time() - bg_started:.3f} loss={bg_loss:.8f}", flush=True)

	export_raw_mesh(tb, PRETRAIN_MESH_RES, meta, out / "mesh_pretrain.ply", block=mc_block)
	ngp.free_temporary_memory()

	rgb_started = time.time()
	if rgb_steps > 0:
		rgb_stage(tb, rgb_steps)
	rgb_seconds = time.time() - rgb_started
	print(f"rgb_seconds={rgb_seconds:.3f}", flush=True)

	depth_start = network["neus"].get("depth_supervision_start", 0)
	depth_end = network["neus"].get("depth_supervision_end", 0)
	depth_decay = (t.depth_supervision_lambda, depth_start, depth_end) if depth_end else None

	with (out / "run_config.json").open("w") as f:
		json.dump({
			"scene": str(scene),
			"scene_name": meta.get("scene_name"),
			"config": str(Path(args.config).resolve()),
			"vram_mode": vram_mode,
			"w": size[0],
			"h": size[1],
			"init": init_mode,
			"inside_out": inside_out,
			"background": "background" in network,
			"rgb_steps": rgb_steps,
			"mesh_res": mesh_res,
			"main_steps": main_steps,
			"network_config": str(network_path),
		}, f, indent=2)

	main_start = time.time()
	main_loop(tb, main_steps, depth_decay)
	main_seconds = time.time() - main_start
	print(f"main_seconds={main_seconds:.3f} loss={tb.loss:.8f}", flush=True)

	tb.save_snapshot(str(out / "final.msgpack"), False, False)
	# Training is finished; release images, depth maps, error maps, and temporary arenas before rendering/MC.
	tb.free_training_data()

	tb.snap_to_pixel_centers = True
	n_views = len(meta["frames"])
	preview_views = sorted({v for v in (0, n_views // 3, (2 * n_views) // 3) if v < n_views})
	for view in preview_views:
		tb.set_camera_to_training_view(view)
		tb.nerf.rendering_extra_dims_from_training_view = view
		tb.render_mode = ngp.RenderMode.Normals
		save_image(out / f"normal_view{view}.png", tb.render(*size, RENDER_SPP, False))
		tb.render_mode = ngp.RenderMode.Shade
		save_image(out / f"rgb_view{view}.png", tb.render(*size, RENDER_SPP, False))

	ngp.free_temporary_memory()
	mesh_started = time.time()
	export_raw_mesh(tb, mesh_res, meta, out / "mesh.ply", block=mc_block)
	mesh_seconds = time.time() - mesh_started
	print(f"mesh_seconds={mesh_seconds:.3f}", flush=True)
	print(f"total_seconds={time.time() - started:.3f}", flush=True)
	print("DONE", flush=True)


if __name__ == "__main__":
	main()
