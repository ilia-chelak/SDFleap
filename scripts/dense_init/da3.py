#!/usr/bin/env python3

# Runs DA3 pose-conditioned depth on a COLMAP scan and writes depth maps (COLMAP stereo format):
#   stereo/depth_maps/     confidence-filtered (0 = no depth)
#   stereo/raw_depth_maps/ unfiltered (inf = sky / masked background)
# Optionally builds a multi-view consistent point cloud (depth_points.ply) used for cloud bounds.

import argparse
import math
import os
import sys
import time

import numpy as np
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from nerf_frame import load_colmap_sparse, sparse_dir, write_ply

MAX_DEPTH_STEP = 0.02
STRIDE, NEIGHBORS, MIN_VIEWS, DEPTH_TOL, NORMAL_DEG = 4, 20, 3, 0.01, 10.0
SKY_CONF = 1.01


def parse_args():
	parser = argparse.ArgumentParser(description="DA3 depth maps and optional consistent cloud in the scan's COLMAP frame.")
	parser.add_argument("--colmap_sparse_dir", required=True, help="Scan root with sparse/0/{cameras,images}.txt and images/")
	parser.add_argument("--output_dir", required=True, help="Scene output dir; writes da3_colmap_workspace/.")
	parser.add_argument("--checkpoint", default="depth-anything/DA3-GIANT-1.1")
	parser.add_argument("--process_res", type=int, default=504)
	parser.add_argument("--chunk_size", type=int, default=64,
	                     help="Views per DA3 inference call; splits into ceil(views/chunk_size) even chunks.")
	parser.add_argument("--conf_thresh_percentile", type=float, default=40.0,
	                     help="Per-chunk adaptive confidence percentile below which depth is discarded.")
	mask = parser.add_mutually_exclusive_group()
	mask.add_argument("--alpha_mask", action="store_true",
	                  help="Drop depth where image alpha < 0.5 and set raw depth to inf (sky) for RGBA images.")
	mask.add_argument("--mask_bounds", action="store_true",
	                  help="Keep the unmasked depth maps, but build depth_points.ply (the scene bounds) only from the "
	                       "unfiltered depth where image alpha >= 0.5, for RGBA images. Excludes --reuse_depth.")
	parser.add_argument("--no_cloud", action="store_true",
	                     help="Skip building depth_points.ply (not needed for benchmark bounds).")
	parser.add_argument("--reuse_depth", action="store_true",
	                     help="Skip DA3 inference and reuse existing depth_maps/ (raw_depth_maps/ must already exist).")
	args = parser.parse_args()
	if args.mask_bounds and args.reuse_depth:
		parser.error("--mask_bounds needs the unfiltered DA3 depth, which --reuse_depth does not have")
	return args


def read_map(path):
	with open(path, "rb") as f:
		header = b""
		while header.count(b"&") < 3:
			ch = f.read(1)
			if not ch or len(header) > 128:
				raise ValueError(f"truncated or invalid COLMAP depth map header: {path}")
			header += ch
		width, height, channels = (int(value) for value in header.decode().split("&")[:3])
		data = np.fromfile(f, dtype=np.float32)
	expected = channels * height * width
	if data.size != expected:
		raise ValueError(f"truncated COLMAP depth map {path}: expected {expected} floats, got {data.size}")
	return data.reshape(channels, height, width).transpose(1, 2, 0)


def write_map(path, data):
	height, width, channels = data.shape
	with open(path, "wb") as f:
		f.write(f"{width}&{height}&{channels}&".encode())
		data.transpose(2, 0, 1).astype(np.float32).tofile(f)


def alpha_cut(view, depth, K, fill=0.0):
	"""Return depth with `fill` where image alpha < 0.5."""
	with Image.open(view["path"]) as im:
		if im.mode != "RGBA":
			raise ValueError(f"--alpha_mask and --mask_bounds need RGBA images; {view['path']} is {im.mode}")
		alpha = np.asarray(im)[..., 3]
	rows, cols = depth.shape
	Ki = view["K"]
	u = ((np.arange(cols) + 0.5 - K[0, 2]) / K[0, 0] * Ki[0, 0] + Ki[0, 2]).astype(int).clip(0, alpha.shape[1] - 1)
	v = ((np.arange(rows) + 0.5 - K[1, 2]) / K[1, 1] * Ki[1, 1] + Ki[1, 2]).astype(int).clip(0, alpha.shape[0] - 1)
	return np.where(alpha[v][:, u] >= 128, depth, fill).astype(np.float32)


def back_project(depth, K, max_depth_step):
	"""Camera-space points, normals (flipped toward camera), and validity mask for a batch of depth maps (N, H, W)."""
	import torch
	fx, fy, cx, cy = (K[:, a, b][:, None, None] for a, b in ((0, 0), (1, 1), (0, 2), (1, 2)))
	rows, cols = depth.shape[1:]
	u = (torch.arange(cols, device=depth.device) + 0.5 - cx) / fx
	v = (torch.arange(rows, device=depth.device)[:, None] + 0.5 - cy) / fy
	points = torch.stack([u * depth, v * depth, depth], dim=-1)

	normals = torch.cross(points.roll(-1, 2) - points.roll(1, 2), points.roll(-1, 1) - points.roll(1, 1), dim=-1)
	normals = normals / normals.norm(dim=-1, keepdim=True).clamp_min(1e-12)
	normals = torch.where(((normals * points).sum(-1) > 0)[..., None], -normals, normals)

	valid = depth > 0
	valid[:, :, [0, -1]] = False
	valid[:, [0, -1]] = False
	mid = depth[:, :, 1:-1]
	valid[:, :, 1:-1] &= ((depth[:, :, 2:] - mid).abs() < max_depth_step * mid) & (depth[:, :, 2:] > 0) & (depth[:, :, :-2] > 0)
	mid = depth[:, 1:-1]
	valid[:, 1:-1] &= ((depth[:, 2:] - mid).abs() < max_depth_step * mid) & (depth[:, 2:] > 0) & (depth[:, :-2] > 0)
	return points, normals, valid


def covisible_views(sparse, names, colmap_views, n_neighbors):
	"""Per view, the n_neighbors views sharing the most SfM points; falls back to nearest camera centers if points3D.txt is empty."""
	k = min(n_neighbors, len(names) - 1)
	pts_path = os.path.join(sparse, "points3D.txt")
	tracks = []
	if os.path.exists(pts_path):
		with open(pts_path) as f:
			for line in f:
				if line.strip() and line[0] != "#":
					tracks.append(line.split()[8::2])
	if tracks:
		from scipy.sparse import csr_matrix
		position = {name: i for i, name in enumerate(names)}
		index = {}
		with open(os.path.join(sparse, "images.txt")) as f:
			lines = [line for line in f if not line.startswith("#")]
		for line in lines[::2]:
			if line.strip():
				fields = line.split()
				index[int(fields[0])] = position[" ".join(fields[9:])]
		lut = np.full(max(index) + 1, -1)
		lut[list(index)] = list(index.values())
		lengths = np.fromiter((len(track) for track in tracks), np.int64, len(tracks))
		images = lut[np.array([image for track in tracks for image in track], dtype=np.int64)]
		A = csr_matrix((np.ones(len(images), np.float32), (np.repeat(np.arange(len(tracks)), lengths), images)),
		               shape=(len(tracks), len(names)))
		A.data[:] = 1
		shared = (A.T @ A).toarray()
		np.fill_diagonal(shared, -1)
		return np.argsort(-shared, axis=1, kind="stable")[:, :k]

	# Fallback when no sparse 3D tracks exist: pick nearest cameras by Euclidean distance.
	centers = np.stack([-colmap_views[name]["R"].T @ colmap_views[name]["t"] for name in names])
	dists = np.linalg.norm(centers[:, None] - centers[None, :], axis=-1)
	np.fill_diagonal(dists, np.inf)
	return np.argsort(dists, axis=1, kind="stable")[:, :k]


def consistent_points(args, names, colmap_views, depths):
	"""Multi-view consistent oriented depth points in the raw COLMAP frame."""
	import torch
	device = "cuda" if torch.cuda.is_available() else "cpu"
	n = len(names)
	D = torch.tensor(np.stack([depth for depth, _ in depths]), dtype=torch.float32, device=device)
	H, W = D.shape[1:]
	K = torch.tensor(np.stack([K for _, K in depths]), dtype=torch.float32, device=device)
	R = torch.tensor(np.stack([colmap_views[name]["R"] for name in names]), dtype=torch.float32, device=device)
	t = torch.tensor(np.stack([colmap_views[name]["t"] for name in names]), dtype=torch.float32, device=device)

	N = torch.empty(n, H, W, 3, dtype=torch.float16, device=device)
	for a in range(0, n, 64):
		_, normals, valid = back_project(D[a:a + 64], K[a:a + 64], MAX_DEPTH_STEP)
		N[a:a + 64] = ((normals * valid[..., None]) @ R[a:a + 64, None]).half()

	neighbors = torch.from_numpy(covisible_views(sparse_dir(args.colmap_sparse_dir), names, colmap_views, NEIGHBORS)).to(device)
	cos_min = math.cos(math.radians(NORMAL_DEG))

	rows, cols = torch.meshgrid(torch.arange(0, H, STRIDE, device=device), torch.arange(0, W, STRIDE, device=device), indexing="ij")
	z = D[:, rows, cols].flatten(1)
	view, sample = torch.nonzero(z > 0, as_tuple=True)
	j, i, z = rows.flatten()[sample], cols.flatten()[sample], z[view, sample]
	Kv = K[view]
	cam = torch.stack([z * (i + 0.5 - Kv[:, 0, 2]) / Kv[:, 0, 0], z * (j + 0.5 - Kv[:, 1, 2]) / Kv[:, 1, 1], z], dim=-1)
	points = ((cam - t[view])[:, None] @ R[view])[:, 0]
	normals = N[view, j, i].float()
	del cam, Kv, z, i, j

	votes = torch.ones(len(points), dtype=torch.int32, device=device)
	for k in range(neighbors.shape[1]):
		for start in range(0, len(points), 1 << 22):
			part = slice(start, start + (1 << 22))
			p, n_p, b = points[part], normals[part], neighbors[view[part], k]
			q = (R[b] @ p[..., None])[..., 0] + t[b]
			d = q[:, 2]
			Kb = K[b]
			col = torch.floor(Kb[:, 0, 0] * q[:, 0] / d + Kb[:, 0, 2])
			row = torch.floor(Kb[:, 1, 1] * q[:, 1] / d + Kb[:, 1, 2])
			inside = (d > 0) & (col >= 0) & (col < W) & (row >= 0) & (row < H)
			col = torch.where(inside, col, 0).long()
			row = torch.where(inside, row, 0).long()
			ref = torch.where(inside, D[b, row, col], 0)
			agree = (ref > 0) & ((d - ref).abs() <= DEPTH_TOL * ref)
			agree &= (n_p * N[b, row, col].float()).sum(-1) >= cos_min
			votes[part] += agree.int()
	keep = votes >= MIN_VIEWS
	return points[keep].cpu().numpy(), normals[keep].cpu().numpy()


def predict_depth(args, names, colmap_views):
	import torch
	from depth_anything_3.api import DepthAnything3

	model = DepthAnything3.from_pretrained(args.checkpoint)
	model = model.to("cuda" if torch.cuda.is_available() else "cpu")

	n_chunks = max(1, math.ceil(len(names) / args.chunk_size))
	base, extra = divmod(len(names), n_chunks)

	depths, raws = [], []
	start = 0
	seconds = 0.0
	for i in range(n_chunks):
		size = base + (1 if i < extra else 0)
		chunk = names[start:start + size]
		extrinsics, intrinsics, rgb_images = [], [], []
		for name in chunk:
			view = colmap_views[name]
			w2c = np.eye(4)
			w2c[:3, :3], w2c[:3, 3] = view["R"], view["t"]
			extrinsics.append(w2c)
			intrinsics.append(view["K"])
			rgb_images.append(np.asarray(Image.open(view["path"]))[..., :3])

		print(f"running DA3 pose-conditioned inference on views {start}-{start + len(chunk)} of {len(names)}...", flush=True)
		tic = time.perf_counter()
		prediction = model.inference(
			rgb_images,
			extrinsics=np.stack(extrinsics).astype(np.float32),
			intrinsics=np.stack(intrinsics).astype(np.float32),
			align_to_input_ext_scale=True,
			process_res=args.process_res,
		)

		conf_thresh = np.percentile(prediction.conf, args.conf_thresh_percentile)
		print(f"chunk depth {prediction.depth.shape}, adaptive conf threshold = {conf_thresh:.4f}", flush=True)

		for j in range(len(chunk)):
			depth = prediction.depth[j].copy()
			depth[~np.isfinite(depth) | (depth <= 0)] = 0.0
			raw = np.where(prediction.conf[j] < SKY_CONF, np.inf, depth)
			depth[prediction.conf[j] < conf_thresh] = 0.0
			depths.append((depth, prediction.intrinsics[j]))
			raws.append(raw)
		if torch.cuda.is_available():
			torch.cuda.synchronize()
		seconds += time.perf_counter() - tic
		start += size
	print(f"[prep-time] da3_inference_s={seconds:.2f}", flush=True)
	del model
	torch.cuda.empty_cache()
	return depths, raws


if __name__ == "__main__":
	args = parse_args()

	workspace = os.path.join(args.output_dir, "da3_colmap_workspace")
	stereo_dir = os.path.join(workspace, "stereo")
	cloud_path = os.path.join(workspace, "depth_points.ply")

	colmap_views = load_colmap_sparse(args.colmap_sparse_dir)
	names = sorted(colmap_views)

	os.makedirs(os.path.join(stereo_dir, "depth_maps"), exist_ok=True)
	for name, target in (("images", args.colmap_sparse_dir), ("sparse", sparse_dir(args.colmap_sparse_dir))):
		link = os.path.join(workspace, name)
		if os.path.islink(link):
			os.unlink(link)
		if not os.path.exists(link):
			os.symlink(os.path.abspath(os.path.join(target, name) if name == "images" else target), link)

	if args.reuse_depth:
		depths = []
		for name in names:
			depth = read_map(os.path.join(stereo_dir, "depth_maps", f"{name}.geometric.bin"))[..., 0]
			K = colmap_views[name]["K"].copy()
			K[0] *= depth.shape[1] / colmap_views[name]["w"]
			K[1] *= depth.shape[0] / colmap_views[name]["h"]
			depths.append((depth, K))
	else:
		depths, raws = predict_depth(args, names, colmap_views)
		if args.alpha_mask:
			raws = [alpha_cut(colmap_views[name], raw, K, np.inf) for name, raw, (_, K) in zip(names, raws, depths)]
		os.makedirs(os.path.join(stereo_dir, "raw_depth_maps"), exist_ok=True)
		for name, raw in zip(names, raws):
			write_map(os.path.join(stereo_dir, "raw_depth_maps", f"{name}.geometric.bin"), raw[..., None])
	if args.alpha_mask:
		depths = [(alpha_cut(colmap_views[name], depth, K), K) for name, (depth, K) in zip(names, depths)]
	if args.alpha_mask or not args.reuse_depth:
		for name, (depth, _) in zip(names, depths):
			write_map(os.path.join(stereo_dir, "depth_maps", f"{name}.geometric.bin"), depth[..., None])

	if not args.no_cloud:
		cloud_depths = depths
		if args.mask_bounds:
			cloud_depths = [(alpha_cut(colmap_views[name], np.where(np.isfinite(raw), raw, 0), K), K) for name, raw, (_, K) in zip(names, raws, depths)]
			for name, (depth, _) in zip(names, cloud_depths):
				if not depth.any():
					print(f"WARNING: {name} has no depth inside its alpha mask (empty mask?)", flush=True)
		tic = time.perf_counter()
		points, normals = consistent_points(args, names, colmap_views, cloud_depths)
		print(f"[prep-time] consistency_s={time.perf_counter() - tic:.2f}", flush=True)
		write_ply(cloud_path, points, normals)
		print(f"{len(points)} consistent depth points -> {cloud_path}", flush=True)
