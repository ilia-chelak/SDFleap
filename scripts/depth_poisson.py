#!/usr/bin/env python3

# Init mesh (poisson.ply) from a scene's DA3 depth maps: depth points and normals -> PoissonRecon (screened, adaptive octree)
# with the seen-free mask's boundary as its --envelope, so no surface lies in space a view sees as free.

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import numpy as np
import torch
from plyfile import PlyData
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree
from skimage.measure import marching_cubes

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "dense_init"))
from config import VRAM_MODES, resolve_vram_mode
from da3 import MAX_DEPTH_STEP, back_project, read_map
from nerf_frame import UNCYCLE, load_colmap_sparse

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# Poisson domain: cube of half-width HALF centred at SHIFT (norm frame), the unit cube plus a margin (Neumann walls away from the cube).
# Off-centre and not dyadic, so that no envelope vertex lies on an octree node face (zero-area clipped pieces; unpatched PoissonRecon
# 18.76's Simplex::IsInterior reads an uninitialized index when all pieces in a node have zero area).
HALF, SHIFT = 1.07, np.sqrt(2) / 1000
# PoissonRecon --depth and --samplesPerNode; free votes from filtered depth or sky a seen-free cell needs
SCALES = {"object": dict(depth=9, samples_per_node=20, min_sure_votes=0),
          "large": dict(depth=10, samples_per_node=55, min_sure_votes=10)}
POISSON_BIN = os.path.join(ROOT, "build", "PoissonRecon", "Bin", "Linux", "PoissonRecon")  # setup.sh builds it
RES = 256  # seen-free mask cells per axis over the unit cube
MARGIN = 0.02  # free and behind margin around the depth, norm units
RAW_DELTA = 0.01  # pixels without filtered depth see free up to (1 - RAW_DELTA) * raw depth (inf = sky)
FREE_FRAC = 0.5  # seen-free needs free votes >= this share of free + behind votes
SKY_VOTES = 25  # a cell with this many sky votes is seen-free whatever its free share
CAM_FREE = 0.01  # depth samples within this radius of a camera centre move to its sphere
MIN_COMPONENT = 1000  # drop components with fewer triangles whose median distance to the samples exceeds COMPONENT_DIST
COMPONENT_DIST = 0.008


def to_unit(x):
	"""Norm frame -> PoissonRecon's [0,1]^3 domain (--scale 0)."""
	return (x - SHIFT) / (2 * HALF) + 0.5


def from_unit(u):
	return (u - 0.5) * (2 * HALF) + SHIFT


def load_views(scene, device):
	meta = json.load(open(os.path.join(scene, "transforms.json")))
	c, r = np.array(meta["dense_center"], dtype=np.float64), float(meta["dense_radius"])
	ws = os.path.join(scene, "da3_colmap_workspace")
	cams = load_colmap_sparse(ws)
	names = sorted(cams)

	def read(name):
		return [read_map(os.path.join(ws, "stereo", kind, name + ".geometric.bin"))[..., 0] for kind in ("depth_maps", "raw_depth_maps")]

	with ThreadPoolExecutor(16) as pool:
		maps = list(pool.map(read, names))
	views = []
	for name, (filt, raw) in zip(names, maps):
		cam, (h, w) = cams[name], filt.shape
		K = cam["K"].copy()
		K[0] *= w / cam["w"]
		K[1] *= h / cam["h"]
		views.append({"K": K, "R": cam["R"], "T": (cam["R"] @ c + cam["t"]) / r,
		              "filt": torch.from_numpy(filt / r).to(device), "raw": torch.from_numpy(raw / r).to(device)})
	return views


def depth_points(view, device=None):
	"""Norm-frame points and normals of the filtered depth."""
	dev = device or view["filt"].device
	depth = view["filt"].to(dev, non_blocking=True)
	K = torch.tensor(view["K"], dtype=torch.float32, device=dev)
	pts, normals, valid = (x[0] for x in back_project(depth[None], K[None], MAX_DEPTH_STEP))
	R = torch.tensor(view["R"], dtype=torch.float32, device=dev)
	T = torch.tensor(view["T"], dtype=torch.float32, device=dev)
	return (pts[valid] - T) @ R, normals[valid] @ R


def merged_points(views, depth, device=None, chunk_views=16):
	"""All views' depth points merged per finest octree cell (mean position, summed unit normals: PoissonRecon's own per-node
	accumulation, done here so it reads one sample per cell; its --confidence turns the normal length back into the weight)."""
	dev = device or views[0]["filt"].device
	m = 2 ** depth
	acc_keys, acc_sums = None, None
	keys, sums = [], []

	def flush():
		nonlocal acc_keys, acc_sums, keys, sums
		if not keys:
			return
		if acc_keys is not None:
			keys.insert(0, acc_keys)
			sums.insert(0, acc_sums)
		all_keys = torch.cat(keys)
		all_sums = torch.cat(sums)
		keys, sums = [], []
		unique, inverse = torch.unique(all_keys, return_inverse=True)
		acc = torch.zeros(len(unique), 7, device=dev, dtype=torch.float32).index_add_(0, inverse, all_sums)
		acc_keys, acc_sums = unique, acc

	for idx, view in enumerate(views):
		pts, normals = depth_points(view, device=dev)
		keep = ((pts - SHIFT).abs() < HALF).all(1)
		pts, normals = pts[keep], normals[keep]
		if len(pts) > 0:
			ijk = (to_unit(pts) * m).long().clamp(0, m - 1)
			keys.append((ijk[:, 0] * m + ijk[:, 1]) * m + ijk[:, 2])
			sums.append(torch.cat([pts, normals, torch.ones_like(pts[:, :1])], 1))
		if (idx + 1) % chunk_views == 0:
			flush()
	flush()
	if acc_sums is None:
		return torch.zeros((0, 6), device=dev, dtype=torch.float32)
	acc_sums[:, :3] /= acc_sums[:, 6:]
	return acc_sums[:, :6]


def free_mask(views, min_sure_votes, device=None):
	"""The seen-free mask, (RES, RES, RES) over the [-1, 1]^3 cube."""
	dev = device or views[0]["filt"].device
	o = (torch.arange(RES, device=dev) + 0.5) * (2 / RES) - 1
	centres = torch.stack(torch.meshgrid(o, o, o, indexing="ij"), -1).reshape(-1, 3)
	free, behind, sky, sure = (torch.zeros(RES ** 3, dtype=torch.int16, device=dev) for _ in range(4))
	for view in views:
		filt = view["filt"].to(dev, non_blocking=True)
		raw = view["raw"].to(dev, non_blocking=True)
		K = view["K"]
		h, w = filt.shape
		depth = torch.where(filt > 0, filt, (1 - RAW_DELTA) * raw)
		R = torch.tensor(view["R"], dtype=torch.float32, device=dev)
		T = torch.tensor(view["T"], dtype=torch.float32, device=dev)
		p = centres @ R.T + T
		d = p[:, 2]
		u = torch.floor(K[0, 0] * p[:, 0] / d + K[0, 2])
		v = torch.floor(K[1, 1] * p[:, 1] / d + K[1, 2])
		sel = ((d > 0) & (u >= 0) & (u < w) & (v >= 0) & (v < h)).nonzero().squeeze(1)
		d, pix = d[sel], (v[sel] * w + u[sel]).long()
		dc, df = depth.reshape(-1)[pix], filt.reshape(-1)[pix]
		in_front = d < dc - MARGIN
		free[sel] += in_front.short()
		sure[sel] += (in_front & ((df > 0) | torch.isinf(dc))).short()
		sky[sel] += torch.isinf(dc).short()
		behind[sel] += ((df > 0) & (d > df + MARGIN)).short()
	seen_free = (free >= FREE_FRAC * (free + behind).float()) | (sky >= SKY_VOTES)
	seen_free &= (free > 0) & (sure >= min_sure_votes)
	out = seen_free.reshape(RES, RES, RES).cpu()
	del centres, free, behind, sky, sure, seen_free
	if dev.type == "cuda":
		torch.cuda.empty_cache()
	return out


def camera_caps(views, points, radius, step):
	"""Frees the ball around each camera centre in the samples themselves: drops the samples inside it and puts samples on its sphere, normals
	toward the centre, in the directions of the dropped ones (a dent of this radius in the surface in front of the lens).
	The envelope cannot do it: PoissonRecon's erosion leaves every --baseDepth node near points without the outside constraint."""
	cams = np.stack([-view["R"].T @ view["T"] for view in views])
	dist, cam = cKDTree(cams).query(points[:, :3], distance_upper_bound=radius)
	inside = dist < radius
	k = int(np.ceil(4 * np.pi * radius ** 2 / step ** 2))  # Fibonacci sphere, one direction per step^2 of the sphere
	z = 1 - (2 * np.arange(k) + 1) / k
	phi = np.arange(k) * np.pi * (3 - np.sqrt(5))
	fib = np.stack([np.sqrt(1 - z ** 2) * np.cos(phi), np.sqrt(1 - z ** 2) * np.sin(phi), z], 1)
	dropped, cam = points[inside], cam[inside]
	dirs = dropped[:, :3] - cams[cam]
	bins = cam * k + cKDTree(fib).query(dirs / np.linalg.norm(dirs, axis=1, keepdims=True).clip(1e-12))[1]
	bins, inverse = np.unique(bins, return_inverse=True)
	weight = np.bincount(inverse, np.linalg.norm(dropped[:, 3:], axis=1)) / np.bincount(inverse)  # mean merged weight of the dropped samples
	d = fib[bins % k]
	caps = np.concatenate([cams[bins // k] + radius * d, -d * weight[:, None]], 1)
	caps = caps[cKDTree(cams).query(caps[:, :3])[0] > radius * (1 - 1e-6)]  # the boundary of the union of the balls
	return np.concatenate([points[~inside], caps])


def envelope(free, n):
	"""Closed mesh around the seen-free region, normals into it, norm frame. Space outside the cube counts as not free, so the solver
	sees no outside constraint there and the surface can reach the cube faces."""
	g = np.zeros((n + 2,) * 3, dtype=np.float32)
	g[1:-1, 1:-1, 1:-1] = free.cpu().numpy()
	verts, faces, _, _ = marching_cubes(g, 0.5)  # high = free: the default winding faces into the free side
	return (verts - 0.5) * (2 / n) - 1, faces


def clip_to_cube(verts, faces, eps=1e-5):
	"""Clips a triangle mesh to [-1,1]^3 (triangles split at the cube faces, cut vertices shared), so its borders lie on the cube faces."""
	for axis in range(3):
		for sign in (1, -1):
			d = sign * verts[:, axis] - 1
			snap = np.abs(d) < eps
			verts[snap, axis], d[snap] = sign, 0
			out = d[faces] > 0
			hit = out.any(1)
			if not hit.any():
				continue
			keep, sub, inside = faces[~hit], faces[hit], ~out[hit]
			k = inside.sum(1)
			one, two = sub[k == 1], sub[k == 2]
			rows = np.arange(len(one))[:, None]
			one = one[rows, (np.argmax(inside[k == 1], 1)[:, None] + np.arange(3)) % 3]  # inside vertex first
			rows = np.arange(len(two))[:, None]
			two = two[rows, (np.argmin(inside[k == 2], 1)[:, None] + 1 + np.arange(3)) % 3]  # outside vertex last
			edges = np.concatenate([one[:, [0, 1]], one[:, [0, 2]], two[:, [1, 2]], two[:, [0, 2]]])  # (inside, outside) pairs
			key, inv = np.unique(edges[:, 0].astype(np.int64) * len(verts) + edges[:, 1], return_inverse=True)
			a, b = key // len(verts), key % len(verts)
			t = d[a] / (d[a] - d[b])
			cut = verts[a] + t[:, None] * (verts[b] - verts[a])
			cut[:, axis] = sign
			idx = np.where(d[a] == 0, a, len(verts) + np.arange(len(key)))[inv.ravel()]
			i1, i2 = np.split(idx, [2 * len(one)])
			ab, ac = i1[:len(one)], i1[len(one):]
			bc, ca = i2[:len(two)], i2[len(two):]
			verts = np.concatenate([verts, cut])
			faces = np.concatenate([keep, np.stack([one[:, 0], ab, ac], 1), np.stack([two[:, 0], two[:, 1], bc], 1), np.stack([two[:, 0], bc, ca], 1)])
			faces = faces[(faces[:, 0] != faces[:, 1]) & (faces[:, 1] != faces[:, 2]) & (faces[:, 2] != faces[:, 0])]
	used = np.zeros(len(verts), dtype=bool)
	used[faces] = True
	return np.clip(verts[used], -1, 1), (np.cumsum(used) - 1)[faces]


def drop_floaters(verts, faces, samples, min_tris, dist):
	"""Drops connected components with fewer than min_tris triangles whose median vertex distance to the samples is over dist
	(single-view depth specks, closure bulging into free space). Components are closed or end on the cube faces: the rest stays closed."""
	n = len(verts)
	count, label = connected_components(coo_matrix((np.ones(faces.size), (faces.ravel(), np.roll(faces, 1, 1).ravel())), shape=(n, n)), directed=False)
	small = np.bincount(label[faces[:, 0]], minlength=count) < min_tris
	drop = np.zeros(count, dtype=bool)
	vid = np.nonzero(small[label])[0]
	if len(vid):
		d = cKDTree(samples).query(verts[vid], distance_upper_bound=2 * dist, workers=-1)[0]
		order = np.argsort(label[vid], kind="stable")
		comps, starts = np.unique(label[vid][order], return_index=True)
		for comp, part in zip(comps, np.split(d[order], starts[1:])):
			drop[comp] = np.median(part) > dist
	keep = ~drop[label[faces[:, 0]]]
	used = np.zeros(n, dtype=bool)
	used[faces[keep]] = True
	return verts[used], (np.cumsum(used) - 1)[faces[keep]]


def write_mesh(path, verts, faces):
	"""Binary little-endian PLY: float32 x,y,z vertices, uchar-count int32 triangle faces (plyfile's layout, without its per-face loop)."""
	face = np.empty(len(faces), dtype=[("n", "u1"), ("v", "<i4", (3,))])
	face["n"], face["v"] = 3, faces
	with open(path, "wb") as f:
		f.write(f"ply\nformat binary_little_endian 1.0\nelement vertex {len(verts)}\nproperty float x\nproperty float y\nproperty float z\n"
		        f"element face {len(faces)}\nproperty list uchar int vertex_indices\nend_header\n".encode())
		np.ascontiguousarray(verts, dtype="<f4").tofile(f)
		face.tofile(f)


def main():
	parser = argparse.ArgumentParser(description="Poisson init mesh from a scene's DA3 depth maps, kept out of seen-free space, in the nerf frame of its transforms.json.")
	parser.add_argument("--scene", required=True, help="Scene directory with transforms.json and da3_colmap_workspace/; writes <scene>/poisson.ply.")
	parser.add_argument("--scale", required=True, choices=SCALES, help="Preset: object (DTU) or large (Tanks and Temples, Mip-NeRF 360).")
	parser.add_argument("--vram-mode", choices=VRAM_MODES, default="auto",
	                    help="VRAM budget mode: 'auto' (low on <=16 GB GPUs, full on >16 GB), 'low' (12 GB), or 'full'.")
	args = parser.parse_args()
	vram_mode = resolve_vram_mode(args.vram_mode)
	scale = SCALES[args.scale]
	out = os.path.join(args.scene, "poisson.ply")
	tmp = out + ".tmp"
	os.makedirs(tmp, exist_ok=True)
	start = time.time()

	compute_dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
	# Keep per-view depth maps on CPU and stream each view onto GPU so VRAM stays O(1) in view count.
	views = load_views(args.scene, torch.device("cpu"))
	if torch.cuda.is_available():
		torch.cuda.synchronize()
	tic = time.perf_counter()  # loaded maps to final mesh: not the map reading or the mesh write
	chunk_views = 8 if vram_mode == "low" else 16
	pts_gpu = merged_points(views, scale["depth"], device=compute_dev, chunk_views=chunk_views)
	pts = pts_gpu.cpu().numpy().astype(np.float64)
	del pts_gpu
	if torch.cuda.is_available():
		torch.cuda.empty_cache()
	pts = camera_caps(views, pts, CAM_FREE, 2 * HALF / 2 ** scale["depth"])
	samples = pts[:, :3].copy()
	pts[:, :3] = to_unit(pts[:, :3])
	pts.astype(np.float32).tofile(os.path.join(tmp, "points.bnpts"))
	verts, faces = envelope(free_mask(views, scale["min_sure_votes"], device=compute_dev), RES)
	del views
	write_mesh(os.path.join(tmp, "envelope.ply"), to_unit(verts), faces)

	# Unbound, PoissonRecon's many small OpenMP loops (iso-surface extraction) run several times slower.
	subprocess.run([POISSON_BIN, "--in", os.path.join(tmp, "points.bnpts"), "--out", os.path.join(tmp, "poisson.ply"),
	                "--depth", str(scale["depth"]), "--scale", "0", "--confidence", "--samplesPerNode", str(scale["samples_per_node"]),
	                "--envelope", os.path.join(tmp, "envelope.ply"), "--envelopeDepth", str(int(round(np.log2(RES * HALF))))],
	               check=True, stdout=subprocess.DEVNULL, env=dict(os.environ, OMP_PROC_BIND="true"))
	ply = PlyData.read(os.path.join(tmp, "poisson.ply"), known_list_len={"face": {"vertex_indices": 3}})
	verts = np.stack([ply["vertex"][k] for k in "xyz"], 1).astype(np.float64)
	faces = ply["face"]["vertex_indices"].astype(np.int64)
	verts, faces = clip_to_cube(from_unit(verts), faces)
	verts, faces = drop_floaters(verts, faces, samples, MIN_COMPONENT, COMPONENT_DIST)
	print(f"[prep-time] poisson_s={time.perf_counter() - tic:.2f}")
	write_mesh(out, verts @ UNCYCLE.T, faces)
	shutil.rmtree(tmp)
	print(f"{len(faces)} triangles in {time.time() - start:.1f} s -> {out}")


if __name__ == "__main__":
	main()
