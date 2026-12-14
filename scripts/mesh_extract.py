# Above BLOCK samples per axis one grid does not fit in GPU memory, so blocks are meshed and stitched by lattice edge.

import numpy as np
import pyngp as ngp
import trimesh

BLOCK = 512  # samples per axis per block in full-VRAM mode; marching_cubes rounds up to a multiple of 16
LOW_VRAM_BLOCK = 272  # 8 tiles/axis at 2048 (vs 9 at 256), ~6.7x smaller workspace (~322 MiB vs ~2.15 GiB)


def block_size_for_mode(vram_mode="full"):
	return LOW_VRAM_BLOCK if vram_mode == "low" else BLOCK


def save_marching_cubes_mesh(tb, path, res, block=None):
	"""Writes the SDF's zero level set on a res^3 grid over the render aabb to path, in ngp world space."""
	block = BLOCK if block is None else block
	if res <= block:
		tb.compute_and_save_marching_cubes_mesh(str(path), [res] * 3, thresh=0.0)
		return
	marching_cubes_mesh(tb, res, block=block).export(str(path))


def marching_cubes_mesh(tb, res, block=None):
	"""Trimesh of the SDF's zero level set on a res^3 grid over the render aabb, in ngp world space."""
	block = BLOCK if block is None else block
	if res <= block:
		mesh = tb.compute_marching_cubes_mesh(resolution=[res] * 3, thresh=0.0, geometry_only=True)
		vertices = np.asarray(mesh["V"], np.float32)
		faces = np.asarray(mesh["F"], np.int64)
	else:
		vertices, faces = tiled_marching_cubes(tb, res, block=block)
	# As save_mesh (marching_cubes.cu): network space (y, z, x) -> ngp world, and the face winding reversed.
	d = tb.nerf.training.dataset
	vertices = (vertices[:, [2, 0, 1]] - np.array(d.offset)) / d.scale
	return trimesh.Trimesh(vertices, faces[:, ::-1], process=False)


def tiled_marching_cubes(tb, res, block=BLOCK):
	"""(vertices in network space, faces) of the res^3 grid spanning the render aabb (in render_aabb_to_local's frame)."""
	lo, hi = np.array(tb.render_aabb.min, np.float64), np.array(tb.render_aabb.max, np.float64)
	to_local = np.array(tb.render_aabb_to_local, np.float64)
	cell = (hi - lo) / (res - 1)
	cubes, step = res - 1, block - 1
	# Block b owns cubes [b * step, (b + 1) * step); the last block starts early so it stays block samples wide.
	tiles = [(min(s, cubes - step), s, min(s + step, cubes)) for s in range(0, cubes, step)]

	keys, positions, face_keys = [], [], []
	try:
		for sx, ox0, ox1 in tiles:
			for sy, oy0, oy1 in tiles:
				for sz, oz0, oz1 in tiles:
					start = np.array([sx, sy, sz])
					# An explicit aabb argument would drop render_aabb_to_local, so each block is set as the render aabb.
					tb.render_aabb = ngp.BoundingBox(lo + start * cell, lo + (start + step) * cell)
					mesh = tb.compute_marching_cubes_mesh(resolution=[block] * 3, thresh=0.0, geometry_only=True)
					v, f = np.asarray(mesh["V"], np.float64), np.asarray(mesh["F"], np.int64)
					if len(f) == 0:
						continue
					g = (v @ to_local.T - lo) / cell  # global lattice coordinates
					cube = np.floor(g[f].mean(1)).astype(np.int64)
					own = np.all((cube >= [ox0, oy0, oz0]) & (cube < [ox1, oy1, oz1]), axis=1)
					f = f[own]
					if len(f) == 0:
						continue
					used = np.unique(f)
					k = lattice_edge_keys(g[used], res)
					remap = np.zeros(len(v), np.int64)
					remap[used] = np.arange(len(used))
					keys.append(k)
					positions.append(v[used])
					face_keys.append(k[remap[f]])
	finally:
		tb.render_aabb = ngp.BoundingBox(lo, hi)

	if not keys:
		return np.zeros((0, 3), dtype=np.float32), np.zeros((0, 3), dtype=np.int64)
	keys = np.concatenate(keys)
	unique, first = np.unique(keys, return_index=True)
	vertices = np.concatenate(positions)[first]
	faces = np.searchsorted(unique, np.concatenate(face_keys))
	faces = faces[(faces[:, 0] != faces[:, 1]) & (faces[:, 1] != faces[:, 2]) & (faces[:, 0] != faces[:, 2])]
	return vertices.astype(np.float32), faces.astype(np.int64)


def lattice_edge_keys(g, res):
	"""One int64 per marching-cubes vertex naming the lattice edge it lies on, the same in every block that makes it.
	A vertex within 1% of a cell of a lattice point is keyed to that point, so the blocks agree near corners."""
	r = np.rint(g)
	d = np.abs(g - r)
	axis = d.argmax(1)
	corner = d.max(1) < 0.01
	idx = r.astype(np.int64)
	rows = np.flatnonzero(~corner)
	idx[rows, axis[rows]] = np.floor(g[rows, axis[rows]]).astype(np.int64)
	code = np.where(corner, 3, axis)
	n = res + 1
	return ((idx[:, 0] * n + idx[:, 1]) * n + idx[:, 2]) * 4 + code
