# Above BLOCK samples per axis one grid does not fit in GPU memory, so blocks are meshed and stitched by lattice edge.

import numpy as np
import pyngp as ngp
import trimesh

BLOCK = 528  # samples per axis per block in full-VRAM mode (4^3=64 tiles at 2048 vs 5^3=125 at 512)
LOW_VRAM_BLOCK = 272  # 8 tiles/axis at 2048 (vs 9 at 256), ~6.7x smaller workspace (~322 MiB vs ~2.15 GiB)


def block_size_for_mode(vram_mode="full"):
	return LOW_VRAM_BLOCK if vram_mode == "low" else BLOCK


def export_binary_ply(path, vertices, faces):
	"""Write a binary little-endian PLY mesh directly (same schema as trimesh.export, much faster for large meshes)."""
	verts = np.ascontiguousarray(vertices, dtype="<f4")
	faces_i32 = np.ascontiguousarray(faces, dtype="<i4")
	header = (
		"ply\n"
		"format binary_little_endian 1.0\n"
		f"element vertex {len(verts)}\n"
		"property float x\n"
		"property float y\n"
		"property float z\n"
		f"element face {len(faces_i32)}\n"
		"property list uchar int vertex_indices\n"
		"end_header\n"
	).encode("ascii")
	face_dtype = np.dtype([("n", "<u1"), ("idx", "<i4", (3,))])
	chunk_rows = 4_000_000
	with open(str(path), "wb") as f:
		f.write(header)
		verts.tofile(f)
		for offset in range(0, len(faces_i32), chunk_rows):
			sub = faces_i32[offset:offset + chunk_rows]
			buf = np.empty(len(sub), dtype=face_dtype)
			buf["n"] = 3
			buf["idx"] = sub
			buf.tofile(f)


def save_marching_cubes_mesh(tb, path, res, block=None):
	"""Writes the SDF's zero level set on a res^3 grid over the render aabb to path, in ngp world space."""
	block = BLOCK if block is None else block
	if res <= block:
		tb.compute_and_save_marching_cubes_mesh(str(path), [res] * 3, thresh=0.0)
		return
	mesh = marching_cubes_mesh(tb, res, block=block)
	if str(path).lower().endswith(".ply"):
		export_binary_ply(path, mesh.vertices, mesh.faces)
	else:
		mesh.export(str(path))


def marching_cubes_mesh(tb, res, block=None):
	"""Trimesh of the SDF's zero level set on a res^3 grid over the render aabb, in ngp world space."""
	block = BLOCK if block is None else block
	if res <= block:
		mesh = tb.compute_marching_cubes_mesh(resolution=[res] * 3, thresh=0.0, geometry_only=True)
		vertices = np.asarray(mesh["V"], np.float32)
		faces = np.asarray(mesh["F"], np.int32)
	else:
		vertices, faces = tiled_marching_cubes(tb, res, block=block)
	# As save_mesh (marching_cubes.cu): network space (y, z, x) -> ngp world, and the face winding reversed.
	d = tb.nerf.training.dataset
	vertices = (vertices[:, [2, 0, 1]] - np.asarray(d.offset, np.float32)) / np.float32(d.scale)
	return trimesh.Trimesh(vertices, faces[:, ::-1], process=False)


def tiled_marching_cubes(tb, res, block=BLOCK):
	"""(vertices in network space, faces) of the res^3 grid spanning the render aabb (in render_aabb_to_local's frame)."""
	mesh = tb.compute_tiled_marching_cubes_mesh(int(res), int(block), 0.0)
	return np.asarray(mesh["V"], np.float32), np.asarray(mesh["F"], np.int32)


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
