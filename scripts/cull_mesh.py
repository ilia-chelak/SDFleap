#!/usr/bin/env python3

# Cull a mesh to the faces the training cameras see, as TSDF fusion of rendered depth
# (2DGS, PGSR, GeoSVR) does by construction. A face survives if, in >= 1 view, it is the
# first hit at >= 1 pixel center, or its centroid lies at most --depth_tol behind the first
# hit at the pixel center of the pixel it projects into. The depth test keeps faces smaller
# than a pixel that no pixel center hits; hidden geometry within --depth_tol behind a seen
# surface survives too, as within TSDF's truncation band. With --masks the pixel must also
# be inside the image's alpha mask (>= 0.5), as PGSR/GeoSVR mask the depth they fuse.
# Unless --no_hull, a face also needs all its vertices inside the alpha mask, dilated by a disk
# of radius 24 px, in every view that has them in frame: 2DGS's eval cull (a visual hull).
# --largest_component then keeps the component with the most faces, as their --num_cluster 1.
# --mask_min_frac f instead of the hull test needs a face seen inside the --mask_dilate px dilated alpha mask
# in >= f of the views that see it.

import argparse
import json
import os
import sys

import numpy as np
import trimesh
from PIL import Image
from scipy.ndimage import distance_transform_edt
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "build"))
import pyngp as ngp  # noqa: E402
from nerf_frame import UNCYCLE  # noqa: E402


def parse_args():
	parser = argparse.ArgumentParser(description="Keep the faces of a mesh that the scene's training cameras see.")
	parser.add_argument("--mesh", required=True, help="PLY in ngp world space (marching cubes output), or the raw COLMAP frame with --raw_frame.")
	parser.add_argument("--scene", required=True, help="Scene directory holding transforms.json.")
	parser.add_argument("--out", required=True, help="Output PLY.")
	parser.add_argument("--masks", action="store_true", help="Count only hits at pixels inside the image alpha.")
	parser.add_argument("--depth_tol", type=float, default=0.004, help="Depth test tolerance, ngp world units (0.004 is ~1 mm on DTU).")
	parser.add_argument("--no_hull", action="store_true", help="Skip the visual hull test (2DGS's disk(24)-dilated masks in every view).")
	parser.add_argument("--min_views", type=int, default=1, help="Keep faces visible in at least this many views.")
	parser.add_argument("--largest_component", action="store_true", help="Then keep only the component with the most faces.")
	parser.add_argument("--mask_min_frac", type=float, default=0.0,
	                    help="Fraction of the views seeing a face that must see it inside the dilated alpha mask; > 0 skips the hull test. 0: off.")
	parser.add_argument("--mask_dilate", type=int, default=4, help="Alpha mask dilation of --mask_min_frac, px.")
	parser.add_argument("--raw_frame", action="store_true",
	                    help="The mesh and the output are in the scan's raw COLMAP frame (reconstruct.py's mesh.ply / mesh_raw.ply).")
	return parser.parse_args()


def full_res_meta(scene_dir):
	"""transforms.json at the size of the full-resolution images/ files, however small the scene's training images are."""
	with open(os.path.join(scene_dir, "transforms.json")) as f:
		meta = json.load(f)
	for frame in meta["frames"]:
		frame["file_path"] = os.path.join("images", os.path.basename(frame["file_path"]))
	with Image.open(os.path.join(scene_dir, meta["frames"][0]["file_path"])) as im:
		w, h = im.size
	sx, sy = w / meta["w"], h / meta["h"]
	meta.update(w=w, h=h, fl_x=meta["fl_x"] * sx, cx=meta["cx"] * sx, fl_y=meta["fl_y"] * sy, cy=meta["cy"] * sy)
	return meta


def dilate_mask(alpha, dilation):
	"""alpha >= 128 dilated by a disk of radius dilation px."""
	mask = alpha >= 128
	if dilation <= 0 or not mask.any():
		return mask
	return distance_transform_edt(~mask) <= dilation


def view_counts(vertices, faces, scene_dir, masks, depth_tol, mask_dilate=None):
	"""Per face, the number of views in which (inside the alpha mask, with masks) it is the first hit at a
	pixel center, or its centroid's pixel has a first hit at most depth_tol in front of it. With mask_dilate,
	also the number of those views where that pixel is inside the mask_dilate px dilated alpha mask."""
	meta = full_res_meta(scene_dir)
	w, h = meta["w"], meta["h"]

	# transforms.json cameras look down -z with +y up, in the frame marching cubes writes.
	u, v = np.meshgrid(np.arange(w) + 0.5, np.arange(h) + 0.5)
	dirs_cam = np.stack([(u - meta["cx"]) / meta["fl_x"], -(v - meta["cy"]) / meta["fl_y"], -np.ones_like(u)], -1).reshape(-1, 3)

	triangles = vertices[faces].astype(np.float64)
	normals = np.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0])
	centroids = triangles.mean(1)

	tracer = ngp.MeshTracer(vertices, faces)
	counts = np.zeros(len(faces), dtype=np.int32)
	mask_counts = np.zeros(len(faces), dtype=np.int32)
	for frame in meta["frames"]:
		c2w = np.array(frame["transform_matrix"])
		origin = c2w[:3, 3]
		dirs = dirs_cam @ c2w[:3, :3].T
		ids = tracer.trace(np.broadcast_to(origin, dirs.shape), dirs)

		# Depth buffer: the ray parameter at the hit face's plane, which is camera depth since dirs_cam z = -1.
		hit = np.flatnonzero(ids >= 0)
		hit_normals = normals[ids[hit]]
		depth = np.full(w * h, np.inf)
		depth[hit] = ((triangles[ids[hit], 0] - origin) * hit_normals).sum(1) / (dirs[hit] * hit_normals).sum(1)

		# Each face centroid's pixel and camera depth.
		w2c = np.linalg.inv(c2w)
		p = centroids @ w2c[:3, :3].T + w2c[:3, 3]
		front = np.flatnonzero(p[:, 2] < 0)
		p = p[front]
		z = -p[:, 2]
		ix = np.floor(meta["fl_x"] * p[:, 0] / z + meta["cx"])
		iy = np.floor(-meta["fl_y"] * p[:, 1] / z + meta["cy"])
		inside = (ix >= 0) & (ix < w) & (iy >= 0) & (iy < h)
		front, z = front[inside], z[inside]
		pixel = (iy[inside] * w + ix[inside]).astype(np.int64)
		seen = z <= depth[pixel] + depth_tol

		if mask_dilate is not None:
			dilated = dilate_mask(np.asarray(Image.open(os.path.join(scene_dir, frame["file_path"])))[..., 3], mask_dilate).reshape(-1)
			in_mask = np.zeros(len(faces), dtype=bool)
			in_mask[ids[(ids >= 0) & dilated]] = True
			in_mask[front[seen & dilated[pixel]]] = True
			mask_counts += in_mask
		if masks:
			in_mask = np.asarray(Image.open(os.path.join(scene_dir, frame["file_path"])))[..., 3].reshape(-1) >= 128
			ids = ids[in_mask]
			seen &= in_mask[pixel]
		visible = np.zeros(len(faces), dtype=bool)
		visible[ids[ids >= 0]] = True
		visible[front[seen]] = True
		counts += visible
	return counts if mask_dilate is None else (counts, mask_counts)


def hull_faces(vertices, faces, scene_dir, dilation=24):
	"""Bool per face: every vertex is inside the alpha mask, dilated by a disk of radius dilation px,
	in every view where it projects into the image."""
	meta = full_res_meta(scene_dir)
	w, h = meta["w"], meta["h"]
	inside = np.ones(len(vertices), dtype=bool)
	for frame in meta["frames"]:
		w2c = np.linalg.inv(np.array(frame["transform_matrix"]))
		p = vertices.astype(np.float64) @ w2c[:3, :3].T + w2c[:3, 3]
		z = -p[:, 2]
		ix = np.floor(meta["fl_x"] * p[:, 0] / z + meta["cx"])
		iy = np.floor(-meta["fl_y"] * p[:, 1] / z + meta["cy"])
		in_frame = (z > 0) & (ix >= 0) & (ix < w) & (iy >= 0) & (iy < h)
		mask = np.asarray(Image.open(os.path.join(scene_dir, frame["file_path"])))[..., 3] >= 128
		dilated = distance_transform_edt(~mask) <= dilation
		inside[in_frame] &= dilated[iy[in_frame].astype(np.int64), ix[in_frame].astype(np.int64)]
	return inside[faces].all(1)


def largest_component(faces):
	"""Bool per face: in the vertex-connected component with the most faces."""
	n_vertices = faces.max() + 1
	edges = np.concatenate([faces[:, [0, 1]], faces[:, [1, 2]]])
	graph = coo_matrix((np.ones(len(edges)), (edges[:, 0], edges[:, 1])), shape=(n_vertices, n_vertices))
	_, labels = connected_components(graph, directed=False)
	face_labels = labels[faces[:, 0]]
	return face_labels == np.bincount(face_labels).argmax()


def cull(mesh, scene_dir, masks, keep_largest_component, depth_tol=0.004, hull=True, min_views=1, mask_min_frac=0.0, mask_dilate=4):
	"""Culled copy of a trimesh in ngp world space; prints the face count after each step."""
	if not np.isfinite(mask_min_frac) or not (0.0 <= mask_min_frac <= 1.0):
		raise ValueError(f"--mask_min_frac must be in [0, 1], got {mask_min_frac}")
	if masks and mask_min_frac > 0:
		raise ValueError("Cannot combine --masks with --mask_min_frac > 0")
	vertices, faces = np.asarray(mesh.vertices, dtype=np.float32), np.asarray(mesh.faces, dtype=np.uint32)
	if mask_min_frac > 0:
		counts, mask_counts = view_counts(vertices, faces, scene_dir, masks, depth_tol, mask_dilate)
		keep = counts >= max(min_views, 1)
		keep[keep] = mask_counts[keep] / counts[keep] >= mask_min_frac
	else:
		keep = view_counts(vertices, faces, scene_dir, masks, depth_tol) >= min_views
	print(f"faces: {len(keep)} -> visible{' in masks' if masks else ''} in >= {min_views} views {keep.sum()}", end="")
	if mask_min_frac > 0:
		print(f" (and in {mask_dilate} px dilated masks in >= {mask_min_frac} of them)", end="")
	if hull and mask_min_frac == 0:
		keep &= hull_faces(vertices, faces, scene_dir)
		print(f" -> in hull {keep.sum()}", end="")
	if keep_largest_component and keep.any():
		kept = np.flatnonzero(keep)
		keep[kept[~largest_component(mesh.faces[kept])]] = False
		print(f" -> largest component {keep.sum()}", end="")
	print()
	if not keep.any():
		raise RuntimeError("Cull removed all faces")

	culled = mesh.copy()
	culled.update_faces(keep)
	culled.remove_unreferenced_vertices()
	return culled


if __name__ == "__main__":
	args = parse_args()
	mesh = trimesh.load(args.mesh, process=False)
	if not isinstance(mesh, trimesh.Trimesh) or len(mesh.faces) == 0:
		raise RuntimeError("Empty mesh (no faces to cull)")
	if args.raw_frame:
		with open(os.path.join(args.scene, "transforms.json")) as f:
			meta = json.load(f)
		center, radius = np.array(meta["dense_center"]), meta["dense_radius"]
		mesh.vertices = (np.asarray(mesh.vertices, dtype=np.float64) - center) / radius @ UNCYCLE.T
	culled = cull(mesh, args.scene, args.masks, args.largest_component, args.depth_tol, not args.no_hull,
	              min_views=args.min_views, mask_min_frac=args.mask_min_frac, mask_dilate=args.mask_dilate)
	if args.raw_frame:
		culled.vertices = culled.vertices @ UNCYCLE * radius + center
	culled.export(args.out)
