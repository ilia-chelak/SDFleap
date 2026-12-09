#!/usr/bin/env python3

# COLMAP sparse IO, ply writing, and the instant-ngp frame conversion.

import os
import struct

import numpy as np
from plyfile import PlyData, PlyElement


def qvec2rotmat(qvec):
	return np.array([
		[
			1 - 2 * qvec[2] ** 2 - 2 * qvec[3] ** 2,
			2 * qvec[1] * qvec[2] - 2 * qvec[0] * qvec[3],
			2 * qvec[3] * qvec[1] + 2 * qvec[0] * qvec[2],
		],
		[
			2 * qvec[1] * qvec[2] + 2 * qvec[0] * qvec[3],
			1 - 2 * qvec[1] ** 2 - 2 * qvec[3] ** 2,
			2 * qvec[2] * qvec[3] - 2 * qvec[0] * qvec[1],
		],
		[
			2 * qvec[3] * qvec[1] - 2 * qvec[0] * qvec[2],
			2 * qvec[2] * qvec[3] + 2 * qvec[0] * qvec[1],
			1 - 2 * qvec[1] ** 2 - 2 * qvec[2] ** 2,
		],
	])

# nerf_position_to_ngp (nerf_loader.h): network space is permute(p * scale + offset),
# permute(x,y,z) = (y,z,x); poses/points are pre-multiplied by the inverse permutation.
UNCYCLE = np.array([
	[0.0, 0.0, 1.0],
	[1.0, 0.0, 0.0],
	[0.0, 1.0, 0.0],
])

# COLMAP cameras look down +z with +y down; ngp expects +y up, +z back.
CAMERA_FLIP = np.diag([1.0, -1.0, -1.0, 1.0])

SCALE = 0.5
OFFSET = [0.5, 0.5, 0.5]


def sparse_dir(scan_dir):
	path = os.path.join(scan_dir, "sparse", "0")
	return path if os.path.isdir(path) else os.path.join(scan_dir, "sparse")


def read_cameras(path):
	cameras = {}
	with open(path) as f:
		for line in f:
			line = line.strip()
			if not line or line.startswith("#"):
				continue
			els = line.split()
			model, params = els[1], [float(v) for v in els[4:]]
			if model == "PINHOLE":
				fx, fy, cx, cy = params
			elif model == "SIMPLE_PINHOLE":
				fx, cx, cy = params
				fy = fx
			elif model == "RADIAL":
				fx, cx, cy, k1, k2 = params
				if k1 != 0.0 or k2 != 0.0:
					raise ValueError(f"RADIAL camera has nonzero distortion (k1={k1}, k2={k2}); undistort the scan first")
				fy = fx
			else:
				raise ValueError(f"unsupported camera model {model}; undistort the scan first")
			cameras[int(els[0])] = (fx, fy, cx, cy, int(els[2]), int(els[3]))
	return cameras


def read_views(path, cameras):
	# Pairs of (pose line, POINTS2D line); blank POINTS2D lines must stay in the pairing.
	views = []
	with open(path) as f:
		lines = [l.strip() for l in f if not l.startswith("#")]
	for line in lines[::2]:
		if not line:
			continue
		els = line.split()
		qvec = np.array([float(v) for v in els[1:5]])
		tvec = np.array([float(v) for v in els[5:8]])
		views.append((qvec2rotmat(qvec), tvec, cameras[int(els[8])], " ".join(els[9:])))
	return views


def read_images_bin_names(path):
	"""Image names in images.bin record order, which is what fused.ply.vis indexes."""
	with open(path, "rb") as f:
		buf = f.read()
	n, = struct.unpack_from("<Q", buf, 0)
	off = 8
	names = []
	for _ in range(n):
		off += 4 + 8 * 7 + 4
		end = buf.index(b"\x00", off)
		names.append(buf[off:end].decode())
		off = end + 1
		n_points2d, = struct.unpack_from("<Q", buf, off)
		off += 8 + n_points2d * 24
	return names


def load_colmap_sparse(colmap_dir):
	sparse = sparse_dir(colmap_dir)
	views = read_views(os.path.join(sparse, "images.txt"), read_cameras(os.path.join(sparse, "cameras.txt")))
	return {name: {"R": rot, "t": tvec,
				   "K": np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1]], dtype=np.float64),
				   "w": width, "h": height,
				   "path": os.path.join(colmap_dir, "images", name)}
			for rot, tvec, (fx, fy, cx, cy, width, height), name in views}


def write_ply(path, points, normals):
	vertex = np.empty(len(points), dtype=[(name, "f4") for name in ("x", "y", "z", "nx", "ny", "nz")])
	for name, column in zip(("x", "y", "z"), points.T):
		vertex[name] = column
	for name, column in zip(("nx", "ny", "nz"), normals.T):
		vertex[name] = column

	os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
	PlyData([PlyElement.describe(vertex, "vertex")], byte_order="<").write(path)


def normalize_pose(rot, tvec, center, radius):
	"""COLMAP w2c (rot, tvec) -> ngp c2w, recentered/rescaled by center/radius."""
	w2c = np.eye(4)
	w2c[:3, :3], w2c[:3, 3] = rot, tvec
	c2w = np.linalg.inv(w2c)
	c2w[:3, 3] = (c2w[:3, 3] - center) / radius
	c2w = c2w @ CAMERA_FLIP
	c2w[:3, :] = UNCYCLE @ c2w[:3, :]
	return c2w


def read_point_cloud(ply_path):
	vertex = PlyData.read(ply_path)["vertex"]
	xyz = np.stack([vertex["x"], vertex["y"], vertex["z"]], -1).astype(np.float64)
	normals = np.stack([vertex["nx"], vertex["ny"], vertex["nz"]], -1).astype(np.float64)
	return xyz, normals


def bbox_aabb(xyz, margin=0.9):
	"""Center/radius of a dense point cloud's tight bbox, L-inf fit to the training cube (not L2, which
	underfills non-cubic boxes). No outlier trimming (the dense_init routes drop inconsistent points)."""
	lo, hi = xyz.min(0), xyz.max(0)
	center = (lo + hi) / 2.0
	radius = np.max((hi - lo) / 2.0) / margin
	return center, radius
