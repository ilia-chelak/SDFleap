#!/usr/bin/env python3

# Load the scene's Poisson mesh for SDF initialization.

import numpy as np
import open3d as o3d


# nerf_position_to_ngp (nerf_loader.h): network space is permute(p * scale + offset), permute(x,y,z) = (y,z,x)
CYCLE = np.array([
	[0.0, 1.0, 0.0],
	[0.0, 0.0, 1.0],
	[1.0, 0.0, 0.0],
])


def to_ngp(xyz, scale, offset):
	return (CYCLE @ (xyz * scale + np.asarray(offset)).T).T


def load_init_mesh(ply_path, scale, offset):
	"""(Vx3 float32 vertices, Fx3 uint32 faces) in network space, cropped to the unit cube as open3d's crop."""
	mesh = o3d.io.read_triangle_mesh(ply_path)
	n_faces = len(mesh.triangles)
	mesh.vertices = o3d.utility.Vector3dVector(to_ngp(np.asarray(mesh.vertices), scale, offset))
	mesh = mesh.crop(o3d.geometry.AxisAlignedBoundingBox(np.zeros(3), np.ones(3)))
	print(f"mesh init: {len(mesh.triangles)} of {n_faces} triangles kept (inside the unit cube)")
	return np.asarray(mesh.vertices, np.float32), np.asarray(mesh.triangles, np.uint32)
