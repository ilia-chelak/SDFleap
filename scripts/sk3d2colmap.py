#!/usr/bin/env python3
"""Skoltech3D scene (tis_right, one lighting) -> COLMAP scan dir for SDFleap and baselines.

  python scripts/sk3d2colmap.py --root data/skoltech3d [scene ...]   (writes <root>/scans/<scene>)

- images/: the undistorted PNGs cropped 11 px off the right and 6 px off the top (2368x1952 -> 2357x1946), which puts the
  principal point at the image centre within 0.25 px (PGSR assumes cx = W/2, cy = H/2; DA3 assumes a centred one).
- sparse/known: dataset poses + calibration PINHOLE, in the IDR scale_mat frame (x_n = (x - c) / r), so
  `scan2nerf.py --bounds benchmark` uses the scale_mat sphere, as on DTU.
- sparse/0: COLMAP SIFT + exhaustive matching + point_triangulator on the fixed poses (bin + txt).
- norm.json: scale_mat centre/radius, the crop and the ground truth's bounds in the scale_mat frame, to map the
  ground truth into the same frame for the eval.
"""
import argparse
import json
import os
import sqlite3
import subprocess
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from PIL import Image
from plyfile import PlyData
from scipy.spatial.transform import Rotation

from sk3d_fetch import SCENES

CROP_RIGHT, CROP_TOP = 11, 6


def crop(args):
	src, dst = args
	with Image.open(src) as im:
		im.crop((0, CROP_TOP, im.width - CROP_RIGHT, im.height)).save(dst)


def colmap(*args):
	subprocess.run(["colmap", *args], check=True)


def convert(root, scene, out, light, cpu):
	t0 = time.time()
	img_src = os.path.join(root, "dataset", scene, "tis_right/rgb/undistorted", light)
	img_dir = os.path.join(out, "images")
	os.makedirs(img_dir, exist_ok=True)
	names = sorted(f for f in os.listdir(img_src) if f.endswith(".png"))
	with ProcessPoolExecutor(16) as ex:
		list(ex.map(crop, [(os.path.join(img_src, n), os.path.join(img_dir, n)) for n in names]))
	w, h = Image.open(os.path.join(img_dir, names[0])).size

	cam_line = [l.split() for l in open(os.path.join(root, "dataset/calibration/tis_right/rgb/cameras.txt")) if l.strip() and not l.startswith("#")][0]
	assert cam_line[1] == "PINHOLE"
	fx, fy, cx, cy = map(float, cam_line[4:8])
	cy -= CROP_TOP
	params = f"{fx},{fy},{cx},{cy}"

	sm = np.load(os.path.join(root, "addons", scene, "tis_right/rgb/idr_input/cameras.npz"))["scale_mat_0"]
	assert np.allclose(sm[:3, :3], sm[0, 0] * np.eye(3))
	c, r = sm[:3, 3], float(sm[0, 0])

	poses = {}
	lines = [l for l in open(os.path.join(root, "dataset", scene, "tis_right/rgb/images.txt")) if l.strip() and not l.startswith("#")]
	for l in lines:
		e = l.split()
		if len(e) >= 10 and e[9].endswith(".png"):
			q = np.array(list(map(float, e[1:5])))
			t = np.array(list(map(float, e[5:8])))
			R = Rotation.from_quat(np.roll(q, -1)).as_matrix()
			poses[e[9]] = (q, (R @ c + t) / r)
	assert set(poses) == set(names), (len(poses), len(names))

	v = PlyData.read(os.path.join(root, "dataset", scene, "stl/reconstruction/cleaned.ply"))["vertex"]
	gt = (np.stack([v["x"], v["y"], v["z"]], 1) - c) / r
	gt_min, gt_max = gt.min(0), gt.max(0)
	if (np.abs(gt_min) > 1).any() or (np.abs(gt_max) > 1).any():
		print(f"WARNING {scene}: ground truth leaves the scale_mat cube: {gt_min} {gt_max}")

	db = os.path.join(out, "database.db")
	if os.path.exists(db):
		os.remove(db)
	use_gpu = (not cpu) and ("with CUDA" in subprocess.run(["colmap", "-h"], capture_output=True, text=True).stdout)
	gpu = ["1"] if use_gpu else ["0"]
	colmap("feature_extractor", "--database_path", db, "--image_path", img_dir,
		"--ImageReader.single_camera", "1", "--ImageReader.camera_model", "PINHOLE", "--ImageReader.camera_params", params,
		"--FeatureExtraction.use_gpu", *gpu)
	colmap("exhaustive_matcher", "--database_path", db, "--FeatureMatching.use_gpu", *gpu)
	with sqlite3.connect(db) as con:
		ids = dict(con.execute("SELECT name, image_id FROM images"))
		camera_id, = con.execute("SELECT camera_id FROM cameras").fetchone()

	known = os.path.join(out, "sparse", "known")
	os.makedirs(known, exist_ok=True)
	with open(os.path.join(known, "cameras.txt"), "w") as f:
		f.write(f"{camera_id} PINHOLE {w} {h} {fx} {fy} {cx} {cy}\n")
	with open(os.path.join(known, "images.txt"), "w") as f:
		for n in names:
			q, t = poses[n]
			f.write(f"{ids[n]} {' '.join(f'{x:.17g}' for x in (*q, *t))} {camera_id} {n}\n\n")
	open(os.path.join(known, "points3D.txt"), "w").close()
	sparse = os.path.join(out, "sparse", "0")
	os.makedirs(sparse, exist_ok=True)
	colmap("point_triangulator", "--database_path", db, "--image_path", img_dir, "--input_path", known, "--output_path", sparse)
	colmap("model_converter", "--input_path", sparse, "--output_path", sparse, "--output_type", "TXT")
	json.dump({"scene": scene, "light": light, "scale_mat_center": c.tolist(), "scale_mat_radius": r,
		"crop_right": CROP_RIGHT, "crop_top": CROP_TOP, "size": [w, h], "K": [fx, fy, cx, cy],
		"gt_bounds": [gt_min.tolist(), gt_max.tolist()], "seconds": round(time.time() - t0, 1)},
		open(os.path.join(out, "norm.json"), "w"), indent=1)
	print(f"{scene}: {len(names)} views {w}x{h} -> {sparse} in {time.time() - t0:.0f} s", flush=True)


def main():
	p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
	p.add_argument("scenes", nargs="*", default=SCENES, help="Default: the 10 benchmark scenes.")
	p.add_argument("--root", default="data/skoltech3d", help="Where sk3d_fetch.py downloaded to.")
	p.add_argument("--out", default=None, help="Scan dirs go to <out>/<scene>. Default: <root>/scans.")
	p.add_argument("--light", default="ambient@best")
	p.add_argument("--cpu", action="store_true", help="CPU SIFT extraction and matching (keeps the GPU free).")
	a = p.parse_args()
	root = os.path.abspath(os.path.expanduser(a.root))
	out = os.path.abspath(a.out or os.path.join(root, "scans"))
	for s in a.scenes:
		convert(root, s, os.path.join(out, s), a.light, a.cpu)


if __name__ == "__main__":
	main()
