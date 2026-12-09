#!/usr/bin/env python3
"""Download the 10-scene Skoltech3D benchmark subset used in SDFleap.

  python scripts/sk3d_fetch.py --root data/skoltech3d [scene ...]

Pulls single members out of the dataset's zip chunks with HTTP range requests, so a scene costs ~0.6 GB
instead of the 4-8 GB image chunk with all 14 lightings:

  dataset/calibration/tis_right/rgb/cameras.txt              calibration (PINHOLE, undistorted images)
  dataset/<scene>/tis_right/rgb/images.txt                   per-scene poses, metres
  dataset/<scene>/tis_right/rgb/undistorted/<light>/*.png    100 views, 2368x1952
  addons/<scene>/tis_right/rgb/idr_input/cameras.npz         IDR scale_mat (the benchmark sphere)
  dataset/<scene>/stl/reconstruction/cleaned.ply             ground truth
  dataset/<scene>/stl/occluded_space.ply                     occluding surface, for the eval

Files already present with the right size are skipped, so a rerun resumes.
"""
import argparse
import os
import re
import threading
from concurrent.futures import ThreadPoolExecutor

from remotezip import RemoteZip

MIRRORS = ["https://storage.yandexcloud.net/skoltech3d", "https://skoltech3d.appliedai.tech/data"]

# 10 benchmark scenes with fine relief and rough surfaces.
SCENES = [
	"white_castle_land", "chicken_toy", "dragon", "golden_snail", "green_carved_pot",
	"ribbed_flowerpot", "white_castle_towers", "white_starry_jug", "green_relief_kettle", "grey_braided_box",
]


def chunk_patterns(scenes, light, occluded):
	alt = "|".join(map(re.escape, scenes))
	pats = {
		"dataset.all.calibration.zip": rf"^dataset/(calibration|{alt})/tis_right/rgb/(cameras|images)\.txt$",
		"addons.all.idr_input.zip": rf"^addons/({alt})/tis_right/rgb/idr_input/cameras\.npz$",
		"dataset.all.stl.reconstruction.cleaned.zip": rf"^dataset/({alt})/stl/reconstruction/cleaned\.ply$",
	}
	if occluded:
		pats["dataset.all.stl.occluded_space.zip"] = rf"^dataset/({alt})/stl/occluded_space\.ply$"
	for s in scenes:
		pats[f"dataset.{s}.tis_right.rgb.undistorted.zip"] = rf"^dataset/{re.escape(s)}/tis_right/rgb/undistorted/{re.escape(light)}/\d+\.png$"
	return pats


def main():
	p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
	p.add_argument("scenes", nargs="*", default=SCENES, help="Default: the 10 benchmark scenes.")
	p.add_argument("--root", default="data/skoltech3d")
	p.add_argument("--light", default="ambient@best", help="Static diffuse LED light; the dataset paper's benchmark choice.")
	p.add_argument("--threads", type=int, default=16)
	p.add_argument("--no_occluded", action="store_true", help="Skip the occluding surfaces (~0.2 GB per scene).")
	a = p.parse_args()
	root = os.path.abspath(os.path.expanduser(a.root))
	os.makedirs(root, exist_ok=True)

	jobs = []
	for chunk, rx in chunk_patterns(a.scenes, a.light, not a.no_occluded).items():
		with RemoteZip(f"{MIRRORS[0]}/{chunk}") as z:
			found = [i for i in z.infolist() if not i.is_dir() and re.search(rx, i.filename)]
		if not found:
			raise SystemExit(f"{chunk}: nothing matches {rx}")
		for i in found:
			path = os.path.join(root, i.filename)
			if not (os.path.exists(path) and os.path.getsize(path) == i.file_size):
				jobs.append((chunk, i.filename, i.file_size))
	print(f"{len(jobs)} files, {sum(j[2] for j in jobs) / 1e9:.2f} GB", flush=True)

	lock, done, failed = threading.Lock(), [0], []

	def fetch(k_job):
		k, (chunk, name, size) = k_job
		for attempt in range(6):
			mirror = MIRRORS[(k + attempt) % len(MIRRORS)]
			try:
				with RemoteZip(f"{mirror}/{chunk}") as z:
					z.extract(name, root)
				if os.path.getsize(os.path.join(root, name)) == size:
					with lock:
						done[0] += 1
						if done[0] % 50 == 0 or done[0] == len(jobs):
							print(f"{done[0]}/{len(jobs)}", flush=True)
					return
			except Exception as e:
				print(f"retry {name}: {e!r:.120}", flush=True)
		with lock:
			failed.append(name)

	with ThreadPoolExecutor(a.threads) as ex:
		list(ex.map(fetch, enumerate(jobs)))
	if failed:
		raise SystemExit(f"{len(failed)} files failed, rerun to resume: {failed[:5]}")

	for s in a.scenes:
		n = len(os.listdir(os.path.join(root, "dataset", s, "tis_right/rgb/undistorted", a.light)))
		print(f"{s}: {n} views")


if __name__ == "__main__":
	main()
