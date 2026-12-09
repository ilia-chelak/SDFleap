#!/usr/bin/env python3

# Align GOF's TnT COLMAP trajectory to the official ground-truth frame (returns 4x4 matrix).

import os
import sys

import numpy as np

sys.path.append(os.path.join(os.path.dirname(os.path.abspath(__file__)), "TNTUniScanEvals"))
from tnt_eval_utils.registration import read_trajectory, trajectory_alignment


def gof_to_gt(scene_dir):
	"""GOF's log aligned to the official log, then the official _trans.txt."""
	scene = os.path.basename(os.path.normpath(scene_dir))
	log = os.path.join(scene_dir, scene + "_COLMAP_SfM.log")
	gt_trans = np.loadtxt(os.path.join(scene_dir, scene + "_trans.txt"))
	return trajectory_alignment(None, read_trajectory(log), read_trajectory(log + ".official"), gt_trans)


if __name__ == "__main__":
	scene_dir, out = sys.argv[1:]
	np.savetxt(out, gof_to_gt(scene_dir))
