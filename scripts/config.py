"""Shared RFC 7386 JSON merge-patch config loader for SDFleap."""

import json
from pathlib import Path


def merge_patch(target, patch):
	if not isinstance(patch, dict):
		return patch
	target = dict(target) if isinstance(target, dict) else {}
	for key, value in patch.items():
		if value is None:
			target.pop(key, None)
		else:
			target[key] = merge_patch(target.get(key), value)
	return target


def load_config(path):
	path = Path(path)
	with open(path) as f:
		config = json.load(f)
	parent = config.pop("parent", None)
	return merge_patch(load_config(path.parent / parent), config) if parent else config
