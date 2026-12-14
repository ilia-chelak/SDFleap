"""Shared RFC 7386 JSON merge-patch config loader and VRAM mode resolution for SDFleap."""

import ctypes
import json
import os
from pathlib import Path

VRAM_MODES = ("auto", "low", "full")
LOW_VRAM_THRESHOLD_GIB = 16.5  # <= 16 GB GPUs select "low"; > 16 GB GPUs (24 GB+) select "full"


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


def gpu_total_vram_gib():
	"""Return total VRAM (GiB) of the active CUDA device without creating a CUDA context, or None."""
	cuda_visible = os.environ.get("CUDA_VISIBLE_DEVICES")
	if cuda_visible is not None:
		tok = cuda_visible.split(",")[0].strip()
		if not tok or tok == "-1":
			return None
	else:
		tok = "0"

	try:
		nvml = ctypes.CDLL("libnvidia-ml.so.1")
		if nvml.nvmlInit_v2() == 0:
			try:
				handle = ctypes.c_void_p()
				if tok.isdigit():
					rc = nvml.nvmlDeviceGetHandleByIndex_v2(int(tok), ctypes.byref(handle))
				else:
					rc = nvml.nvmlDeviceGetHandleByUUID(tok.encode(), ctypes.byref(handle))
				if rc == 0:
					class _NvmlMemory(ctypes.Structure):
						_fields_ = [
							("total", ctypes.c_ulonglong),
							("free", ctypes.c_ulonglong),
							("used", ctypes.c_ulonglong),
						]
					mem = _NvmlMemory()
					if nvml.nvmlDeviceGetMemoryInfo(handle, ctypes.byref(mem)) == 0:
						return mem.total / (1024 ** 3)
			finally:
				nvml.nvmlShutdown()
	except OSError:
		pass

	try:
		import torch
		if torch.cuda.is_available():
			return torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
	except Exception:
		pass
	return None


def resolve_vram_mode(cli_mode=None, cfg=None):
	"""Resolve VRAM mode ('low' or 'full') from CLI override > config['vram_mode'] > 'auto'."""
	requested = cli_mode if cli_mode is not None else (cfg.get("vram_mode", "auto") if isinstance(cfg, dict) else "auto")
	if requested not in VRAM_MODES:
		raise ValueError(f"invalid vram_mode {requested!r}; expected one of {VRAM_MODES}")
	if requested != "auto":
		return requested
	total_gib = gpu_total_vram_gib()
	if total_gib is not None and total_gib <= LOW_VRAM_THRESHOLD_GIB:
		return "low"
	return "full"


def format_vram_mode(resolved, requested=None):
	total_gib = gpu_total_vram_gib()
	gpu_str = f", gpu={total_gib:.1f} GiB" if total_gib is not None else ""
	req_str = f"requested={requested}" if requested and requested != resolved else "explicit"
	if requested == "auto":
		req_str = "auto"
	return f"vram_mode={resolved} ({req_str}{gpu_str})"

