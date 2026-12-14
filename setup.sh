#!/usr/bin/env bash
# Creates the `sdfleap` and `colmap` conda environments and builds headless `pyngp` and `PoissonRecon`.
# Pass `--tnt-eval` to also install the `tnteval` environment for Tanks & Temples evaluation
# (or `--tnt-eval-only` to install only `tnteval`).
# Requirements: Linux x86_64 and an NVIDIA driver supporting CUDA >= 12.8 (driver 570+).
set -euo pipefail
cd "$(dirname "$(readlink -f "$0")")"

INSTALL_CORE=1
INSTALL_TNT_EVAL=0
for arg in "$@"; do
	case "$arg" in
		--tnt-eval) INSTALL_TNT_EVAL=1 ;;
		--tnt-eval-only) INSTALL_CORE=0; INSTALL_TNT_EVAL=1 ;;
		-h|--help)
			echo "Usage: ./setup.sh [--tnt-eval | --tnt-eval-only]"
			echo "  (default)        Install core envs (sdfleap, colmap) and build pyngp + PoissonRecon."
			echo "  --tnt-eval       Also install the tnteval env for Tanks & Temples evaluation."
			echo "  --tnt-eval-only  Install only the tnteval env."
			exit 0
			;;
		*) echo "setup.sh: unknown option '$arg' (use --help)" >&2; exit 1 ;;
	esac
done

SDFLEAP_ENV=sdfleap
COLMAP_ENV=colmap
TNTEVAL_ENV=tnteval
MINIFORGE_DIR=${MINIFORGE_DIR:-$HOME/miniforge3}
DA3_COMMIT=3d835ec1a5802d64a8b8b15f817a1ab54809bfe4
POISSONRECON_COMMIT=262b0f539d404057d1f36e1adc07fc9388678899
NVDIFFRAST_COMMIT=729261dc64c4241ea36efda84fbf532cc8b425b8
TORCH_INDEX=https://download.pytorch.org/whl/cu128
TORCH_PKGS=(torch==2.11.0 torchvision==0.26.0)

die() { echo "setup.sh: $*" >&2; exit 1; }
step() { echo; echo "==> $*"; }
version_ge() { [ "$(printf '%s\n%s\n' "$2" "$1" | sort -V | head -1)" = "$2" ]; }

[ "$(uname -s) $(uname -m)" = "Linux x86_64" ] || die "needs Linux x86_64, got $(uname -s) $(uname -m)"
command -v nvidia-smi >/dev/null || die "nvidia-smi not found: install the NVIDIA driver first"
GPU_ARCH=$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader | tr -d '. ' | sort -u | paste -sd';')
DRIVER_CUDA=$(nvidia-smi | sed -n 's/.*CUDA Version: *\([0-9.]*\).*/\1/p')
[ -n "$GPU_ARCH" ] && [ -n "$DRIVER_CUDA" ] || die "nvidia-smi reports no GPU"
version_ge "$DRIVER_CUDA" 12.8 || die "driver supports CUDA $DRIVER_CUDA, needs >= 12.8 (driver 570+)"
echo "GPU arch $GPU_ARCH, driver CUDA $DRIVER_CUDA"

step "conda"
CONDA=${CONDA_EXE:-}
for c in "$CONDA" "$MINIFORGE_DIR/bin/conda" "$HOME/miniconda3/bin/conda" "$HOME/anaconda3/bin/conda"; do
	[ -n "$c" ] && [ -x "$c" ] && { CONDA=$c; break; }
done
if [ -z "$CONDA" ] || [ ! -x "$CONDA" ]; then
	echo "no conda found, installing Miniforge to $MINIFORGE_DIR"
	installer=$(mktemp --suffix=.sh)
	url=https://github.com/conda-forge/miniforge/releases/latest/download/Miniforge3-Linux-x86_64.sh
	if command -v curl >/dev/null; then curl -fsSL -o "$installer" "$url"; else wget -qO "$installer" "$url"; fi
	bash "$installer" -b -p "$MINIFORGE_DIR"
	rm -f "$installer"
	CONDA=$MINIFORGE_DIR/bin/conda
fi
echo "using $CONDA"
CF=(--override-channels -c conda-forge)

env_prefix() { "$CONDA" run -n "$1" printenv CONDA_PREFIX 2>/dev/null; }
conda_env() {
	local name=$1; shift
	if env_prefix "$name" >/dev/null; then
		"$CONDA" install -y -n "$name" "${CF[@]}" "$@"
	else
		"$CONDA" create -y -n "$name" "${CF[@]}" "$@"
	fi
}
in_env() { local name=$1; shift; "$CONDA" run --no-capture-output -n "$name" "$@"; }

if [ "$INSTALL_CORE" -eq 1 ]; then
	step "env $COLMAP_ENV"
	if version_ge "$DRIVER_CUDA" 12.9; then
		conda_env "$COLMAP_ENV" "colmap=4.1.1=cuda_129*_4" "openimageio=3.1"
	else
		echo "WARNING: driver CUDA $DRIVER_CUDA < 12.9, installing CPU colmap"
		conda_env "$COLMAP_ENV" "colmap=4.1.1=cpu_*_4" "openimageio=3.1"
	fi
	COLMAP_BIN=$(env_prefix "$COLMAP_ENV")/bin/colmap
	"$COLMAP_BIN" -h >/dev/null || die "colmap does not run: $COLMAP_BIN"

	step "env $SDFLEAP_ENV"
	# sysroot 2.28 keeps built binaries runnable on any glibc >= 2.28; libgl/libegl satisfy open3d runtime links on headless servers.
	conda_env "$SDFLEAP_ENV" python=3.10 cuda-version=12.8 cuda-toolkit cmake ninja make git \
		gcc_linux-64=13 gxx_linux-64=13 sysroot_linux-64=2.28 zlib libgl libegl xorg-libx11 libusb libglib
	in_env "$SDFLEAP_ENV" pip install "${TORCH_PKGS[@]}" xformers==0.0.35 --index-url "$TORCH_INDEX"
	# DA3 imports addict without declaring it and requires numpy<2.
	in_env "$SDFLEAP_ENV" pip install addict "numpy<2" \
		"depth-anything-3 @ git+https://github.com/ByteDance-Seed/Depth-Anything-3.git@$DA3_COMMIT"
	in_env "$SDFLEAP_ENV" pip install "numpy<2" commentjson imageio msgpack pybind11 pyquaternion scipy tqdm \
		plyfile scikit-image scikit-learn trimesh open3d remotezip "transformers>=5.0,<6" accelerate kernels \
		opencv-python==4.11.0.86
	SDFLEAP_PREFIX=$(env_prefix "$SDFLEAP_ENV")
	ln -sf "$COLMAP_BIN" "$SDFLEAP_PREFIX/bin/colmap"

	step "build pyngp (headless)"
	if [ -f build/CMakeCache.txt ] && ! grep -q "^CMAKE_CXX_COMPILER:FILEPATH=$SDFLEAP_PREFIX/" build/CMakeCache.txt; then
		echo "build/ was configured with another compiler, reconfiguring from scratch"
		rm -rf build
	fi
	GPU_ARCH=$GPU_ARCH in_env "$SDFLEAP_ENV" bash -c '
		set -e
		CUDAHOSTCXX=$CXX cmake . -B build -G Ninja -DCMAKE_BUILD_TYPE=RelWithDebInfo \
			-DNGP_BUILD_WITH_OPTIX=ON \
			-DCMAKE_PREFIX_PATH="$CONDA_PREFIX" "-DCMAKE_IGNORE_PREFIX_PATH=/usr;/usr/local" \
			-DPython_EXECUTABLE="$CONDA_PREFIX/bin/python" -DTCNN_CUDA_ARCHITECTURES="$GPU_ARCH"
		cmake --build build -j'

	step "build PoissonRecon"
	PR_DIR=build/PoissonRecon
	if [ ! -f "$PR_DIR/Makefile" ]; then
		mkdir -p "$PR_DIR"
		url=https://github.com/mkazhdan/PoissonRecon/archive/$POISSONRECON_COMMIT.tar.gz
		if command -v curl >/dev/null; then curl -fsSL "$url"; else wget -qO- "$url"; fi | tar xz --strip-components=1 -C "$PR_DIR"
	fi
	sed -i 's|^#include "Image.h"|// #include "Image.h"|' "$PR_DIR/Src/PoissonRecon.cpp"
	sed -i 's|^\(\s*\)int idx;|\1int idx = 0;|' "$PR_DIR/Src/Geometry.h"
	in_env "$SDFLEAP_ENV" bash -c 'make -C build/PoissonRecon -j poissonrecon CC="$CC" CXX="$CXX" LFLAGS_IMG="-Wl,-rpath,$CONDA_PREFIX/lib"'

	step "verify $SDFLEAP_ENV"
	in_env "$SDFLEAP_ENV" python -c '
import sys, numpy as np, torch, cv2, open3d, trimesh, transformers
from depth_anything_3.api import DepthAnything3
sys.path.insert(0, "build")
sys.path.insert(0, "scripts")
import pyngp, nerf_frame, mesh_init, mesh_extract, config
assert torch.cuda.is_available(), "CUDA not available in torch"
assert cv2.resize(np.zeros((8, 8, 3), dtype=np.uint8), (4, 4)).shape == (4, 4, 3)
print("sdfleap check OK: numpy", np.__version__, "torch", torch.__version__, "transformers", transformers.__version__)
'
	in_env "$SDFLEAP_ENV" pip check
	in_env "$SDFLEAP_ENV" python scripts/train.py --help >/dev/null
	in_env "$SDFLEAP_ENV" python scripts/prepare.py --help >/dev/null
	in_env "$SDFLEAP_ENV" python scripts/reconstruct.py --help >/dev/null
	in_env "$SDFLEAP_ENV" python scripts/images_to_colmap.py --help >/dev/null
	in_env "$SDFLEAP_ENV" python scripts/video_to_frames.py --help >/dev/null
	in_env "$SDFLEAP_ENV" python scripts/segment_images.py --help >/dev/null
fi

if [ "$INSTALL_TNT_EVAL" -eq 1 ]; then
	step "env $TNTEVAL_ENV"
	conda_env "$TNTEVAL_ENV" python=3.10 cuda-version=12.8 cuda-toolkit ninja git gcc_linux-64=13 gxx_linux-64=13 sysroot_linux-64=2.28 libegl-devel libgl-devel
	TNTEVAL_PREFIX=$(env_prefix "$TNTEVAL_ENV")
	"$CONDA" env config vars set -n "$TNTEVAL_ENV" CPATH="$TNTEVAL_PREFIX/targets/x86_64-linux/include" LIBRARY_PATH="$TNTEVAL_PREFIX/lib"
	# torch 2.8 avoids the pybind11 v3 import incompatibility with nvdiffrast 0.3.3.
	in_env "$TNTEVAL_ENV" pip install torch==2.8.0 --index-url "$TORCH_INDEX"
	in_env "$TNTEVAL_ENV" pip install open3d==0.19.0 trimesh==4.6.8 "numpy<2" scipy matplotlib pillow
	in_env "$TNTEVAL_ENV" pip install --no-build-isolation "nvdiffrast @ git+https://github.com/NVlabs/nvdiffrast.git@$NVDIFFRAST_COMMIT"
	in_env "$TNTEVAL_ENV" python -c "import open3d, trimesh, matplotlib; import nvdiffrast.torch as dr; dr.RasterizeGLContext(); dr.RasterizeCudaContext()"
fi

step "done"
CONDA_SH="$(dirname "$(dirname "$CONDA")")/etc/profile.d/conda.sh"
if [ "$INSTALL_CORE" -eq 1 ]; then
	echo "Core setup finished. Activate with:"
	echo "  source $CONDA_SH && conda activate $SDFLEAP_ENV"
fi
if [ "$INSTALL_TNT_EVAL" -eq 1 ]; then
	echo "TnT eval env ready. Activate with:"
	echo "  source $CONDA_SH && conda activate $TNTEVAL_ENV"
fi
