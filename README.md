<div align="center">

<h1>🐸 SDFleap: Neural SDF Just Needs a Good Start</h1>

<p>
  <a href="https://ilia-chelak.github.io/"><b>Ilia Chelak</b></a><sup>1,2</sup> &nbsp;·&nbsp;
  <a href="https://sites.google.com/ut-vision.org/ysato/"><b>Yoichi Sato</b></a><sup>1</sup> &nbsp;·&nbsp;
  <a href="https://www.microsoft.com/en-us/research/people/yamatsushita/"><b>Yasuyuki Matsushita</b></a><sup>2</sup>
</p>

<p>
  <sup>1</sup>The University of Tokyo &nbsp;&nbsp;
  <sup>2</sup>Microsoft Research Asia Tokyo
</p>

<p>
  <a href="https://arxiv.org/abs/2612.08739"><img src="https://img.shields.io/badge/arXiv-2612.08739-b31b1b" alt="arXiv"></a>
  <a href="https://ilia-chelak.github.io/SDFleap/"><img src="https://img.shields.io/badge/Project_Page-SDFleap-green" alt="Project Page"></a>
  <a href="https://drive.google.com/drive/folders/1KnjP-zxjyTh12-R2L68rP15dxx2T-Qg9?usp=sharing"><img src="https://img.shields.io/badge/Meshes-Google_Drive-blue" alt="Meshes"></a>
  <a href="https://drive.google.com/drive/folders/1WObe4WslQJjT5HIZiZamG6ymUaRKKlWy?usp=sharing"><img src="https://img.shields.io/badge/Datasets-Google_Drive-yellow" alt="Datasets"></a>
</p>

<p><img src="assets/teaser.png" alt="SDFleap overview: input photos and predicted depth build a coarse start that SDFleap refines into a sharp dragon mesh in 11 minutes" width="100%"></p>

</div>

Turn multi-view photos into sharp 3D meshes in minutes!

`📸 Photos` → `📏 DA3 depth` → `🧊 Carved starting mesh` → `✨ SDF pretrain & refinement` → `🗿 mesh.ply`

Most neural SDF methods start from a sphere and spend a lot of time finding the rough shape. SDFleap starts with a watertight mesh already built from Depth Anything 3 depth maps. We pretrain the neural SDF on that mesh, then refine fine surface detail directly from your photos.

<p align="center">
  <img src="assets/compare_pot.gif" alt="Gaussian Wrapping vs SDFleap on Skoltech3D green carved pot" width="68%">
</p>

## 🛠️ Setup

- **OS:** Linux x86_64 (on Windows, install [WSL2](https://learn.microsoft.com/en-us/windows/wsl/install) with Ubuntu and run the commands below inside WSL2)
- **GPU:** NVIDIA RTX 20-series or newer (compute capability 7.5+) with driver 570+ (CUDA 12.8+)
- **VRAM:** 12 GB minimum (8 GB possible with VRAM tweaks below)

```bash
git clone https://github.com/ilia-chelak/SDFleap.git
cd SDFleap
./setup.sh
conda activate sdfleap
```

`setup.sh` creates the `sdfleap` Conda environment, installs COLMAP and Python dependencies, and builds the CUDA extension and PoissonRecon. Your first run downloads Depth Anything 3 weights (`depth-anything/DA3-GIANT-1.1`, ~5 GB) into `~/.cache/huggingface`.

If you want to evaluate on Tanks & Temples, also install the `tnteval` environment:

```bash
./setup.sh --tnt-eval       # installs both sdfleap and tnteval
./setup.sh --tnt-eval-only  # installs only tnteval
```

## ⚡ Quick Start

### 1. Turn photos or a video into a COLMAP scan

Pass a folder of photos or a video file (`.mp4`, `.mov`, `.mkv`, `.avi`, `.webm`):

```bash
# From a folder of photos:
python scripts/images_to_colmap.py --images path/to/photos --out data/my_scene_scan

# Or straight from a video:
python scripts/images_to_colmap.py --video path/to/capture.mp4 --out data/my_scene_scan
```

A few tips:

- For a video, `images_to_colmap.py` picks 100 sharp frames evenly across your clip (you can change the count with `--num-frames`).
- Want to look through the frames and remove bad ones before running COLMAP? Extract them first with `scripts/video_to_frames.py --video path/to/capture.mp4 --out data/my_scene_frames`, then pass `--images data/my_scene_frames`.
- Add `--matcher sequential` if you have hundreds of ordered frames.
- Try not to zoom while shooting, and keep lighting, exposure, and white balance steady across views. If brightness or color still shifts, turn on per-image appearance embeddings by setting `"train": { "appearance_embeddings": true }` in your config.

### 2. Reconstruct a mesh

Run preparation and training in one command:

```bash
python scripts/reconstruct.py \
  --scan data/my_scene_scan \
  --config configs/object_womask.json \
  --out out/my_scene
```

To run preparation and training separately:

```bash
python scripts/prepare.py --scan data/my_scene_scan --config configs/object_womask.json --out data/my_scene_prepared
python scripts/train.py --scene data/my_scene_prepared --config configs/object_womask.json --out out/my_scene
```

### Outputs

Outputs go to `out/my_scene/`:

| File | What it is |
|---|---|
| `mesh.ply` | Final mesh in the scan's COLMAP frame |
| `mesh_raw.ply` | Uncut mesh before mask culling (masked configs only) |
| `mesh_pretrain.ply` | Starting pretrained mesh in the same frame |
| `final.msgpack` | Trained model checkpoint |
| `rgb_view*.png`, `normal_view*.png` | Preview renders from training views |

### Configs

All preparation and training settings live in `configs/`. Pick one for your scene:

| Config | Best for |
|---|---|
| `configs/object_womask.json` | Custom object, no masks (50k steps, background model) |
| `configs/object_masked.json` | Custom object with RGBA masks (50k steps, background model, cuts mesh to masks) |
| `configs/large.json` | Large outdoor scene (200k steps, background model) |
| `configs/large_masked.json` | Large outdoor object with RGBA masks (200k steps, background model, cuts mesh to masks) |

Any config can inherit from a base file via `"parent"`, which is resolved relative to your config file's folder (or as an absolute path). For example, save this as `configs/my_scene.json`:

```json
{
  "parent": "object_womask.json",
  "prepare": { "margin": 1.2 }
}
```

By default, SDFleap extracts `mesh.ply` at  2048^3  resolution. Set  “train”: { “mesh_res”: ... }  higher (for example,  4096 ) for a more detailed mesh, or lower (for example,  1024 ) for a lighter one.

## 🎯 Focus on One Object

SDFleap fits your scene into a `[-1, 1]^3` cube. Tighter bounds give your object more grid resolution and produce sharper geometry.

**Option 1: Adjust `"margin"`**

`prepare.py` sets `radius = half_extent / margin` with `"margin": 0.9` by default. Raise `"margin"` above `1.0` to zoom in on a centered object, or lower it (for example to `0.7`) to add padding.

**Option 2: Segment by text prompt**

Run `images_to_colmap.py` on the original photos or video first so background features keep camera poses stable. Then create a masked RGBA scan and reconstruct it:

```bash
# Default backend (GroundingDINO + SAM 2.1):
python scripts/segment_images.py \
  --scan data/my_scene_scan \
  --out data/my_scene_masked \
  --prompt "ceramic vase"

# Reconstruct the masked scan:
python scripts/reconstruct.py \
  --scan data/my_scene_masked \
  --config configs/object_masked.json \
  --out out/my_scene_masked
```

A few helpful flags and tips:

- Use `configs/large_masked.json` for large outdoor objects such as vehicles or statues.
- Add `--largest` to `segment_images.py` if your prompt also matches background objects (like parked cars behind a truck).
- Pass `--model sam3` (plus `--video` for ordered frames) to use [SAM 3](https://huggingface.co/facebook/sam3) after logging in with `hf auth login` or `HF_TOKEN`.
- `segment_images.py` keeps the original RGB under `alpha = 0`, so `object_masked.json` and `large_masked.json` still train the background model. We use the masks to fit padded bounds around the object and cut the final mesh (saved alongside the uncut `mesh_raw.ply`).
- For RGBA PNGs that already have a blank background under `alpha = 0`, inherit from `configs/base.json` (no background model) and set `"prepare": { "alpha_mask": true }`.

## 🏆 Benchmarks

Precomputed SDFleap meshes for all four benchmarks are available on [Google Drive](https://drive.google.com/drive/folders/1KnjP-zxjyTh12-R2L68rP15dxx2T-Qg9?usp=sharing).

| Dataset | Scenes | Config | Eval |
|---|---|---|---|
| Skoltech3D | 10 | `configs/skoltech3d.json` | `scripts/eval_skoltech3d/run_eval.py` |
| NeRF Synthetic | 8 | `configs/nerf_synthetic.json` | `scripts/eval_nerf_synthetic/run_eval.py` |
| Tanks & Temples | 6 | `configs/tnt.json`, `configs/tnt_indoor.json` | `scripts/eval_tnt/run_eval.py` (`tnteval` env) |
| DTU | 15 | `configs/dtu.json` | `scripts/eval_dtu/run_eval.py` |

<details>
<summary><b>Skoltech3D (10 scenes)</b></summary>

Ten scenes from [Skoltech3D](https://github.com/Skoltech-3D/sk3d_data) (Voynov et al., CVPR 2023, CC BY-NC 4.0) under camera `tis_right` and lighting `ambient@best`: `chicken_toy`, `dragon`, `golden_snail`, `green_carved_pot`, `green_relief_kettle`, `grey_braided_box`, `ribbed_flowerpot`, `white_castle_land`, `white_castle_towers`, and `white_starry_jug`.

**Option 1: Prepared subset (recommended)**

Download `skoltech3d_sdfleap_subset.zip` from [Google Drive](https://drive.google.com/file/d/1d6MTHPn5CswfDioZ1n-X5qQYkG9atz4_/view?usp=sharing) and unpack it:

```bash
unzip skoltech3d_sdfleap_subset.zip -d data/
```

**Option 2: Download from Skoltech3D mirrors**

```bash
python scripts/sk3d_fetch.py --root data/skoltech3d
python scripts/sk3d2colmap.py --root data/skoltech3d
```

**Train and evaluate**

```bash
for s in chicken_toy dragon golden_snail green_carved_pot green_relief_kettle \
         grey_braided_box ribbed_flowerpot white_castle_land white_castle_towers white_starry_jug; do
  python scripts/reconstruct.py \
    --scan data/skoltech3d/scans/$s \
    --config configs/skoltech3d.json \
    --out out/skoltech3d/$s
done

python scripts/eval_skoltech3d/run_eval.py \
  --mesh 'out/skoltech3d/{scene}/mesh.ply' \
  --scene all \
  --data_root data/skoltech3d \
  --out_dir out/skoltech3d/eval
```

`eval_skoltech3d/run_eval.py` follows the supplementary protocol (0.5 mm F1 threshold, visibility from the 100 input cameras, and 0.25 mm voxel sampling).

</details>

<details>
<summary><b>NeRF Synthetic (8 scenes)</b></summary>

All eight scenes (`chair`, `drums`, `ficus`, `hotdog`, `lego`, `materials`, `mic`, `ship`), trained on 100 RGBA views and evaluated by virtual scanning from the 200 test views against ground-truth Blender meshes.

**Dataset setup**

Download our prepared package `nerf_synthetic_sdfleap.zip` (with ground-truth meshes) from [Google Drive](https://drive.google.com/file/d/1Z9ELAqrBxh9SUlQ7Q_rKxt95JeBJetck/view?usp=sharing) and unpack it:

```bash
unzip nerf_synthetic_sdfleap.zip -d data/
```

**Train and evaluate**

```bash
for s in chair drums ficus hotdog lego materials mic ship; do
  python scripts/reconstruct.py \
    --scan data/nerf_synthetic/scans/$s \
    --config configs/nerf_synthetic.json \
    --out out/nerf_synthetic/$s
done

python scripts/eval_nerf_synthetic/run_eval.py \
  --mesh 'out/nerf_synthetic/{scene}/mesh.ply' \
  --scene all \
  --data_root data/nerf_synthetic \
  --out_dir out/nerf_synthetic/eval
```

</details>

<details>
<summary><b>Tanks & Temples (6 scenes)</b></summary>

Six scenes: `Barn`, `Caterpillar`, `Courthouse`, `Ignatius`, `Meetingroom`, and `Truck`.

**Dataset setup**

1. Download and unpack `TNT_GOF.zip` from [ZehaoYu/gaussian-opacity-fields](https://huggingface.co/datasets/ZehaoYu/gaussian-opacity-fields) so that `data/tnt/<Scene>/images/` and `data/tnt/<Scene>/sparse/0/` exist.
2. Download the ground truth (`<Scene>.ply`, `<Scene>.json`, `<Scene>_trans.txt`, and `<Scene>_COLMAP_SfM.log`) from [tanksandtemples.org](https://www.tanksandtemples.org/download/). Rename the official `<Scene>_COLMAP_SfM.log` to `<Scene>_COLMAP_SfM.log.official` before copying these files into `data/tnt/<Scene>/`, so you do not overwrite GOF's `<Scene>_COLMAP_SfM.log`.
3. Convert GOF's binary COLMAP models to text format:

```bash
for s in Barn Caterpillar Courthouse Ignatius Meetingroom Truck; do
  colmap model_converter \
    --input_path data/tnt/$s/sparse/0 \
    --output_path data/tnt/$s/sparse/0 \
    --output_type TXT
done
```

Expected layout per scene:

```text
data/tnt/Barn/
  images/
  sparse/0/
  Barn_COLMAP_SfM.log             # from GOF
  Barn_COLMAP_SfM.log.official    # from official TnT download
  Barn.ply  Barn.json  Barn_trans.txt
```

**Train and evaluate**

```bash
# Outdoor scenes:
for s in Barn Caterpillar Courthouse Ignatius Truck; do
  python scripts/reconstruct.py \
    --scan data/tnt/$s \
    --config configs/tnt.json \
    --out out/tnt/$s
done

# Indoor scene:
python scripts/reconstruct.py \
  --scan data/tnt/Meetingroom \
  --config configs/tnt_indoor.json \
  --out out/tnt/Meetingroom

# Extract meshes aligned to each scene's ground-truth cube (env: sdfleap):
for s in Barn Caterpillar Courthouse Ignatius Meetingroom Truck; do
  python scripts/eval_tnt/extract.py --run out/tnt/$s --gt_root data/tnt --scene $s
done

# Run virtual-scan evaluation (env: tnteval):
conda activate tnteval
python scripts/eval_tnt/run_eval.py \
  --mesh 'out/tnt/{scene}/mesh_gof.ply' \
  --scene all \
  --gt_root data/tnt \
  --out_dir out/tnt/eval
```

</details>

<details>
<summary><b>DTU (15 scans)</b></summary>

Fifteen scans: `24, 37, 40, 55, 63, 65, 69, 83, 97, 105, 106, 110, 114, 118, 122`.

**Dataset setup**

1. Download the 2DGS-preprocessed DTU scans (`scan<ID>/{images/, sparse/0/, cameras.npz}`) from [2DGS](https://github.com/hbb1/2d-gaussian-splatting) into `data/dtu_raw/`.
2. Download the official ground truth (`Points.zip` and `SampleSet.zip`) from the [DTU MVS website](http://roboimagedata.compute.dtu.dk/?page_id=36) into `data/dtu_raw/` so that `data/dtu_raw/Points/stl/` and `data/dtu_raw/ObsMask/` exist (symlink `SampleSet/MVS Data/ObsMask` to `ObsMask`).

**Train and evaluate**

```bash
for id in 24 37 40 55 63 65 69 83 97 105 106 110 114 118 122; do
  python scripts/reconstruct.py \
    --scan data/dtu_raw/scan$id \
    --config configs/dtu.json \
    --out out/dtu/scan$id
done

python scripts/eval_dtu/run_eval.py \
  --mesh 'out/dtu/scan{scan}/mesh.ply' \
  --scene_dir 'out/dtu/scan{scan}/scene' \
  --scan all \
  --dtu_root data/dtu_raw \
  --out_dir out/dtu/eval
```

</details>

## 💾 Low-VRAM Tips

SDFleap checks your GPU memory and turns on low-VRAM mode automatically on 12-16 GB GPUs, keeping full reconstruction quality with slightly slower training. You can override this with `--vram-mode low` or `--vram-mode full`.

Running on an 8 GB GPU or a capture with many large images? Override any of these in a custom config:

| Setting | What it does |
|---|---|
| `"prepare": { "da3_chunk_size": 16 }` | Lowers peak VRAM during scene preparation even further |
| `"prepare": { "downscale": 2 }` (or fewer views) | Cuts training image VRAM 4x (50 to 150 views are usually enough for an object) |
| `"neus": { "depth_supervision_lambda": 0.0 }` | Skips depth supervision during training while keeping the Poisson mesh start |

## 🙏 License & Acknowledgments

This codebase builds on NVIDIA's [instant-ngp](https://github.com/NVlabs/instant-ngp) and is released under the **NVIDIA Source Code License** ([LICENSE.txt](LICENSE.txt), non-commercial research and evaluation use).

Thanks to the authors of these projects:
- [instant-ngp](https://github.com/NVlabs/instant-ngp) and [tiny-cuda-nn](https://github.com/NVlabs/tiny-cuda-nn)
- [PoissonRecon](https://github.com/mkazhdan/PoissonRecon)
- [Depth Anything 3](https://github.com/ByteDance-Seed/Depth-Anything-3)
- [DTUeval-python](https://github.com/jzhangbs/DTUeval-python) (`scripts/eval_dtu/eval.py`, MIT License)
- [Gaussian Wrapping](https://github.com/diego1401/GaussianWrapping) for the Tanks & Temples virtual-scan evaluation ([THIRD_PARTY_NOTICES.md](scripts/eval_tnt/TNTUniScanEvals/THIRD_PARTY_NOTICES.md))
- [GroundingDINO](https://huggingface.co/IDEA-Research/grounding-dino-base), [SAM 2.1](https://huggingface.co/facebook/sam2.1-hiera-large), and [SAM 3](https://huggingface.co/facebook/sam3) via HuggingFace `transformers`

## 📝 Citation

```bibtex
@article{chelak2026sdfleap,
  title   = {SDFleap: Neural SDF Just Needs a Good Start},
  author  = {Chelak, Ilia and Sato, Yoichi and Matsushita, Yasuyuki},
  journal = {arXiv preprint arXiv:2612.08739},
  year    = {2026}
}
```
