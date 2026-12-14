/*
 * Copyright (c) 2020-2025, NVIDIA CORPORATION.  All rights reserved.
 *
 * NVIDIA CORPORATION and its licensors retain all intellectual property
 * and proprietary rights in and to this software, related documentation
 * and any modifications thereto.  Any use, reproduction, disclosure or
 * distribution of this software and related documentation without an express
 * license agreement from NVIDIA CORPORATION is strictly prohibited.
 */

/** @file   testbed_nerf.cu
 *  @author Thomas Müller & Alex Evans, NVIDIA
 */

#include <neural-graphics-primitives/adam_optimizer.h>
#include <neural-graphics-primitives/common.h>
#include <neural-graphics-primitives/common_device.cuh>
#include <neural-graphics-primitives/envmap.cuh>
#include <neural-graphics-primitives/json_binding.h>
#include <neural-graphics-primitives/marching_cubes.h>
#include <neural-graphics-primitives/nerf_loader.h>
#include <neural-graphics-primitives/background_network.h>
#include <neural-graphics-primitives/nerf_network.h>
#include <neural-graphics-primitives/render_buffer.h>
#include <neural-graphics-primitives/testbed.h>
#include <neural-graphics-primitives/trainable_buffer.cuh>
#include <neural-graphics-primitives/triangle_octree.cuh>

#include <tiny-cuda-nn/encodings/grid.h>
#include <tiny-cuda-nn/encodings/spherical_harmonics.h>
#include <tiny-cuda-nn/loss.h>
#include <tiny-cuda-nn/network.h>
#include <tiny-cuda-nn/network_with_input_encoding.h>
#include <tiny-cuda-nn/optimizer.h>
#include <tiny-cuda-nn/rtc_kernel.h>
#include <tiny-cuda-nn/trainer.h>

#include <filesystem/directory.h>
#include <filesystem/path.h>

#include <cmrc/cmrc.hpp>

CMRC_DECLARE(ngp);

#ifdef copysign
#	undef copysign
#endif

namespace ngp {

Testbed::NetworkDims Testbed::network_dims_nerf() const {
	NetworkDims dims;
	dims.n_input = sizeof(NerfCoordinate) / sizeof(float);
	dims.n_output = 4;
	dims.n_pos = sizeof(NerfPosition) / sizeof(float);
	return dims;
}

__global__ void extract_srgb_with_activation(
	const uint32_t n_elements,
	const uint32_t rgb_stride,
	const uint32_t data_stride,
	const float* __restrict__ rgbd,
	float* __restrict__ rgb,
	ENerfActivation rgb_activation,
	bool from_linear
) {
	const uint32_t i = threadIdx.x + blockIdx.x * blockDim.x;
	if (i >= n_elements) {
		return;
	}

	const uint32_t elem_idx = i / 3;
	const uint32_t dim_idx = i - elem_idx * 3;

	float c = network_to_rgb(rgbd[elem_idx * data_stride + dim_idx], rgb_activation);
	if (from_linear) {
		c = linear_to_srgb(c);
	}

	rgb[elem_idx * rgb_stride + dim_idx] = c;
}

__global__ void mark_untrained_density_grid(
	const uint32_t n_elements,
	float* __restrict__ grid_out,
	const uint32_t n_training_images,
	const TrainingImageMetadata* __restrict__ metadata,
	const TrainingXForm* training_xforms,
	bool clear_visible_voxels
) {
	const uint32_t i = threadIdx.x + blockIdx.x * blockDim.x;
	if (i >= n_elements) {
		return;
	}

	uint32_t level = i / NERF_GRID_N_CELLS();
	uint32_t pos_idx = i % NERF_GRID_N_CELLS();

	uint32_t x = morton3D_invert(pos_idx >> 0);
	uint32_t y = morton3D_invert(pos_idx >> 1);
	uint32_t z = morton3D_invert(pos_idx >> 2);

	float voxel_size = scalbnf(1.0f / NERF_GRIDSIZE(), level);
	vec3 pos = (vec3{(float)x, (float)y, (float)z} / (float)NERF_GRIDSIZE() - 0.5f) * scalbnf(1.0f, level) + 0.5f;

	vec3 corners[8] = {
		pos + vec3{0.0f,       0.0f,       0.0f      },
		pos + vec3{voxel_size, 0.0f,       0.0f      },
		pos + vec3{0.0f,       voxel_size, 0.0f      },
		pos + vec3{voxel_size, voxel_size, 0.0f      },
		pos + vec3{0.0f,       0.0f,       voxel_size},
		pos + vec3{voxel_size, 0.0f,       voxel_size},
		pos + vec3{0.0f,       voxel_size, voxel_size},
		pos + vec3{voxel_size, voxel_size, voxel_size},
	};

	// Number of training views that need to see a voxel cell
	// at minimum for that cell to be marked trainable.
	// Floaters can be reduced by increasing this value to 2,
	// but at the cost of certain reconstruction artifacts.
	const uint32_t min_count = 1;
	uint32_t count = 0;

	for (uint32_t j = 0; j < n_training_images && count < min_count; ++j) {
		const auto& xform = training_xforms[j].start;
		const auto& m = metadata[j];

		if (m.lens.mode == ELensMode::FTheta || m.lens.mode == ELensMode::LatLong || m.lens.mode == ELensMode::Equirectangular) {
			// FTheta lenses don't have a forward mapping, so are assumed seeing everything. Latlong and equirect lenses
			// by definition see everything.
			++count;
			continue;
		}

		for (uint32_t k = 0; k < 8; ++k) {
			// Only consider voxel corners in front of the camera
			vec3 dir = normalize(corners[k] - xform[3]);
			if (dot(dir, xform[2]) < 1e-4f) {
				continue;
			}

			// Check if voxel corner projects onto the image plane, i.e. uv must be in (0, 1)^2
			vec2 uv = pos_to_uv(corners[k], m.resolution, m.focal_length, xform, m.principal_point, vec3(0.0f), {}, m.lens);

			// `pos_to_uv` is _not_ injective in the presence of lens distortion (which breaks down outside of the image plane).
			// So we need to check whether the produced uv location generates a ray that matches the ray that we started with.
			Ray ray = uv_to_ray(0.0f, uv, m.resolution, m.focal_length, xform, m.principal_point, vec3(0.0f), 0.0f, 1.0f, 0.0f, {}, {}, m.lens);
			if (distance(normalize(ray.d), dir) < 1e-3f && uv.x > 0.0f && uv.y > 0.0f && uv.x < 1.0f && uv.y < 1.0f) {
				++count;
				break;
			}
		}
	}

	if (clear_visible_voxels || (grid_out[i] < 0) != (count < min_count)) {
		grid_out[i] = (count >= min_count) ? 0.f : -1.f;
	}
}

__global__ void generate_grid_samples_nerf_uniform(
	ivec3 res_3d, const uint32_t step, BoundingBox render_aabb, mat3 render_aabb_to_local, BoundingBox train_aabb, NerfPosition* __restrict__ out
) {
	// check grid_in for negative values -> must be negative on output
	uint32_t x = threadIdx.x + blockIdx.x * blockDim.x;
	uint32_t y = threadIdx.y + blockIdx.y * blockDim.y;
	uint32_t z = threadIdx.z + blockIdx.z * blockDim.z;
	if (x >= res_3d.x || y >= res_3d.y || z >= res_3d.z) {
		return;
	}

	uint32_t i = x + y * res_3d.x + z * res_3d.x * res_3d.y;
	vec3 pos = vec3{(float)x, (float)y, (float)z} / vec3(res_3d - 1);
	pos = transpose(render_aabb_to_local) * (pos * (render_aabb.max - render_aabb.min) + render_aabb.min);
	out[i] = {warp_position(pos, train_aabb), warp_dt(MIN_CONE_STEPSIZE())};
}

__global__ void generate_grid_samples_nerf_uniform_range(
	const uint32_t n_elements,
	const uint32_t offset,
	ivec3 res_3d,
	BoundingBox render_aabb,
	mat3 render_aabb_to_local,
	BoundingBox train_aabb,
	NerfPosition* __restrict__ out
) {
	const uint32_t i = threadIdx.x + blockIdx.x * blockDim.x;
	if (i >= n_elements) {
		return;
	}

	const uint32_t idx = offset + i;
	const uint32_t xy = (uint32_t)res_3d.x * (uint32_t)res_3d.y;
	const uint32_t z = idx / xy;
	const uint32_t rem = idx - z * xy;
	const uint32_t y = rem / (uint32_t)res_3d.x;
	const uint32_t x = rem - y * (uint32_t)res_3d.x;

	vec3 pos = vec3{(float)x, (float)y, (float)z} / vec3(res_3d - 1);
	pos = transpose(render_aabb_to_local) * (pos * (render_aabb.max - render_aabb.min) + render_aabb.min);
	out[i] = {warp_position(pos, train_aabb), warp_dt(MIN_CONE_STEPSIZE())};
}

// generate samples for uniform grid including constant ray direction
__global__ void generate_grid_samples_nerf_uniform_dir(
	ivec3 res_3d,
	const uint32_t step,
	BoundingBox render_aabb,
	mat3 render_aabb_to_local,
	BoundingBox train_aabb,
	vec3 ray_dir,
	PitchedPtr<NerfCoordinate> network_input,
	const float* extra_dims,
	bool voxel_centers
) {
	// check grid_in for negative values -> must be negative on output
	uint32_t x = threadIdx.x + blockIdx.x * blockDim.x;
	uint32_t y = threadIdx.y + blockIdx.y * blockDim.y;
	uint32_t z = threadIdx.z + blockIdx.z * blockDim.z;
	if (x >= res_3d.x || y >= res_3d.y || z >= res_3d.z) {
		return;
	}

	uint32_t i = x + y * res_3d.x + z * res_3d.x * res_3d.y;
	vec3 pos;
	if (voxel_centers) {
		pos = vec3{(float)x + 0.5f, (float)y + 0.5f, (float)z + 0.5f} / vec3(res_3d);
	} else {
		pos = vec3{(float)x, (float)y, (float)z} / vec3(res_3d - 1);
	}

	pos = transpose(render_aabb_to_local) * (pos * (render_aabb.max - render_aabb.min) + render_aabb.min);

	network_input(i)->set_with_optional_extra_dims(
		warp_position(pos, train_aabb), warp_direction(ray_dir), warp_dt(MIN_CONE_STEPSIZE()), extra_dims, network_input.stride_in_bytes
	);
}

__global__ void generate_grid_samples_nerf_nonuniform(
	const uint32_t n_elements,
	const uint32_t sample_offset,
	const uint32_t total_n_elements,
	default_rng_t rng,
	const uint32_t step,
	BoundingBox aabb,
	const float* __restrict__ grid_in,
	NerfPosition* __restrict__ out,
	uint32_t* __restrict__ indices,
	uint32_t n_cascades,
	float thresh
) {
	const uint32_t i = threadIdx.x + blockIdx.x * blockDim.x;
	if (i >= n_elements) {
		return;
	}

	const uint32_t global_i = sample_offset + i;

	// 1 random number to select the level, 3 to select the position.
	rng.advance(global_i * 4);
	uint32_t level = (uint32_t)(random_val(rng) * n_cascades) % n_cascades;

	// Select grid cell that has density
	uint32_t idx;
	for (uint32_t j = 0; j < 10; ++j) {
		idx = ((global_i + step * total_n_elements) * 56924617 + j * 19349663 + 96925573) % NERF_GRID_N_CELLS();
		idx += level * NERF_GRID_N_CELLS();
		if (grid_in[idx] > thresh) {
			break;
		}
	}

	// Random position within that cellq
	uint32_t pos_idx = idx % NERF_GRID_N_CELLS();

	uint32_t x = morton3D_invert(pos_idx >> 0);
	uint32_t y = morton3D_invert(pos_idx >> 1);
	uint32_t z = morton3D_invert(pos_idx >> 2);

	vec3 pos = ((vec3{(float)x, (float)y, (float)z} + random_val_3d(rng)) / (float)NERF_GRIDSIZE() - 0.5f) * scalbnf(1.0f, level) + 0.5f;

	out[i] = {warp_position(pos, aabb), warp_dt(MIN_CONE_STEPSIZE())};
	indices[i] = idx;
}

__global__ void splat_grid_samples_nerf_max_nearest_neighbor(
	const uint32_t n_elements,
	const uint32_t* __restrict__ indices,
	const network_precision_t* network_output,
	float* __restrict__ grid_out,
	const float inv_s,
	ENoise noise
) {
	const uint32_t i = threadIdx.x + blockIdx.x * blockDim.x;
	if (i >= n_elements) {
		return;
	}

	uint32_t local_idx = indices[i];

	// Noise density s * psi(s |sdf|) at a lower bound of |sdf| in the cell.
	const float half_cube_diagonal = SQRT3() * 0.5f / (float)NERF_GRIDSIZE();
	float min_sdf = fmaxf(fabsf((float)network_output[i]) - half_cube_diagonal, 0.0f);
	float e = __expf(-inv_s * min_sdf);
	float weight = noise == ENoise::Gaussian ? inv_s * __expf(-(inv_s * min_sdf) * (inv_s * min_sdf)) * 0.5641895835f :
		inv_s * e / ((1.0f + e) * (1.0f + e));

	// Positive floats are monotonically ordered when their bit pattern is interpretes as uint.
	// uint atomicMax is thus perfectly acceptable.
	atomicMax((uint32_t*)&grid_out[local_idx], __float_as_uint(weight));
}

__global__ void grid_samples_half_to_float(
	const uint32_t n_elements,
	BoundingBox aabb,
	float* dst,
	const network_precision_t* network_output,
	ENerfActivation density_activation,
	const NerfPosition* __restrict__ coords_in,
	const float* __restrict__ grid_in,
	uint32_t max_cascade
) {
	const uint32_t i = threadIdx.x + blockIdx.x * blockDim.x;
	if (i >= n_elements) {
		return;
	}

	// Negated: marching cubes treats above-threshold as inside, which for an SDF is outside.
	float mlp = -float(network_output[i]);

	if (grid_in) {
		vec3 pos = unwarp_position(coords_in[i].p, aabb);
		float grid_density = cascaded_grid_at(pos, grid_in, mip_from_pos(pos, max_cascade));
		// Only cells no camera ever saw; masking merely-unoccupied cells carves the surface into 128^3 facets.
		if (grid_density < 0.0f) {
			mlp = -10000.0f;
		}
	}

	dst[i] = mlp;
}

__global__ void ema_grid_samples_nerf(
	const uint32_t n_elements, float decay, const uint32_t count, float* __restrict__ grid_out, const float* __restrict__ grid_in
) {
	const uint32_t i = threadIdx.x + blockIdx.x * blockDim.x;
	if (i >= n_elements) {
		return;
	}

	float importance = grid_in[i];

	// float ema_debias_old = 1 - (float)powf(decay, count);
	// float ema_debias_new = 1 - (float)powf(decay, count+1);

	// float filtered_val = ((grid_out[i] * decay * ema_debias_old + importance * (1 - decay)) / ema_debias_new);
	// grid_out[i] = filtered_val;

	// Maximum instead of EMA allows capture of very thin features.
	// Basically, we want the grid cell turned on as soon as _ANYTHING_ visible is in there.

	float prev_val = grid_out[i];
	float val = (prev_val < 0.f) ? prev_val : fmaxf(prev_val * decay, importance);
	grid_out[i] = val;
}

__global__ void decay_sharpness_grid_nerf(const uint32_t n_elements, float decay, float* __restrict__ grid) {
	const uint32_t i = threadIdx.x + blockIdx.x * blockDim.x;
	if (i >= n_elements) {
		return;
	}
	grid[i] *= decay;
}

__global__ void grid_to_bitfield(
	const uint32_t n_elements,
	const uint32_t n_nonzero_elements,
	const float* __restrict__ grid,
	uint8_t* __restrict__ grid_bitfield,
	const float* __restrict__ mean_density_ptr
) {
	const uint32_t i = threadIdx.x + blockIdx.x * blockDim.x;
	if (i >= n_elements) {
		return;
	}
	if (i >= n_nonzero_elements) {
		grid_bitfield[i] = 0;
		return;
	}

	uint8_t bits = 0;

	float thresh = NERF_MIN_OCCUPANCY_WEIGHT();

	NGP_PRAGMA_UNROLL
	for (uint8_t j = 0; j < 8; ++j) {
		bits |= grid[i * 8 + j] > thresh ? ((uint8_t)1 << j) : 0;
	}

	grid_bitfield[i] = bits;
}

__global__ void bitfield_max_pool(const uint32_t n_elements, const uint8_t* __restrict__ prev_level, uint8_t* __restrict__ next_level) {
	const uint32_t i = threadIdx.x + blockIdx.x * blockDim.x;
	if (i >= n_elements) {
		return;
	}

	uint8_t bits = 0;

	NGP_PRAGMA_UNROLL
	for (uint8_t j = 0; j < 8; ++j) {
		// If any bit is set in the previous level, set this
		// level's bit. (Max pooling.)
		bits |= prev_level[i * 8 + j] > 0 ? ((uint8_t)1 << j) : 0;
	}

	uint32_t x = morton3D_invert(i >> 0) + NERF_GRIDSIZE() / 8;
	uint32_t y = morton3D_invert(i >> 1) + NERF_GRIDSIZE() / 8;
	uint32_t z = morton3D_invert(i >> 2) + NERF_GRIDSIZE() / 8;

	next_level[morton3D(x, y, z)] |= bits;
}

__device__ void advance_pos_nerf(
	NerfPayload& payload,
	const BoundingBox& render_aabb,
	const mat3& render_aabb_to_local,
	const vec3& camera_fwd,
	const vec2& focal_length,
	uint32_t sample_index,
	const uint8_t* __restrict__ density_grid,
	uint32_t min_mip,
	uint32_t max_mip,
	float cone_angle_constant
) {
	if (!payload.alive) {
		return;
	}

	vec3 origin = payload.origin;
	vec3 dir = payload.dir;
	vec3 idir = vec3(1.0f) / dir;

	float cone_angle = calc_cone_angle(dot(dir, camera_fwd), focal_length, cone_angle_constant);

	float t = advance_n_steps(payload.t, cone_angle, ld_random_val(sample_index, payload.idx * 786433));
	t = if_unoccupied_advance_to_next_occupied_voxel(
		t, cone_angle, {origin, dir}, idir, density_grid, min_mip, max_mip, render_aabb, render_aabb_to_local
	);
	if (t >= MAX_DEPTH()) {
		payload.alive = false;
	} else {
		payload.t = t;
	}
}

__global__ void advance_pos_nerf_kernel(
	const uint32_t n_elements,
	BoundingBox render_aabb,
	mat3 render_aabb_to_local,
	vec3 camera_fwd,
	vec2 focal_length,
	uint32_t sample_index,
	NerfPayload* __restrict__ payloads,
	const uint8_t* __restrict__ density_grid,
	uint32_t min_mip,
	uint32_t max_mip,
	float cone_angle_constant
) {
	const uint32_t i = threadIdx.x + blockIdx.x * blockDim.x;
	if (i >= n_elements) {
		return;
	}

	advance_pos_nerf(
		payloads[i], render_aabb, render_aabb_to_local, camera_fwd, focal_length, sample_index, density_grid, min_mip, max_mip, cone_angle_constant
	);
}

__global__ void generate_nerf_network_inputs_from_positions(
	const uint32_t n_elements,
	BoundingBox aabb,
	const vec3* __restrict__ pos,
	PitchedPtr<NerfCoordinate> network_input,
	const float* extra_dims,
	const vec3* __restrict__ dirs,
	bool use_negative_normal
) {
	const uint32_t i = threadIdx.x + blockIdx.x * blockDim.x;
	if (i >= n_elements) {
		return;
	}

	vec3 dir = dirs ? (use_negative_normal ? -normalize(dirs[i]) : dirs[i]) : normalize(pos[i] - 0.5f);
	network_input(i)->set_with_optional_extra_dims(
		warp_position(pos[i], aabb), warp_direction(dir), warp_dt(MIN_CONE_STEPSIZE()), extra_dims, network_input.stride_in_bytes
	);
}

__global__ void generate_nerf_network_inputs_at_current_position(
	const uint32_t n_elements,
	BoundingBox aabb,
	const NerfPayload* __restrict__ payloads,
	PitchedPtr<NerfCoordinate> network_input,
	const float* extra_dims
) {
	const uint32_t i = threadIdx.x + blockIdx.x * blockDim.x;
	if (i >= n_elements) {
		return;
	}

	vec3 dir = payloads[i].dir;
	network_input(i)->set_with_optional_extra_dims(
		warp_position(payloads[i].origin + dir * payloads[i].t, aabb),
		warp_direction(dir),
		warp_dt(MIN_CONE_STEPSIZE()),
		extra_dims,
		network_input.stride_in_bytes
	);
}

__global__ void compute_nerf_rgba_kernel(
	const uint32_t n_elements,
	const float* __restrict__ network_output,
	const uint32_t output_width,
	vec4* __restrict__ rgba_out,
	ENerfActivation rgb_activation,
	float depth,
	float inv_s,
	EProjectedArea projected_area,
	ENoise noise,
	bool sdf_as_alpha = false
) {
	const uint32_t i = threadIdx.x + blockIdx.x * blockDim.x;
	if (i >= n_elements) {
		return;
	}

	const float* out = network_output + i * output_width;
	const float sdf = out[3];

	vec4 rgba;
	float alpha = 1.f;
	if (sdf_as_alpha) {
		rgba.a = sdf;
	} else {
		rgba.a = alpha = neus_alpha(sdf, -1.0f, 1.0f, anisotropy(out[ANISOTROPY_ROW]), depth, inv_s, 1.0f, projected_area, noise).alpha;
	}

	rgba.rgb() = network_to_rgb_vec(out, rgb_activation) * alpha;
	rgba_out[i] = rgba;
}

// Samples start where the ray leaves the foreground cube, so every one lies outside its inscribed
// sphere, which gives the NeRF++ coordinate. A ray that misses the cube starts at its closest approach.
inline __device__ void background_samples(const vec3& o, const vec3& d, const BoundingBox& aabb, float jitter, uint32_t n_samples, const float* extra_dims, uint32_t n_extra_dims, float* coords, float* intervals) {
	const vec3 center = aabb.center();
	const vec3 diag = aabb.diag();
	const float radius = 0.5f * fminf(diag.x, fminf(diag.y, diag.z));
	const vec2 tminmax = aabb.ray_intersect(o, d);
	const float t_exit = fmaxf(tminmax.y < std::numeric_limits<float>::max() ? tminmax.y : -dot(o - center, d), 1e-4f);
	const vec3 warped_dir = warp_direction(d);
	float t_prev = 0.0f;
	for (uint32_t j = 0; j < n_samples; ++j) {
		const float s = fmaxf(1.0f - ((float)j + jitter) / (float)n_samples, 1e-3f);
		const float t = t_exit / s;
		const vec3 p = o + t * d - center;
		const float r = length(p);
		const vec3 n = p / r;
		float* dst = coords + (size_t)j * (BACKGROUND_INPUT_DIMS + n_extra_dims);
		dst[0] = 0.5f * (n.x + 1.0f);
		dst[1] = 0.5f * (n.y + 1.0f);
		dst[2] = 0.5f * (n.z + 1.0f);
		dst[3] = fminf(radius / r, 1.0f);
		dst[4] = warped_dir.x;
		dst[5] = warped_dir.y;
		dst[6] = warped_dir.z;
		for (uint32_t k = 0; k < n_extra_dims; ++k) dst[BACKGROUND_INPUT_DIMS + k] = extra_dims[k];
		if (j > 0) intervals[j - 1] = t - t_prev;
		t_prev = t;
	}
	intervals[n_samples - 1] = 1e10f;
}

__global__ void generate_background_samples_nerf(
	const uint32_t n_rays,
	const uint32_t* __restrict__ rays_counter,
	const Ray* __restrict__ rays_in_unnormalized,
	default_rng_t rng,
	const uint32_t n_samples_bg,
	BoundingBox aabb,
	const uint32_t n_rays_total,
	const uint32_t n_training_images,
	const uint32_t* __restrict__ ray_indices_in,
	const float* __restrict__ cdf_img,
	const float* __restrict__ extra_dims_gpu,
	uint32_t n_extra_dims,
	float* __restrict__ bg_coords_out,
	float* __restrict__ bg_dt_out
) {
	const uint32_t i = threadIdx.x + blockIdx.x * blockDim.x;
	if (i >= *rays_counter) {
		return;
	}

	const vec3 o = rays_in_unnormalized[i].o;
	const vec3 d = normalize(rays_in_unnormalized[i].d);
	rng.advance((size_t)(i + n_rays) * N_MAX_RANDOM_SAMPLES_PER_RAY());
	const float u = random_val(rng);
	const uint32_t img = image_idx(ray_indices_in[i], n_rays, n_rays_total, n_training_images, cdf_img);
	background_samples(o, d, aabb, u, n_samples_bg, extra_dims_gpu + img * n_extra_dims, n_extra_dims,
		bg_coords_out + (size_t)i * n_samples_bg * (BACKGROUND_INPUT_DIMS + n_extra_dims), bg_dt_out + (size_t)i * n_samples_bg);
}

__global__ void generate_render_background_samples_nerf(
	uint32_t n_rays,
	const Ray* __restrict__ rays,
	uint32_t n_samples,
	BoundingBox aabb,
	const float* __restrict__ extra_dims,
	uint32_t n_extra_dims,
	float* __restrict__ coords,
	float* __restrict__ intervals
) {
	const uint32_t i = threadIdx.x + blockIdx.x * blockDim.x;
	if (i >= n_rays || !rays[i].is_valid()) return;
	background_samples(rays[i].o, normalize(rays[i].d), aabb, 0.5f, n_samples, extra_dims, n_extra_dims,
		coords + (size_t)i * n_samples * (BACKGROUND_INPUT_DIMS + n_extra_dims), intervals + (size_t)i * n_samples);
}

__global__ void composite_render_background_nerf(
	uint32_t n_rays,
	uint32_t n_samples,
	const Ray* __restrict__ rays,
	const float* __restrict__ intervals,
	const network_precision_t* __restrict__ output,
	uint32_t output_width,
	ENerfActivation rgb_activation,
	ENerfActivation density_activation,
	bool linear_colors,
	vec4* __restrict__ frame_buffer
) {
	const uint32_t i = threadIdx.x + blockIdx.x * blockDim.x;
	if (i >= n_rays || !rays[i].is_valid()) return;
	vec4 rgba = frame_buffer[i];
	float T = 1.0f - rgba.a;
	const float* dt = intervals + (size_t)i * n_samples;
	const network_precision_t* out = output + (size_t)i * n_samples * output_width;
	for (uint32_t j = 0; j < n_samples && T > 1e-4f; ++j) {
		const tvec<network_precision_t, 4> value = *(const tvec<network_precision_t, 4>*)out;
		const float density = network_to_density(float(value[3]), density_activation);
		const float alpha = 1.0f - __expf(-density * dt[j]);
		vec3 rgb = network_to_rgb_vec(value, rgb_activation);
		if (!linear_colors) rgb = srgb_to_linear(rgb);
		const float weight = T * alpha;
		rgba.rgb() += weight * rgb;
		rgba.a += weight;
		T *= 1.0f - alpha;
		out += output_width;
	}
	frame_buffer[i] = rgba;
}

struct NerfRayBatch {
	uint32_t* ray_counter;
	uint32_t* numsteps_counter;
	uint32_t* ray_indices;
	Ray* rays;
	uint32_t* numsteps;
	PitchedPtr<NerfCoordinate> coords;
};

inline __device__ void sample_occupied_ray(
	const NerfRayBatch& batch,
	uint32_t ray_index,
	const Ray& ray,
	const vec3& d,
	const vec2& tminmax,
	const BoundingBox& aabb,
	const uint8_t* __restrict__ density_grid,
	uint32_t max_mip,
	uint32_t n_samples_per_ray,
	uint32_t n_importance,
	bool keep_short_rays,
	float phase,
	const float* extra_dims,
	uint32_t max_samples = UINT32_MAX,
	float* max_level_ptr = nullptr,
	float max_level = 1.0f
) {
	static constexpr uint32_t MAX_CACHED_SEGS = 32;
	float seg_t[MAX_CACHED_SEGS];
	float seg_len[MAX_CACHED_SEGS] = {};
	uint32_t n_segs = 0;
	float prev_end = -1.0f;
	float occupied_span = 0.0f;
	for_each_occupied_segment(ray.o, d, tminmax, aabb, density_grid, max_mip, [&](float t, float len) {
		occupied_span += len;
		if (n_segs > MAX_CACHED_SEGS) return;
		if (n_segs > 0 && t - prev_end <= 2.0f * VOXEL_EPS()) {
			seg_len[n_segs - 1] += len;
		} else if (n_segs < MAX_CACHED_SEGS) {
			seg_t[n_segs] = t;
			seg_len[n_segs] = len;
			++n_segs;
		} else {
			++n_segs;
		}
		prev_end = t + len;
	});
	const uint32_t numsteps = min((uint32_t)(occupied_span / MIN_SAMPLE_SPACING()), n_samples_per_ray);
	if (numsteps < 2 && !keep_short_rays) {
		return;
	}
	// Reserve both importance rounds only for rays long enough to build a CDF.
	const uint32_t n_slots = numsteps + (numsteps < 2 ? 0 : 2 * n_importance);
	const uint32_t base = atomicAdd(batch.numsteps_counter, n_slots);
	if (base + n_slots > max_samples) {
		return;
	}

	const uint32_t ray_idx = atomicAdd(batch.ray_counter, 1);
	batch.ray_indices[ray_idx] = ray_index;
	batch.rays[ray_idx] = ray;
	auto coords_out = batch.coords;
	coords_out += base;

	const float dt = numsteps > 0 ? occupied_span / numsteps : 0.0f;
	const vec3 warped_dir = warp_direction(d);
	OccupiedLattice lattice{numsteps, dt, phase};
	auto emit = [&](float t, float len) {
		lattice.segment(t, len, [&](uint32_t k, float ts) {
			coords_out(k)->set_with_optional_extra_dims(warp_position(ray.o + ts * d, aabb), warped_dir, warp_dt(dt), extra_dims, coords_out.stride_in_bytes);
		});
	};
	if (n_segs <= MAX_CACHED_SEGS) {
		for (uint32_t s = 0; s < n_segs; ++s) {
			emit(seg_t[s], seg_len[s]);
		}
	} else {
		for_each_occupied_segment(ray.o, d, tminmax, aabb, density_grid, max_mip, emit);
	}
	// Reserved slots are evaluated before the importance rounds fill them.
	const vec3 fill_pos = ray.o + tminmax.x * d;
	for (uint32_t k = lattice.j; k < n_slots; ++k) {
		coords_out(k)->set_with_optional_extra_dims(warp_position(fill_pos, aabb), warped_dir, warp_dt(dt), extra_dims, coords_out.stride_in_bytes);
	}
	batch.numsteps[ray_idx * 2 + 0] = lattice.j;
	batch.numsteps[ray_idx * 2 + 1] = base;
	if (max_level_ptr) {
		for (uint32_t k = 0; k < n_slots; ++k) {
			max_level_ptr[base + k] = max_level;
		}
	}
}

__global__ void generate_training_samples_nerf(
	const uint32_t n_rays,
	BoundingBox aabb,
	const uint32_t max_samples,
	const uint32_t n_rays_total,
	default_rng_t rng,
	NerfRayBatch batch,
	const uint32_t n_training_images,
	const TrainingImageMetadata* __restrict__ metadata,
	const TrainingXForm* training_xforms,
	const uint8_t* __restrict__ density_grid,
	uint32_t max_mip,
	bool max_level_rand_training,
	float* __restrict__ max_level_ptr,
	bool snap_to_pixel_centers,
	bool train_envmap,
	uint32_t n_samples_per_ray,
	Buffer2DView<const vec2> distortion,
	const float* __restrict__ cdf_x_cond_y,
	const float* __restrict__ cdf_y,
	const float* __restrict__ cdf_img,
	const ivec2 cdf_res,
	const float* __restrict__ extra_dims_gpu,
	uint32_t n_extra_dims,
	uint32_t n_importance,
	bool use_background
) {
	const uint32_t i = threadIdx.x + blockIdx.x * blockDim.x;
	if (i >= n_rays) {
		return;
	}

	uint32_t img = image_idx(i, n_rays, n_rays_total, n_training_images, cdf_img);
	ivec2 resolution = metadata[img].resolution;

	rng.advance(i * N_MAX_RANDOM_SAMPLES_PER_RAY());
	vec2 uv = nerf_random_image_pos_training(rng, resolution, snap_to_pixel_centers, cdf_x_cond_y, cdf_y, cdf_res, img);

	// Negative values indicate masked-away regions
	size_t pix_idx = pixel_idx(uv, resolution, 0);
	if (read_rgba(uv, resolution, metadata[img].pixels, metadata[img].image_data_type).x < 0.0f) {
		return;
	}

	float max_level = max_level_rand_training ? (random_val(rng) * 2.0f) : 1.0f; // Multiply by 2 to ensure 50% of training is at max level

	float motionblur_time = random_val(rng);

	const vec2 focal_length = metadata[img].focal_length;
	const vec2 principal_point = metadata[img].principal_point;
	const float* extra_dims = extra_dims_gpu + img * n_extra_dims;
	const Lens lens = metadata[img].lens;

	const mat4x3 xform = get_xform_given_rolling_shutter(training_xforms[img], metadata[img].rolling_shutter, uv, motionblur_time);

	Ray ray_unnormalized;
	const Ray* rays_in_unnormalized = metadata[img].rays;
	if (rays_in_unnormalized) {
		// Rays have been explicitly supplied. Read them.
		ray_unnormalized = rays_in_unnormalized[pix_idx];

		/* DEBUG - compare the stored rays to the computed ones
		const mat4x3 xform = get_xform_given_rolling_shutter(training_xforms[img], metadata[img].rolling_shutter, uv, 0.f);
		Ray ray2;
		ray2.o = xform[3];
		ray2.d = f_theta_distortion(uv, principal_point, lens);
		ray2.d = (xform.block<3, 3>(0, 0) * ray2.d).normalized();
		if (i==1000) {
			printf("\n%d uv %0.3f,%0.3f pixel %0.2f,%0.2f transform from [%0.5f %0.5f %0.5f] to [%0.5f %0.5f %0.5f]\n"
				" origin    [%0.5f %0.5f %0.5f] vs [%0.5f %0.5f %0.5f]\n"
				" direction [%0.5f %0.5f %0.5f] vs [%0.5f %0.5f %0.5f]\n"
			, img,uv.x, uv.y, uv.x*resolution.x, uv.y*resolution.y,
				training_xforms[img].start[3].x,training_xforms[img].start[3].y,training_xforms[img].start[3].z,
				training_xforms[img].end[3].x,training_xforms[img].end[3].y,training_xforms[img].end[3].z,
				ray_unnormalized.o.x,ray_unnormalized.o.y,ray_unnormalized.o.z,
				ray2.o.x,ray2.o.y,ray2.o.z,
				ray_unnormalized.d.x,ray_unnormalized.d.y,ray_unnormalized.d.z,
				ray2.d.x,ray2.d.y,ray2.d.z);
		}
		*/
	} else {
		ray_unnormalized =
			uv_to_ray(0, uv, resolution, focal_length, xform, principal_point, vec3(0.0f), 0.0f, 1.0f, 0.0f, {}, {}, lens, distortion);
		if (!ray_unnormalized.is_valid()) {
			ray_unnormalized = {xform[3], xform[2]};
		}
	}

	vec3 ray_d_normalized = normalize(ray_unnormalized.d);

	vec2 tminmax = aabb.ray_intersect(ray_unnormalized.o, ray_d_normalized);

	// The near distance prevents learning of camera-specific fudge right in front of the camera
	tminmax.x = fmaxf(tminmax.x, 0.0f);

	sample_occupied_ray(
		batch, i, ray_unnormalized, ray_d_normalized, tminmax, aabb, density_grid, max_mip,
		n_samples_per_ray, n_importance, train_envmap || use_background, random_val(rng), extra_dims,
		max_samples, max_level_rand_training ? max_level_ptr : nullptr, max_level
	);
}



inline __device__ float sample_t(const NerfCoordinate* coord, const BoundingBox& aabb, const vec3& o, const vec3& d) {
	return dot(unwarp_position(coord->pos.p, aabb) - o, d);
}

// Walks two runs of samples that are each sorted by t as if they were one.
inline __device__ uint32_t next_by_t(
	uint32_t& ia, uint32_t ia_end, uint32_t& ib, uint32_t ib_end, PitchedPtr<NerfCoordinate> coords, const BoundingBox& aabb, const vec3& o, const vec3& d
) {
	if (ib >= ib_end) {
		return ia++;
	}
	if (ia >= ia_end) {
		return ib++;
	}
	return sample_t(coords(ia), aabb, o, d) <= sample_t(coords(ib), aabb, o, d) ? ia++ : ib++;
}

inline __device__ void emit_importance_samples(
	PitchedPtr<NerfCoordinate> coords,
	uint32_t out,
	uint32_t& k,
	uint32_t n_importance,
	float cdf,
	float w,
	const vec3& o,
	const vec3& d,
	float t0,
	float dt,
	const NerfCoordinate* c,
	const BoundingBox& aabb
) {
	while (k < n_importance) {
		const float u = clamp(((float)k + 0.5f) / (float)n_importance, 1e-6f, 1.0f - 1e-5f);
		if (u >= cdf + w) {
			return;
		}
		const vec3 p = o + d * (t0 + (w > 1e-12f ? (u - cdf) / w : 0.5f) * dt);
		coords(out + k)->set_with_optional_extra_dims(warp_position(p, aabb), c->dir.d, warp_dt(dt), c->get_extra_dims(), coords.stride_in_bytes);
		++k;
	}
}

__global__ void importance_sample_nerf(
	const uint32_t n_rays,
	BoundingBox aabb,
	const uint32_t* __restrict__ rays_counter,
	const Ray* __restrict__ rays_in_unnormalized,
	const uint32_t* __restrict__ numsteps_in,
	const network_precision_t* __restrict__ sdf_in,
	const network_precision_t* __restrict__ anisotropy_in,
	const network_precision_t* __restrict__ sdf_round1,
	const network_precision_t* __restrict__ anisotropy_round1,
	uint32_t* __restrict__ round1_ray_slot,
	uint32_t* __restrict__ round1_ray_counter,
	vec3* __restrict__ round1_pos_out,
	PitchedPtr<NerfCoordinate> coords,
	uint32_t n_importance,
	uint32_t round,
	EProjectedArea projected_area,
	ENoise noise
) {
	const uint32_t i = threadIdx.x + blockIdx.x * blockDim.x;
	if (i >= *rays_counter) {
		return;
	}

	const uint32_t numsteps = numsteps_in[i * 2 + 0];
	const uint32_t base = numsteps_in[i * 2 + 1];
	if (numsteps < 2) {
		return;
	}

	const vec3 o = rays_in_unnormalized[i].o;
	const vec3 d = normalize(rays_in_unnormalized[i].d);

	const uint32_t ia_end = base + numsteps;
	const uint32_t ib_beg = ia_end;
	const uint32_t ib_end = ib_beg + round * n_importance;
	const uint32_t r1_base = (round == 1 && sdf_round1) ? round1_ray_slot[i] * n_importance : 0u;

	auto get_sdf = [&](uint32_t idx) -> float {
		return (sdf_round1 && idx >= ib_beg) ? (float)sdf_round1[r1_base + (idx - ib_beg)] : (float)sdf_in[idx];
	};
	auto get_aniso = [&](uint32_t idx) -> float {
		return (anisotropy_round1 && idx >= ib_beg) ? (float)anisotropy_round1[r1_base + (idx - ib_beg)] : (float)anisotropy_in[idx];
	};

	// Sharp enough to resolve the crossing, loose enough not to miss it on a coarse ray; halved for the narrower Gaussian.
	const float dt0 = unwarp_dt(coords(base)->dt);
	const float inv_s = (noise == ENoise::Gaussian ? clamp(0.32f / dt0, 32.0f, 512.0f) : clamp(0.64f / dt0, 64.0f, 1024.0f)) * (float)(round + 1);

	// A sample's stored dt is the dt of the coarse step it came from, so it can overrun the
	// next sample. One-sample lookahead gives each bin the spacing the merge will end up with.
	float sum = 0.0f;
	{
		float T = 1.0f;
		uint32_t ia = base, ib = ib_beg;
		uint32_t prev = next_by_t(ia, ia_end, ib, ib_end, coords, aabb, o, d);
		float t_prev = sample_t(coords(prev), aabb, o, d);
		while (ia < ia_end || ib < ib_end) {
			const uint32_t cur = next_by_t(ia, ia_end, ib, ib_end, coords, aabb, o, d);
			const float t_cur = sample_t(coords(cur), aabb, o, d);
			const float dt = fminf(unwarp_dt(coords(prev)->dt), t_cur - t_prev);
			const float s_prev = get_sdf(prev), s_cur = get_sdf(cur);
			const float cos_val = clamp((s_cur - s_prev) / fmaxf(dt, 1e-6f), -1e3f, 1e3f);
			const float an = anisotropy(0.5f * (get_aniso(prev) + get_aniso(cur)));
			const float a = neus_alpha(0.5f * (s_prev + s_cur), cos_val, 1.0f, an, dt, inv_s, 1.0f, projected_area, noise).alpha;
			sum += a * T;
			T *= 1.0f - a;
			prev = cur;
			t_prev = t_cur;
		}
		// No next sample to estimate a slope from; 0 is the neutral (non-decreasing) default.
		sum += neus_alpha(get_sdf(prev), 0.0f, 1.0f, anisotropy(get_aniso(prev)), unwarp_dt(coords(prev)->dt), inv_s, 1.0f, projected_area, noise).alpha * T;
	}

	const float inv_sum = 1.0f / fmaxf(sum, 1e-6f);
	const uint32_t out = ib_end;

	uint32_t k = 0;
	{
		float T = 1.0f, cdf = 0.0f;
		uint32_t ia = base, ib = ib_beg;
		uint32_t prev = next_by_t(ia, ia_end, ib, ib_end, coords, aabb, o, d);
		float t_prev = sample_t(coords(prev), aabb, o, d);
		bool done = false;
		while (!done && k < n_importance) {
			float dt;
			if (ia < ia_end || ib < ib_end) {
				const uint32_t cur = next_by_t(ia, ia_end, ib, ib_end, coords, aabb, o, d);
				const float t_cur = sample_t(coords(cur), aabb, o, d);
				dt = fminf(unwarp_dt(coords(prev)->dt), t_cur - t_prev);

				const NerfCoordinate* c = coords(prev);
				const float s_prev = get_sdf(prev), s_cur = get_sdf(cur);
				const float cos_val = clamp((s_cur - s_prev) / fmaxf(dt, 1e-6f), -1e3f, 1e3f);
				const float an = anisotropy(0.5f * (get_aniso(prev) + get_aniso(cur)));
				const float a = neus_alpha(0.5f * (s_prev + s_cur), cos_val, 1.0f, an, dt, inv_s, 1.0f, projected_area, noise).alpha;
				const float w = a * T * inv_sum;
				T *= 1.0f - a;
				emit_importance_samples(coords, out, k, n_importance, cdf, w, o, d, t_prev, dt, c, aabb);
				cdf += w;

				prev = cur;
				t_prev = t_cur;
			} else {
				dt = unwarp_dt(coords(prev)->dt);
				const NerfCoordinate* c = coords(prev);
				// No next sample to estimate a slope from; 0 is the neutral (non-decreasing) default.
				const float a = neus_alpha(get_sdf(prev), 0.0f, 1.0f, anisotropy(get_aniso(prev)), dt, inv_s, 1.0f, projected_area, noise).alpha;
				emit_importance_samples(coords, out, k, n_importance, cdf, a * T * inv_sum, o, d, t_prev, dt, c, aabb);
				// A clamped weight sum can leave the tail of the CDF unreached; park the rest at
				// the far end of the last bin, where the merge collapses them to zero-length dt.
				while (k < n_importance) {
					coords(out + k)->set_with_optional_extra_dims(
						warp_position(o + d * (t_prev + dt), aabb), c->dir.d, warp_dt(dt), c->get_extra_dims(), coords.stride_in_bytes
					);
					++k;
				}
				done = true;
			}
		}
	}

	if (round == 0 && round1_pos_out) {
		const uint32_t slot = atomicAdd(round1_ray_counter, 1);
		round1_ray_slot[i] = slot;
		vec3* dst = round1_pos_out + (size_t)slot * n_importance;
		for (uint32_t j = 0; j < n_importance; ++j) {
			dst[j] = coords(out + j)->pos.p;
		}
	}
}

__global__ void merge_importance_samples_nerf(
	const uint32_t n_rays,
	BoundingBox aabb,
	const uint32_t* __restrict__ rays_counter,
	const Ray* __restrict__ rays_in_unnormalized,
	uint32_t* __restrict__ numsteps_in,
	PitchedPtr<NerfCoordinate> coords,
	PitchedPtr<NerfCoordinate> scratch,
	uint32_t n_importance
) {
	const uint32_t i = threadIdx.x + blockIdx.x * blockDim.x;
	if (i >= *rays_counter) {
		return;
	}

	const uint32_t numsteps = numsteps_in[i * 2 + 0];
	const uint32_t base = numsteps_in[i * 2 + 1];
	if (numsteps < 2) {
		return;
	}

	const uint32_t n_extra = 2 * n_importance;
	const vec3 o = rays_in_unnormalized[i].o;
	const vec3 d = normalize(rays_in_unnormalized[i].d);

	scratch += i * n_extra;

	{
		uint32_t ia = base + numsteps, ib = ia + n_importance;
		const uint32_t ia_end = ib, ib_end = ib + n_importance;
		for (uint32_t k = 0; k < n_extra; ++k) {
			scratch(k)->copy(*coords(next_by_t(ia, ia_end, ib, ib_end, coords, aabb, o, d)), scratch.stride_in_bytes);
		}
	}

	// Back to front, so the coarse run is only overwritten at slots already consumed.
	{
		int32_t ia = (int32_t)numsteps - 1;
		int32_t ib = (int32_t)n_extra - 1;
		for (int32_t k = (int32_t)(numsteps + n_extra) - 1; k >= 0; --k) {
			const bool take_scratch = ia < 0 ||
				(ib >= 0 && sample_t(scratch(ib), aabb, o, d) > sample_t(coords(base + ia), aabb, o, d));
			if (take_scratch) {
				coords(base + k)->copy(*scratch(ib--), coords.stride_in_bytes);
			} else {
				coords(base + k)->copy(*coords(base + ia--), coords.stride_in_bytes);
			}
		}
	}

	// dt must not exceed the spacing to the next sample: the DDA skips empty voxels, so a
	// raw gap would hand neus_alpha a huge dt and paint solid surface into empty space.
	{
		const uint32_t total = numsteps + n_extra;
		float t_next = sample_t(coords(base + total - 1), aabb, o, d);
		for (int32_t k = (int32_t)total - 2; k >= 0; --k) {
			NerfCoordinate* c = coords(base + k);
			const float t = sample_t(c, aabb, o, d);
			c->dt = warp_dt(fminf(unwarp_dt(c->dt), t_next - t));
			t_next = t;
		}
		numsteps_in[i * 2 + 0] = total;
	}
}

static void infer_nerf_samples(
	cudaStream_t stream,
	NerfNetwork<network_precision_t>& network,
	const BoundingBox& aabb,
	const NerfRayBatch& batch,
	uint32_t n_rays,
	uint32_t n_importance,
	EProjectedArea projected_area,
	ENoise noise,
	const GPUMatrix<float>& coords,
	GPUMatrix<network_precision_t>& output,
	bool use_inference_params,
	bool max_level_rand_training = false
) {
	// Keep the same weight layout through both importance rounds and foreground inference.
	ScopeGuard density_jit_guard;
	if (network.can_jit_density()) {
		network.density_model()->set_jit_fusion(true);
		density_jit_guard = network.density_model()->jit_guard(stream, use_inference_params);
	}

	if (n_importance > 0) {
		const uint32_t n_samples = coords.n();
		const uint32_t sdf_width = network.padded_density_output_width();
		// Each eligible ray reserved at least two coarse samples plus both importance rounds.
		const uint32_t max_rays = std::min(n_rays, n_samples / (2 + 2 * n_importance));
		const uint32_t packed_size = next_multiple(max_rays * n_importance, BATCH_SIZE_GRANULARITY);
		// Random grid levels are indexed by the original sample slots.
		const bool pack = packed_size > 0 && packed_size < n_samples && !max_level_rand_training;
		const uint32_t n_packed = pack ? packed_size : 0;

		GPUMemoryArena::Allocation alloc;
		auto scratch = allocate_workspace_and_distribute<network_precision_t, float, vec3, network_precision_t, uint32_t, uint32_t>(
			stream, &alloc, n_samples * sdf_width, 2 * n_importance * n_rays * coords.m(),
			n_packed, n_packed * sdf_width, pack ? n_rays : 0u, pack ? 1u : 0u
		);
		auto* sdf = std::get<0>(scratch);
		PitchedPtr<NerfCoordinate> merge_coords((NerfCoordinate*)std::get<1>(scratch), 1, 0, network.n_extra_dims() * sizeof(float));
		auto* packed_pos = pack ? std::get<2>(scratch) : nullptr;
		auto* packed_sdf = pack ? std::get<3>(scratch) : nullptr;
		auto* ray_slot = pack ? std::get<4>(scratch) : nullptr;
		auto* packed_counter = pack ? std::get<5>(scratch) : nullptr;
		if (pack) {
			CUDA_CHECK_THROW(cudaMemsetAsync(packed_counter, 0, sizeof(uint32_t), stream));
			CUDA_CHECK_THROW(cudaMemsetAsync(packed_pos, 0, n_packed * sizeof(vec3), stream));
		}

		for (uint32_t round = 0; round < 2; ++round) {
			const bool reuse_coarse = round == 1 && pack;
			if (reuse_coarse) {
				GPUMatrix<float> input((float*)packed_pos, 3, n_packed);
				GPUMatrix<network_precision_t, RM> values(packed_sdf, sdf_width, n_packed);
				network.density(stream, input, values, use_inference_params);
			} else {
				GPUMatrix<network_precision_t, RM> values(sdf, sdf_width, n_samples);
				network.density(stream, coords, values, use_inference_params);
			}
			linear_kernel(
				importance_sample_nerf, 0, stream, n_rays, aabb, batch.ray_counter, batch.rays, batch.numsteps,
				sdf, sdf + ANISOTROPY_CHANNEL * n_samples,
				reuse_coarse ? packed_sdf : nullptr, reuse_coarse ? packed_sdf + ANISOTROPY_CHANNEL * n_packed : nullptr,
				ray_slot, packed_counter, round == 0 ? packed_pos : nullptr, batch.coords, n_importance, round, projected_area, noise
			);
		}
		linear_kernel(
			merge_importance_samples_nerf, 0, stream, n_rays, aabb, batch.ray_counter, batch.rays, batch.numsteps,
			batch.coords, merge_coords, n_importance
		);
	}

	network.inference_mixed_precision(stream, coords, output, use_inference_params);
}

__global__ void generate_render_samples_nerf(
	const uint32_t n_rays,
	BoundingBox aabb,
	BoundingBox render_aabb,
	mat3 render_aabb_to_local,
	uint32_t sample_index,
	const NerfPayload* __restrict__ payloads,
	const uint32_t* __restrict__ alive_indices,
	NerfRayBatch batch,
	const uint8_t* __restrict__ density_grid,
	uint32_t max_mip,
	uint32_t n_samples_per_ray,
	const float* __restrict__ extra_dims,
	uint32_t n_importance,
	bool keep_short_rays
) {
	const uint32_t i = threadIdx.x + blockIdx.x * blockDim.x;
	if (i >= n_rays) {
		return;
	}

	const uint32_t payload_idx = alive_indices[i];
	const NerfPayload& payload = payloads[payload_idx];
	const vec3 o = payload.origin;
	const vec3 d = normalize(payload.dir);
	const vec2 t_train = aabb.ray_intersect(o, d);
	const vec2 t_render = render_aabb.ray_intersect(render_aabb_to_local * o, render_aabb_to_local * d);
	const vec2 tminmax = {fmaxf(fmaxf(t_train.x, t_render.x), 0.0f), fminf(t_train.y, t_render.y)};

	sample_occupied_ray(
		batch, payload_idx, {o, d}, d, tminmax, aabb, density_grid, max_mip,
		n_samples_per_ray, n_importance, keep_short_rays, ld_random_val(sample_index, payload.idx * 786433), extra_dims
	);
}

__global__ void compact_alive_rays_nerf(const uint32_t n_rays, const NerfPayload* __restrict__ payloads, uint32_t* __restrict__ counter, uint32_t* __restrict__ indices_out) {
	const uint32_t i = threadIdx.x + blockIdx.x * blockDim.x;
	if (i < n_rays && payloads[i].alive) {
		indices_out[atomicAdd(counter, 1)] = i;
	}
}

__global__ void composite_render_samples_nerf(
	const uint32_t n_rays,
	const uint32_t* __restrict__ rays_counter,
	BoundingBox aabb,
	mat4x3 camera_matrix,
	float depth_scale,
	bool is_360,
	const NerfPayload* __restrict__ payloads,
	const uint32_t* __restrict__ ray_indices,
	const uint32_t* __restrict__ numsteps_in,
	PitchedPtr<const NerfCoordinate> coords,
	const network_precision_t* __restrict__ network_output,
	uint32_t padded_output_width,
	ERenderMode render_mode,
	ENerfActivation rgb_activation,
	int show_accel,
	float inv_s,
	float cos_anneal_ratio,
	EProjectedArea projected_area,
	ENoise noise,
	uint32_t* __restrict__ hit_counter,
	vec4* __restrict__ hit_rgba,
	float* __restrict__ hit_depth,
	NerfPayload* __restrict__ hit_payloads
) {
	const uint32_t i = threadIdx.x + blockIdx.x * blockDim.x;
	if (i >= *rays_counter) {
		return;
	}

	NerfPayload payload = payloads[ray_indices[i]];
	const uint32_t numsteps = numsteps_in[i * 2 + 0];
	const uint32_t base = numsteps_in[i * 2 + 1];
	coords += base;
	network_output += base * padded_output_width;

	const vec3 origin = payload.origin;
	const vec3 cam_fwd = camera_matrix[2];
	vec4 rgba = vec4(0.0f);
	float depth = 0.0f;
	float T = 1.0f;
	uint32_t j = 0;
	for (; j < numsteps && T >= 1e-4f; ++j, network_output += padded_output_width) {
		const tvec<network_precision_t, 4> local_network_output = *(const tvec<network_precision_t, 4>*)network_output;
		const vec3 grad = {(float)network_output[4], (float)network_output[5], (float)network_output[6]};
		const NerfCoordinate* input = coords(j);
		const vec3 pos = unwarp_position(input->pos.p, aabb);
		const vec3 dir = normalize(unwarp_direction(input->dir.d));
		const float alpha = show_accel >= 0 ? 1.0f : neus_alpha(float(local_network_output[3]), dot(dir, grad), length(grad), anisotropy(network_output[ANISOTROPY_ROW]), unwarp_dt(input->dt), inv_s, cos_anneal_ratio, projected_area, noise).alpha;
		const float weight = alpha * T;
		T *= 1.0f - alpha;

		vec3 rgb = network_to_rgb_vec(local_network_output, rgb_activation);
		if (render_mode == ERenderMode::Normals) {
			const vec3 n = normalize(grad);
			rgb = {n.z, n.x, n.y};
		} else if (render_mode == ERenderMode::Positions) {
			rgb = (pos - 0.5f) / 2.0f + 0.5f;
		} else if (render_mode == ERenderMode::EncodingVis) {
			rgb = input->pos.p;
		} else if (render_mode == ERenderMode::Depth) {
			rgb = vec3((is_360 ? distance(pos, origin) : dot(cam_fwd, pos - origin)) * depth_scale);
		} else if (render_mode == ERenderMode::AO) {
			rgb = vec3(alpha);
		}

		if (show_accel >= 0) {
			const uint32_t mip = max((uint32_t)show_accel, mip_from_pos(pos));
			const uint32_t res = NERF_GRIDSIZE() >> mip;
			default_rng_t rng((int)(pos.x * res) + (int)(pos.y * res) * 232323 + (int)(pos.z * res) * 727272);
			rgb.x = 1.f - mip * (1.f / (NERF_CASCADES() - 1));
			rgb.y = rng.next_float();
			rgb.z = rng.next_float();
		}

		rgba += vec4(rgb * weight, weight);
		if (weight > payload.max_weight) {
			payload.max_weight = weight;
			depth = is_360 ? distance(pos, camera_matrix[3]) : dot(cam_fwd, pos - camera_matrix[3]);
		}
	}

	payload.n_steps = j;
	if (rgba.a > 0.001f) {
		const uint32_t k = atomicAdd(hit_counter, 1);
		hit_rgba[k] = rgba;
		hit_depth[k] = depth;
		hit_payloads[k] = payload;
	}
}

// rgb blur: gt colour averaged over a pixel of side 2r + 1.
inline __device__ vec4 read_rgba_window(vec2 uv, const TrainingImageMetadata& m, bool opaque, float r) {
	const ivec2 c = image_pos(uv, m.resolution);
	const int n = (int)ceilf(r);
	const float w = r - floorf(r);
	vec4 sum(0.0f);
	float weight = 0.0f;
	for (int dy = -n; dy <= n; ++dy) {
		for (int dx = -n; dx <= n; ++dx) {
			const ivec2 px = c + ivec2{dx, dy};
			if (px.x < 0 || px.y < 0 || px.x >= m.resolution.x || px.y >= m.resolution.y) {
				continue;
			}

			const vec2 pos = (vec2(px) + 0.5f) / vec2(m.resolution);
			const vec4 v = opaque ? read_rgba_opaque(pos, m.resolution, m.pixels) : read_rgba(pos, m.resolution, m.pixels, m.image_data_type);
			if (v.x < 0.0f) {
				continue;
			}

			const float k = (abs(dx) <= r ? 1.0f : w) * (abs(dy) <= r ? 1.0f : w);
			sum += k * v;
			weight += k;
		}
	}

	return sum / weight;
}

__global__ void compute_loss_kernel_train_nerf(
	const uint32_t n_rays,
	BoundingBox aabb,
	const uint32_t n_rays_total,
	default_rng_t rng,
	const uint32_t max_samples_compacted,
	const uint32_t* __restrict__ rays_counter,
	float loss_scale,
	int padded_output_width,
	Buffer2DView<const vec4> envmap,
	float* __restrict__ envmap_gradient,
	const ivec2 envmap_resolution,
	ELossType envmap_loss_type,
	vec3 background_color,
	EColorSpace color_space,
	bool train_with_random_bg_color,
	bool train_in_linear_colors,
	const uint32_t n_training_images,
	const TrainingImageMetadata* __restrict__ metadata,
	const network_precision_t* network_output,
	uint32_t* __restrict__ numsteps_counter,
	const uint32_t* __restrict__ ray_indices_in,
	const Ray* __restrict__ rays_in_unnormalized,
	uint32_t* __restrict__ numsteps_in,
	PitchedPtr<const NerfCoordinate> coords_in,
	PitchedPtr<NerfCoordinate> coords_out,
	network_precision_t* dloss_doutput,
	ELossType loss_type,
	ELossType depth_loss_type,
	float* __restrict__ loss_output,
	bool max_level_rand_training,
	float* __restrict__ max_level_compacted_ptr,
	ENerfActivation rgb_activation,
	ENerfActivation density_activation,
	bool snap_to_pixel_centers,
	float* __restrict__ error_map,
	const float* __restrict__ cdf_x_cond_y,
	const float* __restrict__ cdf_y,
	const float* __restrict__ cdf_img,
	const ivec2 error_map_res,
	const ivec2 error_map_cdf_res,
	const float* __restrict__ sharpness_data,
	ivec2 sharpness_resolution,
	float* __restrict__ sharpness_grid,
	float* __restrict__ density_grid,
	const float* __restrict__ mean_density_ptr,
	uint32_t max_mip,
	const vec3* __restrict__ exposure,
	vec3* __restrict__ exposure_gradient,
	float depth_supervision_lambda,
	float rgb_blur_radius,
	float near_distance,
	float inv_s,
	float cos_anneal_ratio,
	EProjectedArea projected_area,
	ENoise noise,
	float eikonal_weight,
	float curvature_weight,
	float fd_offset,
	const network_precision_t* __restrict__ bg_network_output,
	network_precision_t* __restrict__ bg_dloss_doutput,
	const float* __restrict__ bg_dt,
	uint32_t n_samples_bg,
	int bg_padded_output_width,
	ENerfActivation bg_rgb_activation,
	ENerfActivation bg_density_activation,
	float* __restrict__ variance_gradient
) {
	const uint32_t i = threadIdx.x + blockIdx.x * blockDim.x;
	if (i >= *rays_counter) {
		return;
	}

	// grab the number of samples for this ray, and the first sample
	uint32_t numsteps = numsteps_in[i * 2 + 0];
	uint32_t base = numsteps_in[i * 2 + 1];

	coords_in += base;
	network_output += base * padded_output_width;

	float T = 1.f;

	float EPSILON = 1e-4f;

	vec3 rgb_ray = vec3(0.0f);
	vec3 hitpoint = vec3(0.0f);

	float depth_ray = 0.f;
	uint32_t compacted_numsteps = 0;
	vec3 ray_o = rays_in_unnormalized[i].o;
	for (; compacted_numsteps < numsteps; ++compacted_numsteps) {
		if (T < EPSILON) {
			break;
		}

		const tvec<network_precision_t, 4> local_network_output = *(tvec<network_precision_t, 4>*)network_output;
		const vec3 rgb = network_to_rgb_vec(local_network_output, rgb_activation);
		const vec3 pos = unwarp_position(coords_in.ptr->pos.p, aabb);
		const float dt = unwarp_dt(coords_in.ptr->dt);
		float cur_depth = distance(pos, ray_o);

		const vec3 grad = {(float)network_output[4], (float)network_output[5], (float)network_output[6]};
		const vec3 dir = normalize(unwarp_direction(coords_in.ptr->dir.d));
		const float alpha = neus_alpha(float(local_network_output[3]), dot(dir, grad), length(grad), anisotropy(network_output[ANISOTROPY_ROW]), dt, inv_s, cos_anneal_ratio, projected_area, noise).alpha;
		const float weight = alpha * T;
		rgb_ray += weight * rgb;
		hitpoint += weight * pos;
		depth_ray += weight * cur_depth;
		T *= (1.f - alpha);

		network_output += padded_output_width;
		coords_in += 1;
	}
	const float opacity = 1.0f - T;
	if (opacity > 0.0f) hitpoint /= opacity;

	// Must be same seed as above to obtain the same
	// background color.
	uint32_t ray_idx = ray_indices_in[i];
	rng.advance(ray_idx * N_MAX_RANDOM_SAMPLES_PER_RAY());

	float img_pdf = 1.0f;
	uint32_t img = image_idx(ray_idx, n_rays, n_rays_total, n_training_images, cdf_img, &img_pdf);
	ivec2 resolution = metadata[img].resolution;

	float uv_pdf = 1.0f;
	vec2 uv = nerf_random_image_pos_training(rng, resolution, snap_to_pixel_centers, cdf_x_cond_y, cdf_y, error_map_cdf_res, img, &uv_pdf);
	float max_level = max_level_rand_training ? (random_val(rng) * 2.0f) : 1.0f; // Multiply by 2 to ensure 50% of training is at max level
	rng.advance(1);                                                              // motionblur_time

	if (train_with_random_bg_color) {
		background_color = random_val_3d(rng);
	}
	vec3 pre_envmap_background_color = background_color = srgb_to_linear(background_color);

	// Composit background behind envmap
	vec4 envmap_value;
	vec3 dir;
	if (envmap) {
		dir = normalize(rays_in_unnormalized[i].d);
		envmap_value = read_envmap(envmap, dir);
		background_color = envmap_value.rgb() + background_color * (1.0f - envmap_value.a);
	}

	vec3 exposure_scale = exp(0.6931471805599453f * exposure[img]);
	// vec3 rgbtarget = composit_and_lerp(uv, resolution, img, training_images, background_color, exposure_scale);
	// vec3 rgbtarget = composit(uv, resolution, img, training_images, background_color, exposure_scale);
	vec4 texsamp = read_rgba_window(uv, metadata[img], bg_network_output, rgb_blur_radius);

	vec3 rgbtarget;
	if (train_in_linear_colors || color_space == EColorSpace::Linear) {
		rgbtarget = exposure_scale * texsamp.rgb() + (1.0f - texsamp.a) * background_color;

		if (!train_in_linear_colors) {
			rgbtarget = linear_to_srgb(rgbtarget);
			background_color = linear_to_srgb(background_color);
		}
	} else if (color_space == EColorSpace::SRGB) {
		background_color = linear_to_srgb(background_color);
		if (texsamp.a > 0) {
			rgbtarget = linear_to_srgb(exposure_scale * texsamp.rgb() / texsamp.a) * texsamp.a + (1.0f - texsamp.a) * background_color;
		} else {
			rgbtarget = background_color;
		}
	}

	if (compacted_numsteps == numsteps) {
		if (bg_network_output) {
			const network_precision_t* bg_out = bg_network_output + (size_t)i * n_samples_bg * bg_padded_output_width;
			const float* bg_dt_ray = bg_dt + (size_t)i * n_samples_bg;
			for (uint32_t j = 0; j < n_samples_bg && T >= EPSILON; ++j) {
				const tvec<network_precision_t, 4> bg_val = *(tvec<network_precision_t, 4>*)bg_out;
				const float density = network_to_density(float(bg_val[3]), bg_density_activation);
				const float alpha = 1.0f - __expf(-density * bg_dt_ray[j]);
				rgb_ray += alpha * T * network_to_rgb_vec(bg_val, bg_rgb_activation);
				T *= (1.0f - alpha);
				bg_out += bg_padded_output_width;
			}
		}

		// support arbitrary background colors
		rgb_ray += T * background_color;
	}

	// Step again, this time computing loss
	network_output -= padded_output_width * compacted_numsteps; // rewind the pointer
	coords_in -= compacted_numsteps;

	uint32_t compacted_base = atomicAdd(numsteps_counter, compacted_numsteps); // first entry in the array is a counter
	compacted_numsteps = min(max_samples_compacted - min(max_samples_compacted, compacted_base), compacted_numsteps);
	numsteps_in[i * 2 + 0] = compacted_numsteps;
	numsteps_in[i * 2 + 1] = compacted_base;
	if (compacted_numsteps == 0 && !bg_network_output) {
		return;
	}

	max_level_compacted_ptr += compacted_base;
	coords_out += compacted_base;

	dloss_doutput += compacted_base * padded_output_width;

	LossAndGradient lg = loss_and_gradient(rgbtarget, rgb_ray, loss_type);
	lg.loss /= img_pdf * uv_pdf;

	const ivec2 depth_res = metadata[img].depth_resolution.x > 0 ? metadata[img].depth_resolution : resolution;
	float target_depth = length(rays_in_unnormalized[i].d) *
		((depth_supervision_lambda > 0.0f && metadata[img].depth) ? read_depth(uv, depth_res, metadata[img].depth) : -1.0f);
	// Depth is normalized by the foreground opacity; near-empty rays get no depth loss.
	float depth_loss_gradient = target_depth > 0.0f && opacity > 0.01f ?
		depth_supervision_lambda * loss_and_gradient(vec3(target_depth), vec3(depth_ray / opacity), depth_loss_type).gradient.x : 0;

	// Note: dividing the gradient by the PDF would cause unbiased loss estimates.
	// Essentially: variance reduction, but otherwise the same optimization.
	// We _dont_ want that. If importance sampling is enabled, we _do_ actually want
	// to change the weighting of the loss function. So don't divide.
	// lg.gradient /= img_pdf * uv_pdf;

	float mean_loss = mean(lg.loss);
	if (loss_output) {
		loss_output[i] = mean_loss / (float)n_rays;
	}

	if (error_map) {
		const vec2 pos = clamp(uv * vec2(error_map_res) - 0.5f, 0.0f, vec2(error_map_res) - (1.0f + 1e-4f));
		const ivec2 pos_int = pos;
		const vec2 weight = pos - vec2(pos_int);

		ivec2 idx = clamp(pos_int, 0, resolution - 2);

		auto deposit_val = [&](int x, int y, float val) {
			atomicAdd(&error_map[img * product(error_map_res) + y * error_map_res.x + x], val);
		};

		if (sharpness_data && aabb.contains(hitpoint)) {
			ivec2 sharpness_pos = clamp(ivec2(uv * vec2(sharpness_resolution)), 0, sharpness_resolution - 1);
			float sharp = sharpness_data[img * product(sharpness_resolution) + sharpness_pos.y * sharpness_resolution.x + sharpness_pos.x] +
				1e-6f;

			// The maximum value of positive floats interpreted in uint format is the same as the maximum value of the floats.
			float grid_sharp = __uint_as_float(
				atomicMax((uint32_t*)&cascaded_grid_at(hitpoint, sharpness_grid, mip_from_pos(hitpoint, max_mip)), __float_as_uint(sharp))
			);
			grid_sharp = fmaxf(sharp, grid_sharp); // atomicMax returns the old value, so compute the new one locally.

			mean_loss *= fmaxf(sharp / grid_sharp, 0.01f);
		}

		deposit_val(idx.x, idx.y, (1 - weight.x) * (1 - weight.y) * mean_loss);
		deposit_val(idx.x + 1, idx.y, weight.x * (1 - weight.y) * mean_loss);
		deposit_val(idx.x, idx.y + 1, (1 - weight.x) * weight.y * mean_loss);
		deposit_val(idx.x + 1, idx.y + 1, weight.x * weight.y * mean_loss);
	}

	loss_scale /= n_rays;

	const float output_l2_reg = rgb_activation == ENerfActivation::Exponential ? 1e-4f : 0.0f;
	const float output_l1_reg_density = *mean_density_ptr < NERF_MIN_OPTICAL_THICKNESS() ? 1e-4f : 0.0f;

	// now do it again computing gradients
	vec3 rgb_ray2 = {0.f, 0.f, 0.f};
	float depth_ray2 = 0.f;
	float eikonal_loss = 0.f;
	float curvature_loss = 0.f;
	float dloss_by_dvariance = 0.f;
	T = 1.f;
	for (uint32_t j = 0; j < compacted_numsteps; ++j) {
		if (max_level_rand_training) {
			max_level_compacted_ptr[j] = max_level;
		}
		// Compact network inputs
		NerfCoordinate* coord_out = coords_out(j);
		const NerfCoordinate* coord_in = coords_in(j);
		coord_out->copy(*coord_in, coords_out.stride_in_bytes);

		const vec3 pos = unwarp_position(coord_in->pos.p, aabb);
		float depth = distance(pos, ray_o);

		float dt = unwarp_dt(coord_in->dt);
		const tvec<network_precision_t, 4> local_network_output = *(tvec<network_precision_t, 4>*)network_output;
		const vec3 rgb = network_to_rgb_vec(local_network_output, rgb_activation);
		const vec3 grad = {(float)network_output[4], (float)network_output[5], (float)network_output[6]};
		const vec3 dir = normalize(unwarp_direction(coord_in->dir.d));

		const float sdf = float(local_network_output[3]);
		const float grad_len = length(grad);
		const float a = anisotropy(network_output[ANISOTROPY_ROW]);
		const NeusAlpha na = neus_alpha(sdf, dot(dir, grad), grad_len, a, dt, inv_s, cos_anneal_ratio, projected_area, noise);
		const float alpha = na.alpha;
		const float weight = alpha * T;
		const float T_before = T;
		rgb_ray2 += weight * rgb;
		depth_ray2 += weight * depth;
		T *= (1.f - alpha);

		// suffix = (1-alpha)*(rest of the ray), so dsuffix/dalpha = -suffix/(1-alpha)
		const vec3 suffix = rgb_ray - rgb_ray2;
		const float one_minus_alpha = fmaxf(1.0f - alpha, 1e-4f);
		const vec3 dloss_by_drgb = weight * lg.gradient;

		tvec<network_precision_t, 4> local_dL_doutput;

		// chain rule to go from dloss/drgb to dloss/dmlp_output
		local_dL_doutput[0] = loss_scale *
			(dloss_by_drgb.x * network_to_rgb_derivative(local_network_output[0], rgb_activation) +
			 fmaxf(0.0f, output_l2_reg * (float)local_network_output[0])); // Penalize way too large color values
		local_dL_doutput[1] = loss_scale *
			(dloss_by_drgb.y * network_to_rgb_derivative(local_network_output[1], rgb_activation) +
			 fmaxf(0.0f, output_l2_reg * (float)local_network_output[1]));
		local_dL_doutput[2] = loss_scale *
			(dloss_by_drgb.z * network_to_rgb_derivative(local_network_output[2], rgb_activation) +
			 fmaxf(0.0f, output_l2_reg * (float)local_network_output[2]));

		const float depth_supervision = depth_loss_gradient != 0.0f ?
			depth_loss_gradient * dnormalized_depth_dalpha(T_before, depth, depth_ray - depth_ray2, depth_ray / opacity, opacity, 1.0f - opacity, one_minus_alpha) : 0.0f;
		const float dloss_by_dalpha = dot(lg.gradient, T_before * rgb - suffix / one_minus_alpha) + depth_supervision;

		local_dL_doutput[3] = loss_scale * dloss_by_dalpha * na.dalpha_dsdf;
		dloss_by_dvariance += dloss_by_dalpha * na.dalpha_dinv_s;

		eikonal_loss += (grad_len - 1.0f) * (grad_len - 1.0f);
		const vec3 deikonal_dgrad = grad_len > 1e-8f ? (2.0f * eikonal_weight * (grad_len - 1.0f) / (grad_len * compacted_numsteps)) * grad : vec3(0.0f);
		vec3 dloss_by_dgrad = dloss_by_dalpha * na.dalpha_dcos * dir + deikonal_dgrad;
		// "neus" has no |grad| term; skipping it keeps today's gradient bit for bit.
		if (projected_area != EProjectedArea::Neus && grad_len > 1e-8f) {
			dloss_by_dgrad += (dloss_by_dalpha * na.dalpha_dgrad_len / grad_len) * grad;
		}

		*(tvec<network_precision_t, 4>*)dloss_doutput = local_dL_doutput;
		dloss_doutput[4] = (network_precision_t)(loss_scale * dloss_by_dgrad.x);
		dloss_doutput[5] = (network_precision_t)(loss_scale * dloss_by_dgrad.y);
		dloss_doutput[6] = (network_precision_t)(loss_scale * dloss_by_dgrad.z);
		dloss_doutput[ANISOTROPY_ROW] = (network_precision_t)(loss_scale * dloss_by_dalpha * na.dalpha_da * -a * (1.0f - a));

		const float laplacian = laplacian_from_output((float)network_output[7], fd_offset);
		const float laplacian_sign = (float)((laplacian > 0.0f) - (laplacian < 0.0f)); // |x|' is 0 at 0
		curvature_loss += fabsf(laplacian);
		dloss_doutput[7] = (network_precision_t)laplacian_dloss_row(
			loss_scale * curvature_weight * laplacian_sign / compacted_numsteps, fd_offset
		);

		// A non-finite per-sample gradient would poison every param it reaches; drop just that entry.
		for (uint32_t k = 0; k < padded_output_width; ++k) {
			if (!isfinite((float)dloss_doutput[k])) {
				dloss_doutput[k] = (network_precision_t)0.0f;
			}
		}

		dloss_doutput += padded_output_width;
		network_output += padded_output_width;
	}

	if (bg_dloss_doutput && compacted_numsteps == numsteps) {
		const network_precision_t* bg_out = bg_network_output + (size_t)i * n_samples_bg * bg_padded_output_width;
		network_precision_t* bg_dL = bg_dloss_doutput + (size_t)i * n_samples_bg * bg_padded_output_width;
		const float* bg_dt_ray = bg_dt + (size_t)i * n_samples_bg;

		for (uint32_t j = 0; j < n_samples_bg && T >= EPSILON; ++j) {
			const tvec<network_precision_t, 4> bg_val = *(tvec<network_precision_t, 4>*)bg_out;
			const vec3 rgb = network_to_rgb_vec(bg_val, bg_rgb_activation);
			const float raw_density = float(bg_val[3]);
			const float dt = bg_dt_ray[j];
			const float alpha = 1.0f - __expf(-network_to_density(raw_density, bg_density_activation) * dt);
			const float weight = alpha * T;
			const float T_before = T;
			rgb_ray2 += weight * rgb;
			T *= (1.0f - alpha);

			const vec3 suffix = rgb_ray - rgb_ray2;
			const float one_minus_alpha = fmaxf(1.0f - alpha, 1e-4f);
			const vec3 dloss_by_drgb = weight * lg.gradient;

			tvec<network_precision_t, 4> local_dL_doutput;
			local_dL_doutput[0] = loss_scale * dloss_by_drgb.x * network_to_rgb_derivative(float(bg_val[0]), bg_rgb_activation);
			local_dL_doutput[1] = loss_scale * dloss_by_drgb.y * network_to_rgb_derivative(float(bg_val[1]), bg_rgb_activation);
			local_dL_doutput[2] = loss_scale * dloss_by_drgb.z * network_to_rgb_derivative(float(bg_val[2]), bg_rgb_activation);

			const float dloss_by_dalpha = dot(lg.gradient, T_before * rgb - suffix / one_minus_alpha);
			const float dalpha_ddensity = (1.0f - alpha) * dt;
			local_dL_doutput[3] = loss_scale * dloss_by_dalpha * dalpha_ddensity *
				network_to_density_derivative(raw_density, bg_density_activation);
			for (uint32_t k = 0; k < 4; ++k) {
				if (!isfinite((float)local_dL_doutput[k])) {
					local_dL_doutput[k] = (network_precision_t)0.0f;
				}
			}

			*(tvec<network_precision_t, 4>*)bg_dL = local_dL_doutput;
			bg_out += bg_padded_output_width;
			bg_dL += bg_padded_output_width;
		}
	}

	if (loss_output) {
		loss_output[i] += compacted_numsteps ? (eikonal_weight * eikonal_loss + curvature_weight * curvature_loss) / (float)(n_rays * compacted_numsteps) : 0.0f;
	}

	if (variance_gradient) {
		// d(inv_s)/d(variance) = 10 * inv_s, from inv_s = exp(10 * variance).
		const float dvariance = loss_scale * 10.0f * inv_s * dloss_by_dvariance;
		if (isfinite(dvariance)) {
			atomicAdd(variance_gradient, dvariance);
		}
	}

	if (exposure_gradient) {
		// Assume symmetric loss
		vec3 dloss_by_dgt = -lg.gradient / uv_pdf;

		if (!train_in_linear_colors) {
			dloss_by_dgt /= srgb_to_linear_derivative(rgbtarget);
		}

		// 2^exposure * log(2)
		vec3 dloss_by_dexposure = loss_scale * dloss_by_dgt * exposure_scale * 0.6931471805599453f;
		atomicAdd(&exposure_gradient[img].x, dloss_by_dexposure.x);
		atomicAdd(&exposure_gradient[img].y, dloss_by_dexposure.y);
		atomicAdd(&exposure_gradient[img].z, dloss_by_dexposure.z);
	}

	if (compacted_numsteps == numsteps && envmap_gradient) {
		vec3 loss_gradient = lg.gradient;
		if (envmap_loss_type != loss_type) {
			loss_gradient = loss_and_gradient(rgbtarget, rgb_ray, envmap_loss_type).gradient;
		}

		vec3 dloss_by_dbackground = T * loss_gradient;
		if (!train_in_linear_colors) {
			dloss_by_dbackground /= srgb_to_linear_derivative(background_color);
		}

		tvec<network_precision_t, 4> dL_denvmap;
		dL_denvmap[0] = loss_scale * dloss_by_dbackground.x;
		dL_denvmap[1] = loss_scale * dloss_by_dbackground.y;
		dL_denvmap[2] = loss_scale * dloss_by_dbackground.z;

		float dloss_by_denvmap_alpha = -dot(dloss_by_dbackground, pre_envmap_background_color);

		// dL_denvmap[3] = loss_scale * dloss_by_denvmap_alpha;
		dL_denvmap[3] = (network_precision_t)0;

		deposit_envmap_gradient(dL_denvmap, envmap_gradient, envmap_resolution, dir);
	}
}


struct BgRayFgState {
	vec3 rgb_ray;
	vec3 rgbtarget;
	vec3 hitpoint;
	vec2 uv;
	float depth_ray;
	float T_fg;
	float img_pdf;
	float uv_pdf;
	float max_level;
	uint32_t orig_base;
	uint32_t img;
	uint8_t emit_bg_grad;
};

__global__ void generate_active_background_samples_nerf(
	const uint32_t n_threads,
	const uint32_t chunk_rays,
	const uint32_t chunk_samples,
	const uint32_t n_rays,
	const uint32_t* __restrict__ bg_active_rays,
	const Ray* __restrict__ rays_in_unnormalized,
	default_rng_t rng,
	const uint32_t n_samples_bg,
	BoundingBox aabb,
	const uint32_t n_rays_total,
	const uint32_t n_training_images,
	const uint32_t* __restrict__ ray_indices_in,
	const float* __restrict__ cdf_img,
	const float* __restrict__ extra_dims_gpu,
	uint32_t n_extra_dims,
	float* __restrict__ bg_coords_out,
	float* __restrict__ bg_dt_out
) {
	const uint32_t k = threadIdx.x + blockIdx.x * blockDim.x;
	if (k >= n_threads) return;
	const uint32_t stride = BACKGROUND_INPUT_DIMS + n_extra_dims;
	if (k < chunk_rays) {
		const uint32_t i = bg_active_rays[k];
		const vec3 o = rays_in_unnormalized[i].o;
		const vec3 d = normalize(rays_in_unnormalized[i].d);
		rng.advance((size_t)(i + n_rays) * N_MAX_RANDOM_SAMPLES_PER_RAY());
		const float u = random_val(rng);
		const uint32_t img = image_idx(ray_indices_in[i], n_rays, n_rays_total, n_training_images, cdf_img);
		background_samples(o, d, aabb, u, n_samples_bg, extra_dims_gpu + img * n_extra_dims, n_extra_dims,
			bg_coords_out + (size_t)k * n_samples_bg * stride, bg_dt_out + (size_t)k * n_samples_bg);
	} else if (k == chunk_rays) {
		const uint32_t used = chunk_rays * n_samples_bg;
		for (uint32_t s = used; s < chunk_samples; ++s) {
			bg_dt_out[s] = 0.0f;
			float* dst = bg_coords_out + (size_t)s * stride;
			for (uint32_t d = 0; d < stride; ++d) dst[d] = 0.0f;
		}
	}
}

__global__ void foreground_prepass_bg_train_nerf(
	const uint32_t n_rays,
	BoundingBox aabb,
	const uint32_t n_rays_total,
	default_rng_t rng,
	const uint32_t max_samples_compacted,
	const uint32_t* __restrict__ rays_counter,
	int padded_output_width,
	vec3 background_color,
	EColorSpace color_space,
	bool train_in_linear_colors,
	const uint32_t n_training_images,
	const TrainingImageMetadata* __restrict__ metadata,
	const network_precision_t* network_output,
	uint32_t* __restrict__ numsteps_counter,
	const uint32_t* __restrict__ ray_indices_in,
	const Ray* __restrict__ rays_in_unnormalized,
	uint32_t* __restrict__ numsteps_in,
	PitchedPtr<const NerfCoordinate> coords_in,
	bool max_level_rand_training,
	ENerfActivation rgb_activation,
	bool snap_to_pixel_centers,
	const float* __restrict__ cdf_x_cond_y,
	const float* __restrict__ cdf_y,
	const float* __restrict__ cdf_img,
	const ivec2 error_map_cdf_res,
	const vec3* __restrict__ exposure,
	float rgb_blur_radius,
	float inv_s,
	float cos_anneal_ratio,
	EProjectedArea projected_area,
	ENoise noise,
	BgRayFgState* __restrict__ fg_state_out,
	uint32_t* __restrict__ bg_active_rays_out,
	uint32_t* __restrict__ bg_active_counter
) {
	const uint32_t i = threadIdx.x + blockIdx.x * blockDim.x;
	if (i >= *rays_counter) {
		return;
	}

	const uint32_t numsteps = numsteps_in[i * 2 + 0];
	const uint32_t base = numsteps_in[i * 2 + 1];

	coords_in += base;
	network_output += (size_t)base * padded_output_width;

	float T = 1.f;
	const float EPSILON = 1e-4f;
	vec3 rgb_ray = vec3(0.0f);
	vec3 hitpoint = vec3(0.0f);
	float depth_ray = 0.f;
	uint32_t compacted_numsteps = 0;
	const vec3 ray_o = rays_in_unnormalized[i].o;
	for (; compacted_numsteps < numsteps; ++compacted_numsteps) {
		if (T < EPSILON) {
			break;
		}
		const tvec<network_precision_t, 4> local_network_output = *(const tvec<network_precision_t, 4>*)network_output;
		const vec3 rgb = network_to_rgb_vec(local_network_output, rgb_activation);
		const vec3 pos = unwarp_position(coords_in.ptr->pos.p, aabb);
		const float dt = unwarp_dt(coords_in.ptr->dt);
		const float cur_depth = distance(pos, ray_o);

		const vec3 grad = {(float)network_output[4], (float)network_output[5], (float)network_output[6]};
		const vec3 dir = normalize(unwarp_direction(coords_in.ptr->dir.d));
		const float alpha = neus_alpha(float(local_network_output[3]), dot(dir, grad), length(grad), anisotropy(network_output[ANISOTROPY_ROW]), dt, inv_s, cos_anneal_ratio, projected_area, noise).alpha;
		const float weight = alpha * T;
		rgb_ray += weight * rgb;
		hitpoint += weight * pos;
		depth_ray += weight * cur_depth;
		T *= (1.f - alpha);

		network_output += padded_output_width;
		coords_in += 1;
	}
	const float opacity = 1.0f - T;
	if (opacity > 0.0f) hitpoint /= opacity;

	const uint32_t ray_idx = ray_indices_in[i];
	rng.advance(ray_idx * N_MAX_RANDOM_SAMPLES_PER_RAY());

	float img_pdf = 1.0f;
	const uint32_t img = image_idx(ray_idx, n_rays, n_rays_total, n_training_images, cdf_img, &img_pdf);
	const ivec2 resolution = metadata[img].resolution;

	float uv_pdf = 1.0f;
	const vec2 uv = nerf_random_image_pos_training(rng, resolution, snap_to_pixel_centers, cdf_x_cond_y, cdf_y, error_map_cdf_res, img, &uv_pdf);
	const float max_level = max_level_rand_training ? (random_val(rng) * 2.0f) : 1.0f;

	background_color = srgb_to_linear(background_color);
	const vec3 exposure_scale = exp(0.6931471805599453f * exposure[img]);
	const vec4 texsamp = read_rgba_window(uv, metadata[img], true, rgb_blur_radius);

	vec3 rgbtarget;
	if (train_in_linear_colors || color_space == EColorSpace::Linear) {
		rgbtarget = exposure_scale * texsamp.rgb() + (1.0f - texsamp.a) * background_color;
		if (!train_in_linear_colors) {
			rgbtarget = linear_to_srgb(rgbtarget);
			background_color = linear_to_srgb(background_color);
		}
	} else if (color_space == EColorSpace::SRGB) {
		background_color = linear_to_srgb(background_color);
		if (texsamp.a > 0) {
			rgbtarget = linear_to_srgb(exposure_scale * texsamp.rgb() / texsamp.a) * texsamp.a + (1.0f - texsamp.a) * background_color;
		} else {
			rgbtarget = background_color;
		}
	}

	const uint32_t orig_compacted = compacted_numsteps;
	const uint32_t compacted_base = atomicAdd(numsteps_counter, compacted_numsteps);
	compacted_numsteps = min(max_samples_compacted - min(max_samples_compacted, compacted_base), compacted_numsteps);
	numsteps_in[i * 2 + 0] = compacted_numsteps;
	numsteps_in[i * 2 + 1] = compacted_base;

	const bool reaches_bg = (orig_compacted == numsteps);
	const bool needs_bg_eval = reaches_bg && (T >= EPSILON);
	if (reaches_bg && !needs_bg_eval) {
		rgb_ray += T * background_color;
	}

	BgRayFgState st;
	st.rgb_ray = rgb_ray;
	st.rgbtarget = rgbtarget;
	st.hitpoint = hitpoint;
	st.uv = uv;
	st.depth_ray = depth_ray;
	st.T_fg = T;
	st.img_pdf = img_pdf;
	st.uv_pdf = uv_pdf;
	st.max_level = max_level;
	st.orig_base = base;
	st.img = img;
	st.emit_bg_grad = (compacted_numsteps == numsteps) ? 1 : 0;
	fg_state_out[i] = st;

	if (needs_bg_eval) {
		const uint32_t slot = atomicAdd(bg_active_counter, 1);
		bg_active_rays_out[slot] = i;
	}
}

__global__ void compute_bg_loss_chunk_kernel(
	const uint32_t n_threads,
	const uint32_t chunk_rays,
	const uint32_t chunk_samples,
	const uint32_t n_rays,
	const uint32_t n_samples_bg,
	const int bg_padded_output_width,
	float loss_scale,
	vec3 background_color,
	EColorSpace color_space,
	bool train_in_linear_colors,
	ELossType loss_type,
	ENerfActivation bg_rgb_activation,
	ENerfActivation bg_density_activation,
	const uint32_t* __restrict__ bg_active_rays,
	BgRayFgState* __restrict__ fg_state,
	const float* __restrict__ bg_dt,
	const network_precision_t* __restrict__ bg_network_output,
	network_precision_t* __restrict__ bg_dloss_doutput
) {
	const uint32_t k = threadIdx.x + blockIdx.x * blockDim.x;
	if (k >= n_threads) {
		return;
	}
	if (k == chunk_rays) {
		const uint32_t used = chunk_rays * n_samples_bg;
		for (uint32_t s = used; s < chunk_samples; ++s) {
			network_precision_t* dst = bg_dloss_doutput + (size_t)s * bg_padded_output_width;
			*(tvec<network_precision_t, 4>*)dst = tvec<network_precision_t, 4>((network_precision_t)0.0f);
		}
		return;
	}

	const uint32_t i = bg_active_rays[k];
	BgRayFgState st = fg_state[i];

	background_color = srgb_to_linear(background_color);
	if (!train_in_linear_colors) {
		background_color = linear_to_srgb(background_color);
	}

	const float EPSILON = 1e-4f;
	const network_precision_t* bg_out = bg_network_output + (size_t)k * n_samples_bg * bg_padded_output_width;
	network_precision_t* bg_dL = bg_dloss_doutput + (size_t)k * n_samples_bg * bg_padded_output_width;
	const float* bg_dt_ray = bg_dt + (size_t)k * n_samples_bg;

	vec3 rgb_ray = st.rgb_ray;
	float T = st.T_fg;
	for (uint32_t j = 0; j < n_samples_bg && T >= EPSILON; ++j) {
		const tvec<network_precision_t, 4> bg_val = *(const tvec<network_precision_t, 4>*)(bg_out + (size_t)j * bg_padded_output_width);
		const float density = network_to_density(float(bg_val[3]), bg_density_activation);
		const float alpha = 1.0f - __expf(-density * bg_dt_ray[j]);
		rgb_ray += alpha * T * network_to_rgb_vec(bg_val, bg_rgb_activation);
		T *= (1.0f - alpha);
	}
	rgb_ray += T * background_color;
	fg_state[i].rgb_ray = rgb_ray;

	const tvec<network_precision_t, 4> zero4((network_precision_t)0.0f);
	if (!st.emit_bg_grad) {
		for (uint32_t j = 0; j < n_samples_bg; ++j) {
			*(tvec<network_precision_t, 4>*)(bg_dL + (size_t)j * bg_padded_output_width) = zero4;
		}
		return;
	}

	const LossAndGradient lg = loss_and_gradient(st.rgbtarget, rgb_ray, loss_type);
	loss_scale /= n_rays;

	vec3 rgb_ray2 = st.rgb_ray;
	T = st.T_fg;
	uint32_t j = 0;
	for (; j < n_samples_bg && T >= EPSILON; ++j) {
		const tvec<network_precision_t, 4> bg_val = *(const tvec<network_precision_t, 4>*)(bg_out + (size_t)j * bg_padded_output_width);
		const vec3 rgb = network_to_rgb_vec(bg_val, bg_rgb_activation);
		const float raw_density = float(bg_val[3]);
		const float dt = bg_dt_ray[j];
		const float alpha = 1.0f - __expf(-network_to_density(raw_density, bg_density_activation) * dt);
		const float weight = alpha * T;
		const float T_before = T;
		rgb_ray2 += weight * rgb;
		T *= (1.0f - alpha);

		const vec3 suffix = rgb_ray - rgb_ray2;
		const float one_minus_alpha = fmaxf(1.0f - alpha, 1e-4f);
		const vec3 dloss_by_drgb = weight * lg.gradient;

		tvec<network_precision_t, 4> local_dL_doutput;
		local_dL_doutput[0] = loss_scale * dloss_by_drgb.x * network_to_rgb_derivative(float(bg_val[0]), bg_rgb_activation);
		local_dL_doutput[1] = loss_scale * dloss_by_drgb.y * network_to_rgb_derivative(float(bg_val[1]), bg_rgb_activation);
		local_dL_doutput[2] = loss_scale * dloss_by_drgb.z * network_to_rgb_derivative(float(bg_val[2]), bg_rgb_activation);

		const float dloss_by_dalpha = dot(lg.gradient, T_before * rgb - suffix / one_minus_alpha);
		const float dalpha_ddensity = (1.0f - alpha) * dt;
		local_dL_doutput[3] = loss_scale * dloss_by_dalpha * dalpha_ddensity *
			network_to_density_derivative(raw_density, bg_density_activation);
		for (uint32_t c = 0; c < 4; ++c) {
			if (!isfinite((float)local_dL_doutput[c])) {
				local_dL_doutput[c] = (network_precision_t)0.0f;
			}
		}
		*(tvec<network_precision_t, 4>*)(bg_dL + (size_t)j * bg_padded_output_width) = local_dL_doutput;
	}
	for (; j < n_samples_bg; ++j) {
		*(tvec<network_precision_t, 4>*)(bg_dL + (size_t)j * bg_padded_output_width) = zero4;
	}
}

__global__ void compute_fg_loss_after_bg_train_nerf(
	const uint32_t n_rays,
	BoundingBox aabb,
	const uint32_t* __restrict__ rays_counter,
	float loss_scale,
	int padded_output_width,
	bool train_in_linear_colors,
	const TrainingImageMetadata* __restrict__ metadata,
	const network_precision_t* network_output,
	const Ray* __restrict__ rays_in_unnormalized,
	const uint32_t* __restrict__ numsteps_in,
	const BgRayFgState* __restrict__ fg_state_in,
	PitchedPtr<const NerfCoordinate> coords_in,
	PitchedPtr<NerfCoordinate> coords_out,
	network_precision_t* dloss_doutput,
	ELossType loss_type,
	ELossType depth_loss_type,
	float* __restrict__ loss_output,
	bool max_level_rand_training,
	float* __restrict__ max_level_compacted_ptr,
	ENerfActivation rgb_activation,
	float* __restrict__ error_map,
	const ivec2 error_map_res,
	const float* __restrict__ sharpness_data,
	ivec2 sharpness_resolution,
	float* __restrict__ sharpness_grid,
	uint32_t max_mip,
	const vec3* __restrict__ exposure,
	vec3* __restrict__ exposure_gradient,
	float depth_supervision_lambda,
	float inv_s,
	float cos_anneal_ratio,
	EProjectedArea projected_area,
	ENoise noise,
	float eikonal_weight,
	float curvature_weight,
	float fd_offset,
	float* __restrict__ variance_gradient
) {
	const uint32_t i = threadIdx.x + blockIdx.x * blockDim.x;
	if (i >= *rays_counter) {
		return;
	}

	const BgRayFgState st = fg_state_in[i];
	const uint32_t compacted_numsteps = numsteps_in[i * 2 + 0];
	const uint32_t compacted_base = numsteps_in[i * 2 + 1];
	const float opacity = 1.0f - st.T_fg;
	const uint32_t img = st.img;
	const ivec2 resolution = metadata[img].resolution;

	LossAndGradient lg = loss_and_gradient(st.rgbtarget, st.rgb_ray, loss_type);
	lg.loss /= st.img_pdf * st.uv_pdf;

	const ivec2 depth_res = metadata[img].depth_resolution.x > 0 ? metadata[img].depth_resolution : resolution;
	const float target_depth = length(rays_in_unnormalized[i].d) *
		((depth_supervision_lambda > 0.0f && metadata[img].depth) ? read_depth(st.uv, depth_res, metadata[img].depth) : -1.0f);
	const float depth_loss_gradient = target_depth > 0.0f && opacity > 0.01f ?
		depth_supervision_lambda * loss_and_gradient(vec3(target_depth), vec3(st.depth_ray / opacity), depth_loss_type).gradient.x : 0.0f;

	float mean_loss = mean(lg.loss);
	if (loss_output) {
		loss_output[i] = mean_loss / (float)n_rays;
	}

	if (error_map) {
		const vec2 pos = clamp(st.uv * vec2(error_map_res) - 0.5f, 0.0f, vec2(error_map_res) - (1.0f + 1e-4f));
		const ivec2 pos_int = pos;
		const vec2 weight = pos - vec2(pos_int);
		const ivec2 idx = clamp(pos_int, 0, resolution - 2);

		auto deposit_val = [&](int x, int y, float val) {
			atomicAdd(&error_map[img * product(error_map_res) + y * error_map_res.x + x], val);
		};

		if (sharpness_data && aabb.contains(st.hitpoint)) {
			const ivec2 sharpness_pos = clamp(ivec2(st.uv * vec2(sharpness_resolution)), 0, sharpness_resolution - 1);
			const float sharp = sharpness_data[img * product(sharpness_resolution) + sharpness_pos.y * sharpness_resolution.x + sharpness_pos.x] + 1e-6f;
			float grid_sharp = __uint_as_float(
				atomicMax((uint32_t*)&cascaded_grid_at(st.hitpoint, sharpness_grid, mip_from_pos(st.hitpoint, max_mip)), __float_as_uint(sharp))
			);
			grid_sharp = fmaxf(sharp, grid_sharp);
			mean_loss *= fmaxf(sharp / grid_sharp, 0.01f);
		}

		deposit_val(idx.x, idx.y, (1 - weight.x) * (1 - weight.y) * mean_loss);
		deposit_val(idx.x + 1, idx.y, weight.x * (1 - weight.y) * mean_loss);
		deposit_val(idx.x, idx.y + 1, (1 - weight.x) * weight.y * mean_loss);
		deposit_val(idx.x + 1, idx.y + 1, weight.x * weight.y * mean_loss);
	}

	loss_scale /= n_rays;
	const float output_l2_reg = rgb_activation == ENerfActivation::Exponential ? 1e-4f : 0.0f;

	coords_in += st.orig_base;
	network_output += (size_t)st.orig_base * padded_output_width;
	max_level_compacted_ptr += compacted_base;
	coords_out += compacted_base;
	dloss_doutput += (size_t)compacted_base * padded_output_width;

	vec3 rgb_ray2 = {0.f, 0.f, 0.f};
	float depth_ray2 = 0.f;
	float eikonal_loss = 0.f;
	float curvature_loss = 0.f;
	float dloss_by_dvariance = 0.f;
	float T = 1.f;
	const vec3 ray_o = rays_in_unnormalized[i].o;
	for (uint32_t j = 0; j < compacted_numsteps; ++j) {
		if (max_level_rand_training) {
			max_level_compacted_ptr[j] = st.max_level;
		}
		NerfCoordinate* coord_out = coords_out(j);
		const NerfCoordinate* coord_in = coords_in(j);
		coord_out->copy(*coord_in, coords_out.stride_in_bytes);

		const vec3 pos = unwarp_position(coord_in->pos.p, aabb);
		const float depth = distance(pos, ray_o);
		const float dt = unwarp_dt(coord_in->dt);
		const tvec<network_precision_t, 4> local_network_output = *(const tvec<network_precision_t, 4>*)network_output;
		const vec3 rgb = network_to_rgb_vec(local_network_output, rgb_activation);
		const vec3 grad = {(float)network_output[4], (float)network_output[5], (float)network_output[6]};
		const vec3 dir = normalize(unwarp_direction(coord_in->dir.d));

		const float sdf = float(local_network_output[3]);
		const float grad_len = length(grad);
		const float a = anisotropy(network_output[ANISOTROPY_ROW]);
		const NeusAlpha na = neus_alpha(sdf, dot(dir, grad), grad_len, a, dt, inv_s, cos_anneal_ratio, projected_area, noise);
		const float alpha = na.alpha;
		const float weight = alpha * T;
		const float T_before = T;
		rgb_ray2 += weight * rgb;
		depth_ray2 += weight * depth;
		T *= (1.f - alpha);

		const vec3 suffix = st.rgb_ray - rgb_ray2;
		const float one_minus_alpha = fmaxf(1.0f - alpha, 1e-4f);
		const vec3 dloss_by_drgb = weight * lg.gradient;

		tvec<network_precision_t, 4> local_dL_doutput;
		local_dL_doutput[0] = loss_scale *
			(dloss_by_drgb.x * network_to_rgb_derivative(local_network_output[0], rgb_activation) +
			 fmaxf(0.0f, output_l2_reg * (float)local_network_output[0]));
		local_dL_doutput[1] = loss_scale *
			(dloss_by_drgb.y * network_to_rgb_derivative(local_network_output[1], rgb_activation) +
			 fmaxf(0.0f, output_l2_reg * (float)local_network_output[1]));
		local_dL_doutput[2] = loss_scale *
			(dloss_by_drgb.z * network_to_rgb_derivative(local_network_output[2], rgb_activation) +
			 fmaxf(0.0f, output_l2_reg * (float)local_network_output[2]));

		const float depth_supervision = depth_loss_gradient != 0.0f ?
			depth_loss_gradient * dnormalized_depth_dalpha(T_before, depth, st.depth_ray - depth_ray2, st.depth_ray / opacity, opacity, 1.0f - opacity, one_minus_alpha) : 0.0f;
		const float dloss_by_dalpha = dot(lg.gradient, T_before * rgb - suffix / one_minus_alpha) + depth_supervision;

		local_dL_doutput[3] = loss_scale * dloss_by_dalpha * na.dalpha_dsdf;
		dloss_by_dvariance += dloss_by_dalpha * na.dalpha_dinv_s;

		eikonal_loss += (grad_len - 1.0f) * (grad_len - 1.0f);
		const vec3 deikonal_dgrad = grad_len > 1e-8f ? (2.0f * eikonal_weight * (grad_len - 1.0f) / (grad_len * compacted_numsteps)) * grad : vec3(0.0f);
		vec3 dloss_by_dgrad = dloss_by_dalpha * na.dalpha_dcos * dir + deikonal_dgrad;
		if (projected_area != EProjectedArea::Neus && grad_len > 1e-8f) {
			dloss_by_dgrad += (dloss_by_dalpha * na.dalpha_dgrad_len / grad_len) * grad;
		}

		*(tvec<network_precision_t, 4>*)dloss_doutput = local_dL_doutput;
		dloss_doutput[4] = (network_precision_t)(loss_scale * dloss_by_dgrad.x);
		dloss_doutput[5] = (network_precision_t)(loss_scale * dloss_by_dgrad.y);
		dloss_doutput[6] = (network_precision_t)(loss_scale * dloss_by_dgrad.z);
		dloss_doutput[ANISOTROPY_ROW] = (network_precision_t)(loss_scale * dloss_by_dalpha * na.dalpha_da * -a * (1.0f - a));

		const float laplacian = laplacian_from_output((float)network_output[7], fd_offset);
		const float laplacian_sign = (float)((laplacian > 0.0f) - (laplacian < 0.0f));
		curvature_loss += fabsf(laplacian);
		dloss_doutput[7] = (network_precision_t)laplacian_dloss_row(
			loss_scale * curvature_weight * laplacian_sign / compacted_numsteps, fd_offset
		);

		for (uint32_t k = 0; k < padded_output_width; ++k) {
			if (!isfinite((float)dloss_doutput[k])) {
				dloss_doutput[k] = (network_precision_t)0.0f;
			}
		}

		dloss_doutput += padded_output_width;
		network_output += padded_output_width;
	}

	if (loss_output) {
		loss_output[i] += compacted_numsteps ? (eikonal_weight * eikonal_loss + curvature_weight * curvature_loss) / (float)(n_rays * compacted_numsteps) : 0.0f;
	}

	if (variance_gradient) {
		const float dvariance = loss_scale * 10.0f * inv_s * dloss_by_dvariance;
		if (isfinite(dvariance)) {
			atomicAdd(variance_gradient, dvariance);
		}
	}

	if (exposure_gradient) {
		const vec3 exposure_scale = exp(0.6931471805599453f * exposure[img]);
		vec3 dloss_by_dgt = -lg.gradient / st.uv_pdf;
		if (!train_in_linear_colors) {
			dloss_by_dgt /= srgb_to_linear_derivative(st.rgbtarget);
		}
		const vec3 dloss_by_dexposure = loss_scale * dloss_by_dgt * exposure_scale * 0.6931471805599453f;
		atomicAdd(&exposure_gradient[img].x, dloss_by_dexposure.x);
		atomicAdd(&exposure_gradient[img].y, dloss_by_dexposure.y);
		atomicAdd(&exposure_gradient[img].z, dloss_by_dexposure.z);
	}
}

__global__ void compute_cam_gradient_train_nerf(
	const uint32_t n_rays,
	const uint32_t n_rays_total,
	default_rng_t rng,
	const BoundingBox aabb,
	const uint32_t* __restrict__ rays_counter,
	const TrainingXForm* training_xforms,
	bool snap_to_pixel_centers,
	vec3* cam_pos_gradient,
	vec3* cam_rot_gradient,
	const uint32_t n_training_images,
	const TrainingImageMetadata* __restrict__ metadata,
	const uint32_t* __restrict__ ray_indices_in,
	const Ray* __restrict__ rays_in_unnormalized,
	uint32_t* __restrict__ numsteps_in,
	PitchedPtr<NerfCoordinate> coords,
	PitchedPtr<NerfCoordinate> coords_gradient,
	float* __restrict__ distortion_gradient,
	float* __restrict__ distortion_gradient_weight,
	const ivec2 distortion_resolution,
	vec2* cam_focal_length_gradient,
	const float* __restrict__ cdf_x_cond_y,
	const float* __restrict__ cdf_y,
	const float* __restrict__ cdf_img,
	const ivec2 error_map_res
) {
	const uint32_t i = threadIdx.x + blockIdx.x * blockDim.x;
	if (i >= *rays_counter) {
		return;
	}

	// grab the number of samples for this ray, and the first sample
	uint32_t numsteps = numsteps_in[i * 2 + 0];
	if (numsteps == 0) {
		// The ray doesn't matter. So no gradient onto the camera
		return;
	}

	uint32_t base = numsteps_in[i * 2 + 1];
	coords += base;
	coords_gradient += base;

	// Must be same seed as above to obtain the same
	// background color.
	uint32_t ray_idx = ray_indices_in[i];
	uint32_t img = image_idx(ray_idx, n_rays, n_rays_total, n_training_images, cdf_img);
	ivec2 resolution = metadata[img].resolution;

	const mat4x3& xform = training_xforms[img].start;

	Ray ray = rays_in_unnormalized[i];
	ray.d = normalize(ray.d);
	Ray ray_gradient = {vec3(0.0f), vec3(0.0f)};

	// Compute ray gradient
	for (uint32_t j = 0; j < numsteps; ++j) {
		const vec3 warped_pos = coords(j)->pos.p;
		const vec3 pos_gradient = coords_gradient(j)->pos.p * warp_position_derivative(warped_pos, aabb);
		ray_gradient.o += pos_gradient;
		const vec3 pos = unwarp_position(warped_pos, aabb);

		// Scaled by t to account for the fact that further-away objects' position
		// changes more rapidly as the direction changes.
		float t = distance(pos, ray.o);
		const vec3 dir_gradient = coords_gradient(j)->dir.d * warp_direction_derivative(coords(j)->dir.d);
		ray_gradient.d += pos_gradient * t + dir_gradient;
	}

	rng.advance(ray_idx * N_MAX_RANDOM_SAMPLES_PER_RAY());
	float uv_pdf = 1.0f;

	vec2 uv = nerf_random_image_pos_training(rng, resolution, snap_to_pixel_centers, cdf_x_cond_y, cdf_y, error_map_res, img, &uv_pdf);

	if (distortion_gradient) {
		// Projection of the raydir gradient onto the plane normal to raydir,
		// because that's the only degree of motion that the raydir has.
		vec3 orthogonal_ray_gradient = ray_gradient.d - ray.d * dot(ray_gradient.d, ray.d);

		// Rotate ray gradient to obtain image plane gradient.
		// This has the effect of projecting the (already projected) ray gradient from the
		// tangent plane of the sphere onto the image plane (which is correct!).
		vec3 image_plane_gradient = inverse(mat3(xform)) * orthogonal_ray_gradient;

		// Splat the resulting 2D image plane gradient into the distortion params
		deposit_image_gradient(image_plane_gradient.xy() / uv_pdf, distortion_gradient, distortion_gradient_weight, distortion_resolution, uv);
	}

	if (cam_pos_gradient) {
		// Atomically reduce the ray gradient into the xform gradient
		NGP_PRAGMA_UNROLL
		for (uint32_t j = 0; j < 3; ++j) {
			atomicAdd(&cam_pos_gradient[img][j], ray_gradient.o[j] / uv_pdf);
		}
	}

	if (cam_rot_gradient) {
		// Rotation is averaged in log-space (i.e. by averaging angle-axes).
		// Due to our construction of ray_gradient.d, ray_gradient.d and ray.d are
		// orthogonal, leading to the angle_axis magnitude to equal the magnitude
		// of ray_gradient.d.
		vec3 angle_axis = cross(ray.d, ray_gradient.d);

		// Atomically reduce the ray gradient into the xform gradient
		NGP_PRAGMA_UNROLL
		for (uint32_t j = 0; j < 3; ++j) {
			atomicAdd(&cam_rot_gradient[img][j], angle_axis[j] / uv_pdf);
		}
	}
}

__global__ void shade_kernel_nerf(
	const uint32_t n_elements,
	bool gbuffer_hard_edges,
	mat4x3 camera_matrix,
	bool is_360,
	float depth_scale,
	const vec4* __restrict__ rgba,
	const float* __restrict__ depth,
	const NerfPayload* __restrict__ payloads,
	ERenderMode render_mode,
	bool train_in_linear_colors,
	vec4* __restrict__ frame_buffer,
	float* __restrict__ depth_buffer
) {
	const uint32_t i = threadIdx.x + blockIdx.x * blockDim.x;
	if (i >= n_elements || render_mode == ERenderMode::Distortion) {
		return;
	}

	const NerfPayload& payload = payloads[i];

	vec4 tmp = rgba[i];
	if (render_mode == ERenderMode::Normals) {
		vec3 n = normalize(tmp.xyz());
		tmp.rgb() = (0.5f * n + 0.5f) * tmp.a;
	} else if (render_mode == ERenderMode::Cost) {
		float col = (float)payload.n_steps / 128;
		tmp = {col, col, col, 1.0f};
	} else if (gbuffer_hard_edges && render_mode == ERenderMode::Depth) {
		tmp.rgb() = vec3(depth[i] * depth_scale);
	} else if (gbuffer_hard_edges && render_mode == ERenderMode::Positions) {
		vec3 d = is_360 ? payload.dir : (payload.dir / dot(payload.dir, camera_matrix[2]));
		vec3 pos = camera_matrix[3] + d * depth[i];
		tmp.rgb() = (pos - 0.5f) / 2.0f + 0.5f;
	}

	if (!train_in_linear_colors && (render_mode == ERenderMode::Shade || render_mode == ERenderMode::Slice)) {
		// Accumulate in linear colors
		tmp.rgb() = srgb_to_linear(tmp.rgb());
	}

	frame_buffer[payload.idx] = tmp + frame_buffer[payload.idx] * (1.0f - tmp.a);
	if (render_mode != ERenderMode::Slice && tmp.a > 0.2f) {
		depth_buffer[payload.idx] = depth[i];
	}
}

__global__ void init_rays_with_payload_kernel_nerf(
	uint32_t sample_index,
	NerfPayload* __restrict__ payloads,
	ivec2 resolution,
	vec2 focal_length,
	mat4x3 camera_matrix0,
	mat4x3 camera_matrix1,
	vec4 rolling_shutter,
	vec2 screen_center,
	vec3 parallax_shift,
	bool snap_to_pixel_centers,
	BoundingBox render_aabb,
	mat3 render_aabb_to_local,
	float near_distance,
	float plane_z,
	float aperture_size,
	Foveation foveation,
	Lens lens,
	Buffer2DView<const vec4> envmap,
	Ray* __restrict__ background_rays,
	vec4* __restrict__ frame_buffer,
	float* __restrict__ depth_buffer,
	Buffer2DView<const uint8_t> hidden_area_mask,
	Buffer2DView<const vec2> distortion,
	ERenderMode render_mode
) {
	uint32_t x = threadIdx.x + blockDim.x * blockIdx.x;
	uint32_t y = threadIdx.y + blockDim.y * blockIdx.y;

	if (x >= resolution.x || y >= resolution.y) {
		return;
	}

	uint32_t idx = x + resolution.x * y;

	if (plane_z < 0) {
		aperture_size = 0.0;
	}

	vec2 pixel_offset = ld_random_pixel_offset(snap_to_pixel_centers ? 0 : sample_index);
	vec2 uv = vec2{(float)x + pixel_offset.x, (float)y + pixel_offset.y} / vec2(resolution);
	mat4x3 camera =
		get_xform_given_rolling_shutter({camera_matrix0, camera_matrix1}, rolling_shutter, uv, ld_random_val(sample_index, idx * 72239731));

	Ray ray = uv_to_ray(
		sample_index,
		uv,
		resolution,
		focal_length,
		camera,
		screen_center,
		parallax_shift,
		near_distance,
		plane_z,
		aperture_size,
		foveation,
		hidden_area_mask,
		lens,
		distortion
	);
	if (background_rays) background_rays[idx] = ray;

	NerfPayload& payload = payloads[idx];
	payload.max_weight = 0.0f;

	depth_buffer[idx] = MAX_DEPTH();

	if (!ray.is_valid()) {
		payload.origin = ray.o;
		payload.alive = false;
		return;
	}

	if (plane_z < 0) {
		float n = length(ray.d);
		payload.origin = ray.o;
		payload.dir = (1.0f / n) * ray.d;
		payload.t = -plane_z * n;
		payload.idx = idx;
		payload.n_steps = 0;
		payload.alive = false;
		depth_buffer[idx] = -plane_z;
		return;
	}

	if (render_mode == ERenderMode::Distortion) {
		vec2 uv_after_distortion = pos_to_uv(ray(1.0f), resolution, focal_length, camera, screen_center, parallax_shift, foveation);

		frame_buffer[idx].rgb() = to_rgb((uv_after_distortion - uv) * 64.0f);
		frame_buffer[idx].a = 1.0f;
		depth_buffer[idx] = 1.0f;
		payload.origin = ray(MAX_DEPTH());
		payload.alive = false;
		return;
	}

	ray.d = normalize(ray.d);

	if (envmap) {
		frame_buffer[idx] = read_envmap(envmap, ray.d);
	}

	float t = fmaxf(render_aabb.ray_intersect(render_aabb_to_local * ray.o, render_aabb_to_local * ray.d).x, 0.0f) + 1e-6f;

	if (!render_aabb.contains(render_aabb_to_local * ray(t))) {
		payload.origin = ray.o;
		payload.alive = false;
		return;
	}

	payload.origin = ray.o;
	payload.dir = ray.d;
	payload.t = t;
	payload.idx = idx;
	payload.n_steps = 0;
	payload.alive = true;
}

static constexpr float MIN_PDF = 0.01f;

__global__ void construct_cdf_2d(
	uint32_t n_images, uint32_t height, uint32_t width, const float* __restrict__ data, float* __restrict__ cdf_x_cond_y, float* __restrict__ cdf_y
) {
	const uint32_t y = threadIdx.x + blockIdx.x * blockDim.x;
	const uint32_t img = threadIdx.y + blockIdx.y * blockDim.y;
	if (y >= height || img >= n_images) {
		return;
	}

	const uint32_t offset_xy = img * height * width + y * width;
	data += offset_xy;
	cdf_x_cond_y += offset_xy;

	float cum = 0;
	for (uint32_t x = 0; x < width; ++x) {
		cum += data[x] + 1e-10f;
		cdf_x_cond_y[x] = cum;
	}

	cdf_y[img * height + y] = cum;
	float norm = __frcp_rn(cum);

	for (uint32_t x = 0; x < width; ++x) {
		cdf_x_cond_y[x] = (1.0f - MIN_PDF) * cdf_x_cond_y[x] * norm + MIN_PDF * (float)(x + 1) / (float)width;
	}
}

__global__ void construct_cdf_1d(uint32_t n_images, uint32_t height, float* __restrict__ cdf_y, float* __restrict__ cdf_img) {
	const uint32_t img = threadIdx.x + blockIdx.x * blockDim.x;
	if (img >= n_images) {
		return;
	}

	cdf_y += img * height;

	float cum = 0;
	for (uint32_t y = 0; y < height; ++y) {
		cum += cdf_y[y];
		cdf_y[y] = cum;
	}

	cdf_img[img] = cum;

	float norm = __frcp_rn(cum);
	for (uint32_t y = 0; y < height; ++y) {
		cdf_y[y] = (1.0f - MIN_PDF) * cdf_y[y] * norm + MIN_PDF * (float)(y + 1) / (float)height;
	}
}

__global__ void safe_divide(const uint32_t num_elements, float* __restrict__ inout, const float* __restrict__ divisor) {
	const uint32_t i = threadIdx.x + blockIdx.x * blockDim.x;
	if (i >= num_elements) {
		return;
	}

	float local_divisor = divisor[i];
	inout[i] = local_divisor > 0.0f ? (inout[i] / local_divisor) : 0.0f;
}

void Testbed::NerfTracer::init_rays_from_camera(
	uint32_t sample_index,
	const ivec2& resolution,
	const vec2& focal_length,
	const mat4x3& camera_matrix0,
	const mat4x3& camera_matrix1,
	const vec4& rolling_shutter,
	const vec2& screen_center,
	const vec3& parallax_shift,
	bool snap_to_pixel_centers,
	const BoundingBox& render_aabb,
	const mat3& render_aabb_to_local,
	float near_distance,
	float plane_z,
	float aperture_size,
	const Foveation& foveation,
	const Lens& lens,
	const Buffer2DView<const vec4>& envmap,
	Ray* background_rays,
	const Buffer2DView<const vec2>& distortion,
	vec4* frame_buffer,
	float* depth_buffer,
	const Buffer2DView<const uint8_t>& hidden_area_mask,
	const uint8_t* grid,
	int show_accel,
	uint32_t max_mip,
	float cone_angle_constant,
	ERenderMode render_mode,
	cudaStream_t stream
) {
	// Make sure we have enough memory reserved to render at the requested resolution
	size_t n_pixels = (size_t)resolution.x * resolution.y;
	enlarge(n_pixels, stream);

	const dim3 threads = {16, 8, 1};
	const dim3 blocks = {div_round_up((uint32_t)resolution.x, threads.x), div_round_up((uint32_t)resolution.y, threads.y), 1};
	init_rays_with_payload_kernel_nerf<<<blocks, threads, 0, stream>>>(
		sample_index,
		m_rays_init.payload,
		resolution,
		focal_length,
		camera_matrix0,
		camera_matrix1,
		rolling_shutter,
		screen_center,
		parallax_shift,
		snap_to_pixel_centers,
		render_aabb,
		render_aabb_to_local,
		near_distance,
		plane_z,
		aperture_size,
		foveation,
		lens,
		envmap,
		background_rays,
		frame_buffer,
		depth_buffer,
		hidden_area_mask,
		distortion,
		render_mode
	);

	m_n_rays_initialized = resolution.x * resolution.y;

	CUDA_CHECK_THROW(cudaMemsetAsync(m_rays_init.rgba, 0, m_n_rays_initialized * sizeof(vec4), stream));
	CUDA_CHECK_THROW(cudaMemsetAsync(m_rays_init.depth, 0, m_n_rays_initialized * sizeof(float), stream));

	linear_kernel(
		advance_pos_nerf_kernel,
		0,
		stream,
		m_n_rays_initialized,
		render_aabb,
		render_aabb_to_local,
		camera_matrix1[2],
		focal_length,
		sample_index,
		m_rays_init.payload,
		grid,
		(show_accel >= 0) ? show_accel : 0,
		max_mip,
		cone_angle_constant
	);
}

uint32_t Testbed::NerfTracer::trace(
	const std::shared_ptr<NerfNetwork<network_precision_t>>& network,
	const BoundingBox& aabb,
	const BoundingBox& render_aabb,
	const mat3& render_aabb_to_local,
	const uint8_t* grid,
	uint32_t max_mip,
	uint32_t sample_index,
	uint32_t n_samples_per_ray,
	uint32_t n_importance,
	bool keep_short_rays,
	ERenderMode render_mode,
	const mat4x3& camera_matrix,
	float depth_scale,
	bool is_360,
	int visualized_layer,
	int visualized_dim,
	ENerfActivation rgb_activation,
	int show_accel,
	float inv_s,
	float cos_anneal_ratio,
	EProjectedArea projected_area,
	ENoise noise,
	const float* extra_dims_gpu,
	cudaStream_t stream
) {
	CUDA_CHECK_THROW(cudaMemsetAsync(m_hit_counter, 0, sizeof(uint32_t), stream));

	const uint32_t max_steps = n_samples_per_ray + 2 * n_importance;
	const uint32_t n_rays = std::max(std::min(m_n_rays_initialized, (1u << 21) / std::max(max_steps, 1u)), 1u);
	const uint32_t max_samples = next_multiple(n_rays * max_steps, BATCH_SIZE_GRANULARITY);
	const uint32_t floats_per_coord = sizeof(NerfCoordinate) / sizeof(float) + network->n_extra_dims();
	const uint32_t extra_stride = network->n_extra_dims() * sizeof(float);

	GPUMemoryArena::Allocation alloc;
	auto scratch = allocate_workspace_and_distribute<uint32_t, uint32_t, Ray, uint32_t, float, network_precision_t, uint32_t>(
		stream, &alloc, std::max(m_n_rays_initialized, 1u), n_rays, n_rays, n_rays * 2, max_samples * floats_per_coord,
		max_samples * network->padded_output_width(), 3
	);
	uint32_t* alive_indices = std::get<0>(scratch);
	uint32_t* ray_indices = std::get<1>(scratch);
	Ray* rays = std::get<2>(scratch);
	uint32_t* numsteps = std::get<3>(scratch);
	float* coords = std::get<4>(scratch);
	network_precision_t* mlp_out = std::get<5>(scratch);
	uint32_t* counters = std::get<6>(scratch);
	const NerfRayBatch batch{counters, counters + 1, ray_indices, rays, numsteps, {(NerfCoordinate*)coords, 1, 0, extra_stride}};

	CUDA_CHECK_THROW(cudaMemsetAsync(counters + 2, 0, sizeof(uint32_t), stream));
	linear_kernel(compact_alive_rays_nerf, 0, stream, m_n_rays_initialized, m_rays_init.payload, counters + 2, alive_indices);
	uint32_t n_alive;
	CUDA_CHECK_THROW(cudaMemcpyAsync(&n_alive, counters + 2, sizeof(uint32_t), cudaMemcpyDeviceToHost, stream));
	CUDA_CHECK_THROW(cudaStreamSynchronize(stream));

	for (uint32_t offset = 0; offset < n_alive; offset += n_rays) {
		CUDA_CHECK_THROW(cudaMemsetAsync(counters, 0, 2 * sizeof(uint32_t), stream));
		linear_kernel(
			generate_render_samples_nerf, 0, stream, std::min(n_rays, n_alive - offset), aabb, render_aabb, render_aabb_to_local, sample_index,
			m_rays_init.payload, alive_indices + offset, batch, grid, max_mip,
			n_samples_per_ray, extra_dims_gpu, n_importance, keep_short_rays
		);

		uint32_t n_samples;
		CUDA_CHECK_THROW(cudaMemcpyAsync(&n_samples, counters + 1, sizeof(uint32_t), cudaMemcpyDeviceToHost, stream));
		CUDA_CHECK_THROW(cudaStreamSynchronize(stream));
		if (n_samples == 0) {
			continue;
		}
		n_samples = next_multiple(n_samples, BATCH_SIZE_GRANULARITY);
		GPUMatrix<float> coords_matrix(coords, floats_per_coord, n_samples);

		GPUMatrix<network_precision_t> rgbsigma_matrix(mlp_out, network->padded_output_width(), n_samples);
		infer_nerf_samples(stream, *network, aabb, batch, n_rays, n_importance, projected_area, noise, coords_matrix, rgbsigma_matrix, true);
		if (render_mode == ERenderMode::EncodingVis) {
			network->visualize_activation(stream, visualized_layer, visualized_dim, coords_matrix, coords_matrix);
		}

		linear_kernel(
			composite_render_samples_nerf, 0, stream, n_rays, counters, aabb, camera_matrix, depth_scale, is_360, m_rays_init.payload, ray_indices,
			numsteps, PitchedPtr<const NerfCoordinate>((const NerfCoordinate*)coords, 1, 0, extra_stride), mlp_out, network->padded_output_width(),
			render_mode, rgb_activation, show_accel, inv_s, cos_anneal_ratio, projected_area, noise, m_hit_counter, m_rays_hit.rgba, m_rays_hit.depth, m_rays_hit.payload
		);
	}

	uint32_t n_hit;
	CUDA_CHECK_THROW(cudaMemcpyAsync(&n_hit, m_hit_counter, sizeof(uint32_t), cudaMemcpyDeviceToHost, stream));
	CUDA_CHECK_THROW(cudaStreamSynchronize(stream));
	return n_hit;
}

void Testbed::NerfTracer::enlarge(size_t n_elements, cudaStream_t stream) {
	n_elements = next_multiple(n_elements, size_t(BATCH_SIZE_GRANULARITY));
	auto scratch = allocate_workspace_and_distribute<
		vec4,
		float,
		NerfPayload, // m_rays_init
		vec4,
		float,
		NerfPayload, // m_rays_hit
		uint32_t>(
		stream,
		&m_scratch_alloc,
		n_elements,
		n_elements,
		n_elements,
		n_elements,
		n_elements,
		n_elements,
		32 // 2 full cache lines to ensure no overlap
	);

	m_rays_init.set(std::get<0>(scratch), std::get<1>(scratch), std::get<2>(scratch), n_elements);
	m_rays_hit.set(std::get<3>(scratch), std::get<4>(scratch), std::get<5>(scratch), n_elements);

	m_hit_counter = std::get<6>(scratch);
}

void Testbed::render_nerf(
	cudaStream_t stream,
	CudaDevice& device,
	const CudaRenderBufferView& render_buffer,
	const std::shared_ptr<NerfNetwork<network_precision_t>>& nerf_network,
	const uint8_t* density_grid_bitfield,
	const vec2& focal_length,
	const mat4x3& camera_matrix0,
	const mat4x3& camera_matrix1,
	const vec4& rolling_shutter,
	const vec2& screen_center,
	const Foveation& foveation,
	const Lens& lens,
	int visualized_dimension
) {
	auto jit_guard = nerf_network->jit_guard(stream, true);

	float plane_z = m_slice_plane_z + m_scale;
	if (m_render_mode == ERenderMode::Slice) {
		plane_z = -plane_z;
	}

	ERenderMode render_mode = visualized_dimension > -1 ? ERenderMode::EncodingVis : m_render_mode;
	const bool render_background = m_background_network && render_mode == ERenderMode::Shade;
	if (render_background && m_nerf.training.n_samples_bg == 0) {
		throw std::runtime_error{"Background n_samples must be positive."};
	}
	GPUMemory<Ray> background_rays;
	const uint32_t n_render_rays = product(render_buffer.resolution);
	if (render_background) background_rays.resize(n_render_rays);

	const float* extra_dims_gpu = m_nerf.get_rendering_extra_dims(stream);

	NerfTracer tracer;

	// Our motion vector code can't undo grid distortions -- so don't render grid distortion if DLSS is enabled.
	// (Unless we're in distortion visualization mode, in which case the distortion grid is fine to visualize.)
	auto grid_distortion = m_render_with_lens_distortion && (!m_dlss || m_render_mode == ERenderMode::Distortion) ?
		m_distortion.inference_view() :
		Buffer2DView<const vec2>{};

	tracer.init_rays_from_camera(
		render_buffer.spp,
		render_buffer.resolution,
		focal_length,
		camera_matrix0,
		camera_matrix1,
		rolling_shutter,
		screen_center,
		m_parallax_shift,
		m_snap_to_pixel_centers,
		m_render_aabb,
		m_render_aabb_to_local,
		m_render_near_distance,
		plane_z,
		m_aperture_size,
		foveation,
		lens,
		render_background ? Buffer2DView<const vec4>{} : m_envmap.inference_view(),
		render_background ? background_rays.data() : nullptr,
		grid_distortion,
		render_buffer.frame_buffer,
		render_buffer.depth_buffer,
		render_buffer.hidden_area_mask ? render_buffer.hidden_area_mask->const_view() : Buffer2DView<const uint8_t>{},
		density_grid_bitfield,
		m_nerf.show_accel,
		m_nerf.max_cascade,
		m_nerf.cone_angle_constant,
		render_mode,
		stream
	);

	float depth_scale = 1.0f / m_nerf.training.dataset.scale;
	bool render_2d = m_render_mode == ERenderMode::Slice || m_render_mode == ERenderMode::Distortion;

	uint32_t n_hit;
	if (render_2d) {
		n_hit = tracer.n_rays_initialized();
	} else {
		n_hit = tracer.trace(
			nerf_network,
			m_aabb,
			m_render_aabb,
			m_render_aabb_to_local,
			density_grid_bitfield,
			m_nerf.max_cascade,
			render_buffer.spp,
			m_nerf.training.render_n_samples_per_ray,
			m_nerf.training.render_n_importance,
			m_background_network != nullptr,
			render_mode,
			camera_matrix1,
			depth_scale,
			lens.is_360(),
			m_visualized_layer,
			visualized_dimension,
			m_nerf.rgb_activation,
			m_nerf.show_accel,
			neus_inv_s(),
			neus_cos_anneal_ratio(),
			m_nerf.training.projected_area,
			m_nerf.training.noise,
			extra_dims_gpu,
			stream
		);
	}
	RaysNerfSoa& rays_hit = render_2d ? tracer.rays_init() : tracer.rays_hit();

	if (render_2d) {
		// Store colors in the normal buffer
		uint32_t n_elements = next_multiple(n_hit, BATCH_SIZE_GRANULARITY);
		const uint32_t floats_per_coord = sizeof(NerfCoordinate) / sizeof(float) + nerf_network->n_extra_dims();
		const uint32_t extra_stride = nerf_network->n_extra_dims() * sizeof(float); // extra stride on top of base NerfCoordinate struct

		GPUMatrix<float> positions_matrix{floats_per_coord, n_elements, stream};
		GPUMatrix<float> network_output{nerf_network->output_width(), n_elements, stream};
		GPUMatrix<float> rgba{4, n_elements, stream};

		linear_kernel(
			generate_nerf_network_inputs_at_current_position,
			0,
			stream,
			n_hit,
			m_aabb,
			rays_hit.payload,
			PitchedPtr<NerfCoordinate>((NerfCoordinate*)positions_matrix.data(), 1, 0, extra_stride),
			extra_dims_gpu
		);

		if (visualized_dimension == -1) {
			nerf_network->inference(stream, positions_matrix, network_output);
			linear_kernel(
				compute_nerf_rgba_kernel,
				0,
				stream,
				n_hit,
				network_output.data(),
				nerf_network->output_width(),
				(vec4*)rgba.data(),
				m_nerf.rgb_activation,
				0.01f,
				neus_inv_s(),
				m_nerf.training.projected_area,
				m_nerf.training.noise,
				false
			);
		} else {
			nerf_network->visualize_activation(stream, m_visualized_layer, visualized_dimension, positions_matrix, rgba);
		}

		linear_kernel(
			shade_kernel_nerf,
			0,
			stream,
			n_hit,
			m_nerf.render_gbuffer_hard_edges,
			camera_matrix1,
			lens.is_360(),
			depth_scale,
			(vec4*)rgba.data(),
			nullptr,
			rays_hit.payload,
			m_render_mode,
			m_nerf.training.linear_colors,
			render_buffer.frame_buffer,
			render_buffer.depth_buffer
		);
		return;
	}

	linear_kernel(
		shade_kernel_nerf,
		0,
		stream,
		n_hit,
		m_nerf.render_gbuffer_hard_edges,
		camera_matrix1,
		lens.is_360(),
		depth_scale,
		rays_hit.rgba,
		rays_hit.depth,
		rays_hit.payload,
		m_render_mode,
		m_nerf.training.linear_colors,
		render_buffer.frame_buffer,
		render_buffer.depth_buffer
	);
	if (render_background) {
		const uint32_t n_samples = m_nerf.training.n_samples_bg;
		const uint32_t width = device.background_network()->padded_output_width();
		const uint32_t n_input_dims = device.background_network()->input_width();
		const uint32_t max_batch_rays = 4096;
		GPUMemory<float> coords{(size_t)max_batch_rays * n_samples * n_input_dims};
		GPUMemory<float> intervals{(size_t)max_batch_rays * n_samples};
		GPUMemory<network_precision_t> output{(size_t)max_batch_rays * n_samples * width};
		for (uint32_t offset = 0; offset < n_render_rays; offset += max_batch_rays) {
			const uint32_t rays = std::min(max_batch_rays, n_render_rays - offset);
			const uint32_t batch_samples = next_multiple(rays, BATCH_SIZE_GRANULARITY) * n_samples;
			CUDA_CHECK_THROW(cudaMemsetAsync(coords.data(), 0, (size_t)batch_samples * n_input_dims * sizeof(float), stream));
			linear_kernel(generate_render_background_samples_nerf, 0, stream,
				rays, background_rays.data() + offset, n_samples,
				m_aabb, extra_dims_gpu, n_input_dims - BACKGROUND_INPUT_DIMS, coords.data(), intervals.data());
			GPUMatrix<float> coords_matrix{coords.data(), n_input_dims, batch_samples};
			GPUMatrix<network_precision_t> output_matrix{output.data(), width, batch_samples};
			device.background_network()->inference_mixed_precision(stream, coords_matrix, output_matrix);
			linear_kernel(composite_render_background_nerf, 0, stream,
				rays, n_samples, background_rays.data() + offset, intervals.data(), output.data(), width,
				m_nerf.background_rgb_activation, m_nerf.background_density_activation,
				m_nerf.training.linear_colors, render_buffer.frame_buffer + offset);
		}
	}

	if (render_mode == ERenderMode::Cost) {
		std::vector<NerfPayload> payloads_final_cpu(n_hit);
		CUDA_CHECK_THROW(
			cudaMemcpyAsync(payloads_final_cpu.data(), rays_hit.payload, n_hit * sizeof(NerfPayload), cudaMemcpyDeviceToHost, stream)
		);
		CUDA_CHECK_THROW(cudaStreamSynchronize(stream));

		size_t total_n_steps = 0;
		for (uint32_t i = 0; i < n_hit; ++i) {
			total_n_steps += payloads_final_cpu[i].n_steps;
		}
		tlog::info() << "Total steps per hit= " << total_n_steps << "/" << n_hit << " = " << ((float)total_n_steps / (float)n_hit);
	}
}

void Testbed::Nerf::Training::set_camera_intrinsics(
	int frame_idx, float fx, float fy, float cx, float cy, float k1, float k2, float p1, float p2, float k3, float k4, bool is_fisheye
) {
	if (frame_idx < 0 || frame_idx >= dataset.n_images) {
		return;
	}
	if (fx <= 0.f) {
		fx = fy;
	}
	if (fy <= 0.f) {
		fy = fx;
	}
	auto& m = dataset.metadata[frame_idx];
	if (cx < 0.f) {
		cx = -cx;
	} else {
		cx = cx / m.resolution.x;
	}
	if (cy < 0.f) {
		cy = -cy;
	} else {
		cy = cy / m.resolution.y;
	}
	m.lens = {ELensMode::Perspective};
	if (k1 || k2 || k3 || k4 || p1 || p2) {
		if (is_fisheye) {
			m.lens = {ELensMode::OpenCVFisheye, k1, k2, k3, k4};
		} else {
			m.lens = {ELensMode::OpenCV, k1, k2, p1, p2};
		}
	}

	m.principal_point = {cx, cy};
	m.focal_length = {fx, fy};
	dataset.update_metadata(frame_idx, frame_idx + 1);
}

void Testbed::Nerf::Training::set_camera_extrinsics_rolling_shutter(
	int frame_idx, mat4x3 camera_to_world_start, mat4x3 camera_to_world_end, const vec4& rolling_shutter, bool convert_to_ngp
) {
	if (frame_idx < 0 || frame_idx >= dataset.n_images) {
		return;
	}

	if (convert_to_ngp) {
		camera_to_world_start = dataset.nerf_matrix_to_ngp(camera_to_world_start);
		camera_to_world_end = dataset.nerf_matrix_to_ngp(camera_to_world_end);
	}

	dataset.xforms[frame_idx].start = camera_to_world_start;
	dataset.xforms[frame_idx].end = camera_to_world_end;
	dataset.metadata[frame_idx].rolling_shutter = rolling_shutter;
	dataset.update_metadata(frame_idx, frame_idx + 1);

	cam_rot_offset[frame_idx].reset_state();
	cam_pos_offset[frame_idx].reset_state();
	cam_exposure[frame_idx].reset_state();
	update_transforms(frame_idx, frame_idx + 1);
}

void Testbed::Nerf::Training::set_camera_extrinsics(int frame_idx, mat4x3 camera_to_world, bool convert_to_ngp) {
	set_camera_extrinsics_rolling_shutter(frame_idx, camera_to_world, camera_to_world, vec4(0.0f), convert_to_ngp);
}

void Testbed::Nerf::Training::reset_camera_extrinsics() {
	for (auto&& opt : cam_rot_offset) {
		opt.reset_state();
	}

	for (auto&& opt : cam_pos_offset) {
		opt.reset_state();
	}

	for (auto&& opt : cam_exposure) {
		opt.reset_state();
	}
}

void Testbed::Nerf::Training::export_camera_extrinsics(const fs::path& path, bool export_extrinsics_in_quat_format) {
	tlog::info() << "Saving a total of " << n_images_for_training << " poses to " << path.str();
	nlohmann::json trajectory;
	for (int i = 0; i < n_images_for_training; ++i) {
		nlohmann::json frame{
			{"id", i}
		};

		const mat4x3 p_nerf = get_camera_extrinsics(i);
		if (export_extrinsics_in_quat_format) {
			// Assume 30 fps
			frame["time"] = i * 0.033f;
			// Convert the pose from NeRF to Quaternion format.
			const mat3 conv_coords_l{
				0.f,
				0.f,
				-1.f,
				1.f,
				0.f,
				0.f,
				0.f,
				-1.f,
				0.f,
			};
			const mat4 conv_coords_r{
				1.f,
				0.f,
				0.f,
				0.f,
				0.f,
				-1.f,
				0.f,
				0.f,
				0.f,
				0.f,
				-1.f,
				0.f,
				0.f,
				0.f,
				0.f,
				1.f,
			};
			const mat4x3 p_quat = conv_coords_l * p_nerf * conv_coords_r;

			const quat rot_q = mat3(p_quat);
			frame["q"] = rot_q;
			frame["t"] = p_quat[3];
		} else {
			frame["transform_matrix"] = p_nerf;
		}

		trajectory.emplace_back(frame);
	}

	std::ofstream file{native_string(path)};
	file << std::setw(2) << trajectory << std::endl;
}

mat4x3 Testbed::Nerf::Training::get_camera_extrinsics(int frame_idx) {
	if (frame_idx < 0 || frame_idx >= dataset.n_images) {
		return mat4x3::identity();
	}
	return dataset.ngp_matrix_to_nerf(transforms[frame_idx].start);
}

void Testbed::Nerf::Training::update_transforms(int first, int last) {
	if (last < 0) {
		last = dataset.n_images;
	}

	if (last > dataset.n_images) {
		last = dataset.n_images;
	}

	int n = last - first;
	if (n <= 0) {
		return;
	}

	if (transforms.size() < last) {
		transforms.resize(last);
	}

	for (uint32_t i = 0; i < n; ++i) {
		auto xform = dataset.xforms[i + first];
		float det_start = determinant(mat3(xform.start));
		float det_end = determinant(mat3(xform.end));
		if (distance(det_start, 1.0f) > 0.01f || distance(det_end, 1.0f) > 0.01f) {
			tlog::warning() << "Rotation of camera matrix in frame " << i + first << " has a scaling component (determinant!=1).";
			tlog::warning() << "Normalizing the matrix. This hints at an issue in your data generation pipeline and should be fixed.";

			xform.start[0] /= std::cbrt(det_start);
			xform.start[1] /= std::cbrt(det_start);
			xform.start[2] /= std::cbrt(det_start);
			xform.end[0] /= std::cbrt(det_end);
			xform.end[1] /= std::cbrt(det_end);
			xform.end[2] /= std::cbrt(det_end);
			dataset.xforms[i + first] = xform;
		}

		mat3 rot = rotmat(cam_rot_offset[i + first].variable());
		auto rot_start = rot * mat3(xform.start);
		auto rot_end = rot * mat3(xform.end);
		xform.start = mat4x3(rot_start[0], rot_start[1], rot_start[2], xform.start[3]);
		xform.end = mat4x3(rot_end[0], rot_end[1], rot_end[2], xform.end[3]);

		xform.start[3] += cam_pos_offset[i + first].variable();
		xform.end[3] += cam_pos_offset[i + first].variable();
		transforms[i + first] = xform;
	}

	transforms_gpu.enlarge(last);
	CUDA_CHECK_THROW(cudaMemcpy(transforms_gpu.data() + first, transforms.data() + first, n * sizeof(TrainingXForm), cudaMemcpyHostToDevice));
}

void Testbed::create_empty_nerf_dataset(size_t n_images, int aabb_scale, bool is_hdr) {
	m_data_path = {};
	set_mode(ETestbedMode::Nerf);
	m_nerf.training.dataset = ngp::create_empty_nerf_dataset(n_images, aabb_scale, is_hdr);
	load_nerf(m_data_path);
	m_nerf.training.n_images_for_training = 0;
	m_training_data_available = true;
}

void Testbed::load_nerf_post() { // moved the second half of load_nerf here
	m_nerf.rgb_activation = m_nerf.training.dataset.is_hdr ? ENerfActivation::Exponential : ENerfActivation::Logistic;

	m_nerf.training.n_images_for_training = (int)m_nerf.training.dataset.n_images;

	m_nerf.training.dataset.update_metadata();

	m_nerf.training.cam_pos_gradient.resize(m_nerf.training.dataset.n_images, vec3(0.0f));
	m_nerf.training.cam_pos_gradient_gpu.resize_and_copy_from_host(m_nerf.training.cam_pos_gradient);

	m_nerf.training.cam_exposure.resize(m_nerf.training.dataset.n_images, AdamOptimizer<vec3>(1e-3f));
	m_nerf.training.cam_pos_offset.resize(m_nerf.training.dataset.n_images, AdamOptimizer<vec3>(1e-4f));
	m_nerf.training.cam_rot_offset.resize(m_nerf.training.dataset.n_images, RotationAdamOptimizer(1e-4f));
	m_nerf.training.cam_focal_length_offset = AdamOptimizer<vec2>(1e-5f);

	m_nerf.training.cam_rot_gradient.resize(m_nerf.training.dataset.n_images, vec3(0.0f));
	m_nerf.training.cam_rot_gradient_gpu.resize_and_copy_from_host(m_nerf.training.cam_rot_gradient);

	m_nerf.training.cam_exposure_gradient.resize(m_nerf.training.dataset.n_images, vec3(0.0f));
	m_nerf.training.cam_exposure_gpu.resize_and_copy_from_host(m_nerf.training.cam_exposure_gradient);
	m_nerf.training.cam_exposure_gradient_gpu.resize_and_copy_from_host(m_nerf.training.cam_exposure_gradient);

	m_nerf.training.cam_focal_length_gradient = vec2(0.0f);
	m_nerf.training.cam_focal_length_gradient_gpu.resize_and_copy_from_host(&m_nerf.training.cam_focal_length_gradient, 1);

	m_nerf.reset_extra_dims();

	if (m_nerf.training.dataset.has_rays) {
		m_nerf.training.near_distance = 0.0f;
	}

	// Perturbation of the training cameras -- for debugging the online extrinsics learning code
	// float perturb_amount = 0.01f;
	// if (perturb_amount > 0.f) {
	//	for (uint32_t i = 0; i < m_nerf.training.dataset.n_images; ++i) {
	//		vec3 rot = (random_val_3d(m_rng) * 2.0f - 1.0f) * perturb_amount;
	//		vec3 trans = (random_val_3d(m_rng) * 2.0f - 1.0f) * perturb_amount;
	//		float angle = length(rot);
	//		rot /= angle;

	//		auto rot_start = rotmat(angle, rot) * mat3(m_nerf.training.dataset.xforms[i].start);
	//		auto rot_end = rotmat(angle, rot) * mat3(m_nerf.training.dataset.xforms[i].end);
	//		m_nerf.training.dataset.xforms[i].start = mat4x3(rot_start[0], rot_start[1], rot_start[2],
	// m_nerf.training.dataset.xforms[i].start[3] + trans);		m_nerf.training.dataset.xforms[i].end = mat4x3(rot_end[0], rot_end[1],
	// rot_end[2], m_nerf.training.dataset.xforms[i].end[3] + trans);
	//	}
	// }

	m_nerf.training.update_transforms();

	if (!m_nerf.training.dataset.metadata.empty()) {
		m_render_lens = m_nerf.training.dataset.metadata[0].lens;
	}

	if (!is_pot(m_nerf.training.dataset.aabb_scale)) {
		throw std::runtime_error{
			fmt::format("NeRF dataset's `aabb_scale` must be a power of two, but is {}.", m_nerf.training.dataset.aabb_scale)
		};
	}

	int max_aabb_scale = 1 << (NERF_CASCADES() - 1);
	if (m_nerf.training.dataset.aabb_scale > max_aabb_scale) {
		throw std::runtime_error{fmt::format(
			"NeRF dataset must have `aabb_scale <= {}`, but is {}. "
			"You can increase this limit by factors of 2 by incrementing `NERF_CASCADES()` and re-compiling.",
			max_aabb_scale,
			m_nerf.training.dataset.aabb_scale
		)};
	}

	m_aabb = BoundingBox{vec3(0.5f), vec3(0.5f)};
	m_aabb.inflate(0.5f * std::min(1 << (NERF_CASCADES() - 1), m_nerf.training.dataset.aabb_scale));
	m_raw_aabb = m_aabb;
	m_render_aabb = m_aabb;
	m_render_aabb_to_local = m_nerf.training.dataset.render_aabb_to_local;
	if (!m_nerf.training.dataset.render_aabb.is_empty()) {
		m_render_aabb = m_nerf.training.dataset.render_aabb.intersection(m_aabb);
	}

	m_nerf.max_cascade = 0;
	while ((1 << m_nerf.max_cascade) < m_nerf.training.dataset.aabb_scale) {
		++m_nerf.max_cascade;
	}

	// Perform fixed-size stepping in unit-cube scenes (like original NeRF) and exponential
	// stepping in larger scenes.
	m_nerf.cone_angle_constant = m_nerf.training.dataset.aabb_scale <= 1 ? 0.0f : (1.0f / 256.0f);

	m_up_dir = m_nerf.training.dataset.up;
}

void Testbed::load_nerf(const fs::path& data_path) {
	if (!data_path.empty()) {
		std::vector<fs::path> json_paths;
		if (data_path.is_directory()) {
			for (const auto& path : fs::directory{data_path}) {
				if (path.is_file() && equals_case_insensitive(path.extension(), "json")) {
					json_paths.emplace_back(path);
				}
			}
		} else if (equals_case_insensitive(data_path.extension(), "json")) {
			json_paths.emplace_back(data_path);
		} else {
			throw std::runtime_error{"NeRF data path must either be a json file or a directory containing json files."};
		}

		const auto prev_aabb_scale = m_nerf.training.dataset.aabb_scale;

		m_nerf.training.dataset = ngp::load_nerf(json_paths, m_nerf.sharpen, m_nerf.training.max_gpu_image_bytes);

		// Check if the NeRF network has been previously configured.
		// If it has not, don't reset it.
		if (m_nerf.training.dataset.aabb_scale != prev_aabb_scale && m_nerf_network) {
			// The AABB scale affects network size indirectly. If it changed after loading,
			// we need to reset the previously configured network to keep a consistent internal state.
			reset_network();
		}
	}

	load_nerf_post();
}

void Testbed::free_training_data() {
	CUDA_CHECK_THROW(cudaDeviceSynchronize());
	m_nerf.training.dataset.free_training_data();
	m_nerf.training.error_map.data.free_memory();
	m_nerf.training.error_map.cdf_x_cond_y.free_memory();
	m_nerf.training.error_map.cdf_y.free_memory();
	m_nerf.training.error_map.cdf_img.free_memory();
	m_nerf.training.error_map.pmf_img_cpu.clear();
	m_nerf.training.error_map.is_cdf_valid = false;
	m_nerf.training.sharpness_grid.free_memory();
	m_mesh.clear();
	free_all_gpu_memory_arenas();
}

void Testbed::update_density_grid_nerf(
	float decay, uint32_t n_uniform_density_grid_samples, uint32_t n_nonuniform_density_grid_samples, cudaStream_t stream
) {
	const uint32_t n_elements = NERF_GRID_N_CELLS() * (m_nerf.max_cascade + 1);

	m_nerf.density_grid.resize(n_elements);

	const uint32_t n_density_grid_samples = n_uniform_density_grid_samples + n_nonuniform_density_grid_samples;
	const uint32_t chunk_size = std::min(std::max(n_density_grid_samples, 1u), 1u << 20);

	const uint32_t padded_output_width = m_nerf_network->padded_density_output_width();

	GPUMemoryArena::Allocation alloc;
	auto scratch = allocate_workspace_and_distribute<
		NerfPosition,       // positions at which the NN will be queried for density evaluation (chunked)
		uint32_t,           // indices of corresponding density grid cells (chunked)
		float,              // the resulting densities `density_grid_tmp` to be merged with the running estimate of the grid
		network_precision_t // output of the MLP before being converted to densities (chunked)
		>(stream, &alloc, chunk_size, chunk_size, n_elements, chunk_size * padded_output_width);

	NerfPosition* density_grid_positions = std::get<0>(scratch);
	uint32_t* density_grid_indices = std::get<1>(scratch);
	float* density_grid_tmp = std::get<2>(scratch);
	network_precision_t* mlp_out = std::get<3>(scratch);

	if (m_training_step == 0 || m_nerf.training.n_images_for_training != m_nerf.training.n_images_for_training_prev) {
		m_nerf.training.n_images_for_training_prev = m_nerf.training.n_images_for_training;
		if (m_training_step == 0) {
			m_nerf.density_grid_ema_step = 0;
		}
		// Only cull away empty regions where no camera is looking when the cameras are actually meaningful.
		if (!m_nerf.training.dataset.has_rays) {
			linear_kernel(
				mark_untrained_density_grid,
				0,
				stream,
				n_elements,
				m_nerf.density_grid.data(),
				m_nerf.training.n_images_for_training,
				m_nerf.training.dataset.metadata_gpu.data(),
				m_nerf.training.transforms_gpu.data(),
				m_training_step == 0
			);
		} else {
			CUDA_CHECK_THROW(cudaMemsetAsync(m_nerf.density_grid.data(), 0, sizeof(float) * n_elements, stream));
		}
	}

	auto run_phase = [&](uint32_t n_phase_samples, float thresh) {
		const default_rng_t phase_rng = m_nerf.training.density_grid_rng;
		for (uint32_t offset = 0; offset < n_phase_samples; offset += chunk_size) {
			const uint32_t count = std::min(chunk_size, n_phase_samples - offset);
			linear_kernel(
				generate_grid_samples_nerf_nonuniform,
				0,
				stream,
				count,
				offset,
				n_phase_samples,
				phase_rng,
				m_nerf.density_grid_ema_step,
				m_aabb,
				m_nerf.density_grid.data(),
				density_grid_positions,
				density_grid_indices,
				m_nerf.max_cascade + 1,
				thresh
			);

			GPUMatrix<network_precision_t, RM> density_matrix(mlp_out, padded_output_width, count);
			GPUMatrix<float> density_grid_position_matrix(
				(float*)density_grid_positions, sizeof(NerfPosition) / sizeof(float), count
			);
			m_nerf_network->density(stream, density_grid_position_matrix, density_matrix, false, false);

			linear_kernel(
				splat_grid_samples_nerf_max_nearest_neighbor,
				0,
				stream,
				count,
				density_grid_indices,
				mlp_out,
				density_grid_tmp,
				neus_inv_s(),
				m_nerf.training.noise
			);
		}
		m_nerf.training.density_grid_rng.advance();
	};

	uint32_t n_steps = 1;
	for (uint32_t i = 0; i < n_steps; ++i) {
		CUDA_CHECK_THROW(cudaMemsetAsync(density_grid_tmp, 0, sizeof(float) * n_elements, stream));

		run_phase(n_uniform_density_grid_samples, -0.01f);
		run_phase(n_nonuniform_density_grid_samples, NERF_MIN_OCCUPANCY_WEIGHT());

		linear_kernel(
			ema_grid_samples_nerf, 0, stream, n_elements, decay, m_nerf.density_grid_ema_step, m_nerf.density_grid.data(), density_grid_tmp
		);

		++m_nerf.density_grid_ema_step;
	}

	update_density_grid_mean_and_bitfield(stream);
}

void Testbed::update_density_grid_mean_and_bitfield(cudaStream_t stream) {
	const uint32_t n_elements = NERF_GRID_N_CELLS();

	size_t size_including_mips = grid_mip_offset(NERF_CASCADES()) / 8;
	m_nerf.density_grid_bitfield.enlarge(size_including_mips);
	m_nerf.density_grid_mean.enlarge(reduce_sum_workspace_size(n_elements));

	CUDA_CHECK_THROW(cudaMemsetAsync(m_nerf.density_grid_mean.data(), 0, sizeof(float), stream));
	reduce_sum(
		m_nerf.density_grid.data(),
		[n_elements] __device__(float val) { return fmaxf(val, 0.f) / (n_elements); },
		m_nerf.density_grid_mean.data(),
		n_elements,
		stream
	);

	linear_kernel(
		grid_to_bitfield,
		0,
		stream,
		n_elements / 8 * NERF_CASCADES(),
		n_elements / 8 * (m_nerf.max_cascade + 1),
		m_nerf.density_grid.data(),
		m_nerf.density_grid_bitfield.data(),
		m_nerf.density_grid_mean.data()
	);

	for (uint32_t level = 1; level < NERF_CASCADES(); ++level) {
		linear_kernel(
			bitfield_max_pool,
			0,
			stream,
			n_elements / 64,
			m_nerf.get_density_grid_bitfield_mip(level - 1),
			m_nerf.get_density_grid_bitfield_mip(level)
		);
	}

	set_all_devices_dirty();
}

__global__ void mark_density_grid_in_sphere_empty_kernel(const uint32_t n_elements, float* density_grid, vec3 pos, float radius) {
	const uint32_t i = threadIdx.x + blockIdx.x * blockDim.x;
	if (i >= n_elements) {
		return;
	}

	// Random position within that cellq
	uint32_t level = i / NERF_GRID_N_CELLS();
	uint32_t pos_idx = i % NERF_GRID_N_CELLS();

	uint32_t x = morton3D_invert(pos_idx >> 0);
	uint32_t y = morton3D_invert(pos_idx >> 1);
	uint32_t z = morton3D_invert(pos_idx >> 2);

	float cell_radius = scalbnf(SQRT3(), level) / NERF_GRIDSIZE();
	vec3 cell_pos = ((vec3{(float)x + 0.5f, (float)y + 0.5f, (float)z + 0.5f}) / (float)NERF_GRIDSIZE() - 0.5f) * scalbnf(1.0f, level) + 0.5f;

	// Disable if the cell touches the sphere (conservatively, by bounding the cell with a sphere)
	if (distance(pos, cell_pos) < radius + cell_radius) {
		density_grid[i] = -1.0f;
	}
}

void Testbed::mark_density_grid_in_sphere_empty(const vec3& pos, float radius, cudaStream_t stream) {
	const uint32_t n_elements = NERF_GRID_N_CELLS() * (m_nerf.max_cascade + 1);
	if (m_nerf.density_grid.size() != n_elements) {
		return;
	}

	linear_kernel(mark_density_grid_in_sphere_empty_kernel, 0, stream, n_elements, m_nerf.density_grid.data(), pos, radius);

	update_density_grid_mean_and_bitfield(stream);
}

void Testbed::NerfCounters::prepare_for_training_steps(cudaStream_t stream) {
	numsteps_counter.enlarge(1);
	numsteps_counter_compacted.enlarge(1);
	loss.enlarge(rays_per_batch);
	CUDA_CHECK_THROW(cudaMemsetAsync(numsteps_counter.data(), 0, sizeof(uint32_t), stream)); // clear the counter in the first slot
	CUDA_CHECK_THROW(cudaMemsetAsync(numsteps_counter_compacted.data(), 0, sizeof(uint32_t), stream)); // clear the counter in the first slot
	CUDA_CHECK_THROW(cudaMemsetAsync(loss.data(), 0, sizeof(float) * rays_per_batch, stream));
}

float Testbed::NerfCounters::update_after_training(uint32_t target_batch_size, bool get_loss_scalar, bool use_background, uint32_t n_samples_bg, cudaStream_t stream, uint32_t counter_cpu, uint32_t compacted_counter_cpu) {
	measured_batch_size = 0;
	measured_batch_size_before_compaction = 0;

	if (counter_cpu == 0 || compacted_counter_cpu == 0) {
		return use_background && get_loss_scalar ? reduce_sum(loss.data(), rays_per_batch, stream) : 0.0f;
	}

	measured_batch_size_before_compaction = counter_cpu;
	measured_batch_size = compacted_counter_cpu;

	float loss_scalar = 0.0;
	if (get_loss_scalar) {
		loss_scalar = reduce_sum(loss.data(), rays_per_batch, stream) * (float)measured_batch_size / (float)target_batch_size;
	}

	rays_per_batch = (uint32_t)((float)rays_per_batch * (float)target_batch_size / (float)measured_batch_size);
	// The background GEMM puts rays_per_batch * n_samples_bg / 128 on grid.y, which CUDA caps at 65535
	uint32_t max_rays = n_samples_bg ? std::min(1u << 18, 65535u * 128 / n_samples_bg / BATCH_SIZE_GRANULARITY * BATCH_SIZE_GRANULARITY) : 1u << 18;
	rays_per_batch = std::min(next_multiple(rays_per_batch, BATCH_SIZE_GRANULARITY), max_rays);

	return loss_scalar;
}

__global__ void warp_positions_in_place_kernel(const uint32_t n_elements, BoundingBox aabb, vec3* __restrict__ positions) {
	const uint32_t i = threadIdx.x + blockIdx.x * blockDim.x;
	if (i >= n_elements) return;
	positions[i] = warp_position(positions[i], aabb);
}

// SIREN eq. 6: keeps empty-space SDF away from zero, where it would otherwise
// corrupt the occupancy grid. Evaluates directly on density_model's output (row 0 = SDF).
__global__ void offsurface_loss_kernel(
	const uint32_t n_elements,
	const uint32_t sdf_width,
	const float loss_scale,
	const float weight,
	const network_precision_t* __restrict__ sdf_output,
	network_precision_t* __restrict__ dloss_dsdf
) {
	const uint32_t i = threadIdx.x + blockIdx.x * blockDim.x;
	if (i >= n_elements) return;

	network_precision_t* dst = dloss_dsdf + i * sdf_width;
	const float sdf = (float)sdf_output[i * sdf_width];
	const float e = __expf(-100.0f * fabsf(sdf));
	dst[0] = (network_precision_t)(loss_scale * weight * -100.0f * (sdf >= 0.0f ? 1.0f : -1.0f) * e / (float)n_elements);
	for (uint32_t d = 1; d < sdf_width; ++d) {
		dst[d] = (network_precision_t)0.0f;
	}
}

void Testbed::train_offsurface_step(uint32_t n_points, cudaStream_t stream) {
	if (m_nerf.training.offsurface_weight <= 0.0f) {
		return;
	}

	n_points = next_multiple(n_points, BATCH_SIZE_GRANULARITY);

	// When geometry is frozen (e.g. rgb_stage), off-surface gradients only touch frozen params.
	if (m_nerf_network->geometry_frozen()) {
		m_rng.advance(n_points * 3);
		return;
	}

	const auto& density_model = m_nerf_network->density_model();
	// Keep non-JIT layout so gradients accumulate cleanly into NerfNetwork's non-JIT weight gradients.
	density_model->set_jit_fusion(false);
	const uint32_t sdf_width = density_model->padded_output_width();

	GPUMemoryArena::Allocation alloc;
	auto scratch = allocate_workspace_and_distribute<vec3, network_precision_t, network_precision_t>(
		stream, &alloc, n_points, n_points * sdf_width, n_points * sdf_width
	);
	vec3* positions = std::get<0>(scratch);
	network_precision_t* sdf_out = std::get<1>(scratch);
	network_precision_t* dloss_dsdf = std::get<2>(scratch);

	generate_random_uniform<float>(stream, m_rng, n_points * 3, (float*)positions);
	linear_kernel(warp_positions_in_place_kernel, 0, stream, n_points, m_aabb, positions);

	GPUMatrix<float> pos_matrix((float*)positions, 3, n_points);
	GPUMatrix<network_precision_t> out_matrix(sdf_out, sdf_width, n_points);
	GPUMatrix<network_precision_t> dloss_matrix(dloss_dsdf, sdf_width, n_points);

	auto ctx = density_model->forward(stream, pos_matrix, &out_matrix, false, false);

	linear_kernel(
		offsurface_loss_kernel, 0, stream,
		n_points, sdf_width, LOSS_SCALE(), m_nerf.training.offsurface_weight, sdf_out, dloss_dsdf
	);

	density_model->backward(stream, *ctx, pos_matrix, out_matrix, dloss_matrix, nullptr, false, GradientMode::Accumulate);
}

__global__ void sphere_init_loss_kernel(
	const uint32_t n_elements,
	const uint32_t padded_output_width,
	const float loss_scale,
	const float radius,
	const float sign,
	const vec3* __restrict__ positions,
	const network_precision_t* __restrict__ network_output,
	network_precision_t* __restrict__ dloss_doutput,
	float* __restrict__ loss
) {
	const uint32_t i = threadIdx.x + blockIdx.x * blockDim.x;
	if (i >= n_elements) return;

	network_precision_t* dst = dloss_doutput + i * padded_output_width;
	for (uint32_t d = 0; d < padded_output_width; ++d) {
		dst[d] = (network_precision_t)0.0f;
	}

	const float target = sign * (length(positions[i] - vec3(0.5f)) - radius);
	const float diff = (float)network_output[i * padded_output_width + 3] - target;

	loss[i] = diff * diff / (float)n_elements;
	dst[3] = (network_precision_t)(loss_scale * 2.0f * diff / (float)n_elements);
}

float Testbed::init_sdf_to_sphere(uint32_t n_steps, float radius, uint32_t n_points, bool inside_out) {
	cudaStream_t stream = m_stream.get();

	n_points = next_multiple(n_points, BATCH_SIZE_GRANULARITY);

	const uint32_t floats_per_coord = sizeof(NerfCoordinate) / sizeof(float) + m_nerf_network->n_extra_dims();
	const uint32_t extra_stride = m_nerf_network->n_extra_dims() * sizeof(float);
	const uint32_t padded_output_width = m_nerf_network->padded_output_width();

	GPUMemory<vec3> positions(n_points);
	GPUMemory<float> coords(n_points * floats_per_coord);
	GPUMemory<network_precision_t> mlp_out(n_points * padded_output_width);
	GPUMemory<network_precision_t> dloss_dmlp_out(n_points * padded_output_width);
	GPUMemory<float> loss(n_points);

	GPUMatrix<float> coords_matrix((float*)coords.data(), floats_per_coord, n_points);
	GPUMatrix<network_precision_t> out_matrix(mlp_out.data(), padded_output_width, n_points);
	GPUMatrix<network_precision_t> dloss_matrix(dloss_dmlp_out.data(), padded_output_width, n_points);

	// The loss reaches only the SDF; Adam would otherwise drive the untouched rgb MLP to zero through its L2 term.
	const uint32_t n_density = (uint32_t)m_nerf_network->density_network()->n_params();
	const uint32_t n_rgb = (uint32_t)m_nerf_network->rgb_network()->n_params();
	const uint32_t n_pos_enc = (uint32_t)m_nerf_network->pos_encoding()->n_params();
	set_trainable_param_ranges({{0, n_density}, {n_density + n_rgb, n_density + n_rgb + n_pos_enc}});

	for (uint32_t step = 0; step < n_steps; ++step) {
		generate_random_uniform<float>(stream, m_rng, n_points * 3, (float*)positions.data());

		linear_kernel(
			generate_nerf_network_inputs_from_positions,
			0,
			stream,
			n_points,
			m_aabb,
			positions.data(),
			PitchedPtr<NerfCoordinate>((NerfCoordinate*)coords.data(), 1, 0, extra_stride),
			m_nerf.training.extra_dims_gpu.data(),
			nullptr,
			false
		);

		auto ctx = m_nerf_network->forward(stream, coords_matrix, &out_matrix, false, false);

		linear_kernel(
			sphere_init_loss_kernel, 0, stream,
			n_points, padded_output_width, LOSS_SCALE(), radius, inside_out ? -1.0f : 1.0f, positions.data(), mlp_out.data(), dloss_dmlp_out.data(), loss.data()
		);

		m_nerf_network->backward(stream, *ctx, coords_matrix, out_matrix, dloss_matrix, nullptr, false, GradientMode::Overwrite);
		m_trainer->optimizer_step(stream, LOSS_SCALE());
	}

	set_trainable_param_ranges({});

	const float loss_scalar = reduce_sum(loss.data(), n_points, stream);
	CUDA_CHECK_THROW(cudaStreamSynchronize(stream));

	return loss_scalar;
}

// First half: random cloud points with their normals; second half: uniform in the unit cube.
__global__ void sample_pointcloud_fit_batch(
	const uint32_t n_elements,
	const uint32_t n_surface,
	const uint32_t n_cloud_points,
	default_rng_t rng,
	const float* __restrict__ pointcloud,
	vec3* __restrict__ positions,
	vec3* __restrict__ normals
) {
	const uint32_t i = threadIdx.x + blockIdx.x * blockDim.x;
	if (i >= n_elements) return;

	rng.advance(i * 4);
	if (i < n_surface) {
		const float* p = pointcloud + (size_t)(rng.next_uint() % n_cloud_points) * 6;
		positions[i] = {p[0], p[1], p[2]};
		normals[i] = {p[3], p[4], p[5]};
	} else {
		positions[i] = {rng.next_float(), rng.next_float(), rng.next_float()};
		normals[i] = vec3(0.0f);
	}
}

// SIREN eq. 6 against an oriented point cloud: dL/dsdf to row 3, dL/dgradient to rows 4-6.
__global__ void pointcloud_fit_loss_kernel(
	const uint32_t n_elements,
	const uint32_t n_surface,
	const uint32_t padded_output_width,
	const vec3* __restrict__ normals,
	const network_precision_t* __restrict__ network_output,
	network_precision_t* __restrict__ dloss_doutput,
	float* __restrict__ loss_terms
) {
	constexpr float SURFACE_WEIGHT = 3e3f, NORMAL_WEIGHT = 1e2f, OFFSURFACE_WEIGHT = 1e2f, EIKONAL_WEIGHT = 5e1f;
	constexpr float OFFSURFACE_ALPHA = 100.0f;
	// Keeps the 1/grad_norm factors near MIN_GRAD_LEN from saturating the half gradients.
	constexpr float GRAD_CLIP = 0.1f;

	const uint32_t i = threadIdx.x + blockIdx.x * blockDim.x;
	if (i >= n_elements) return;

	const uint32_t n_offsurface = n_elements - n_surface;
	const network_precision_t* src = network_output + i * padded_output_width;
	const float sdf = (float)src[3];
	const vec3 grad = {(float)src[4], (float)src[5], (float)src[6]};
	const float grad_norm = fmaxf(length(grad), MIN_GRAD_LEN);
	const float sign = sdf >= 0.0f ? 1.0f : -1.0f;

	float dL_dsdf = 0.0f;
	vec3 dL_dgrad = (EIKONAL_WEIGHT * (grad_norm >= 1.0f ? 1.0f : -1.0f) / (float)n_elements / grad_norm) * grad;
	float terms[4] = {EIKONAL_WEIGHT * fabsf(grad_norm - 1.0f) / (float)n_elements, 0.0f, 0.0f, 0.0f};

	if (i < n_surface) {
		const vec3 n = normals[i];
		const float cos_sim = dot(grad, n) / grad_norm;
		terms[1] = SURFACE_WEIGHT * fabsf(sdf) / (float)n_surface;
		terms[2] = NORMAL_WEIGHT * (1.0f - cos_sim) / (float)n_surface;
		dL_dsdf = SURFACE_WEIGHT * sign / (float)n_surface;
		dL_dgrad -= (NORMAL_WEIGHT / (float)n_surface / grad_norm) * (n - (cos_sim / grad_norm) * grad);
	} else {
		const float penalty = __expf(-OFFSURFACE_ALPHA * fabsf(sdf));
		terms[3] = OFFSURFACE_WEIGHT * penalty / (float)n_offsurface;
		dL_dsdf = -OFFSURFACE_WEIGHT * OFFSURFACE_ALPHA * penalty * sign / (float)n_offsurface;
	}

	const float dL_dgrad_len = length(dL_dgrad);
	if (dL_dgrad_len > GRAD_CLIP) {
		dL_dgrad *= GRAD_CLIP / dL_dgrad_len;
	}

	for (uint32_t k = 0; k < 4; ++k) {
		loss_terms[k * n_elements + i] = terms[k];
	}

	network_precision_t* dst = dloss_doutput + i * padded_output_width;
	for (uint32_t d = 0; d < padded_output_width; ++d) {
		dst[d] = (network_precision_t)0.0f;
	}
	dst[3] = (network_precision_t)dL_dsdf;
	for (uint32_t d = 0; d < 3; ++d) {
		dst[4 + d] = (network_precision_t)dL_dgrad[d];
	}
}

float Testbed::init_sdf_to_pointcloud(const float* pointcloud, size_t n_points) {
	const auto& t = m_nerf.training;
	cudaStream_t stream = m_stream.get();

	const uint32_t batch_size = next_multiple(t.pretrain_mesh_batch_size, 2 * BATCH_SIZE_GRANULARITY);
	const uint32_t n_surface = batch_size / 2;
	const uint32_t floats_per_coord = sizeof(NerfCoordinate) / sizeof(float) + m_nerf_network->n_extra_dims();
	const uint32_t extra_stride = m_nerf_network->n_extra_dims() * sizeof(float);
	const uint32_t padded_output_width = m_nerf_network->padded_output_width();

	GPUMemory<float> cloud(n_points * 6);
	cloud.copy_from_host(pointcloud);

	GPUMemory<vec3> positions(batch_size);
	GPUMemory<vec3> normals(batch_size);
	GPUMemory<float> coords(batch_size * floats_per_coord);
	GPUMemory<network_precision_t> mlp_out(batch_size * padded_output_width);
	GPUMemory<network_precision_t> dloss_dmlp_out(batch_size * padded_output_width);
	GPUMemory<float> loss_terms(batch_size * 4);

	GPUMatrix<float> coords_matrix((float*)coords.data(), floats_per_coord, batch_size);
	GPUMatrix<network_precision_t> out_matrix(mlp_out.data(), padded_output_width, batch_size);
	GPUMatrix<network_precision_t> dloss_matrix(dloss_dmlp_out.data(), padded_output_width, batch_size);

	const uint32_t n_density = (uint32_t)m_nerf_network->density_network()->n_params();
	const uint32_t n_rgb = (uint32_t)m_nerf_network->rgb_network()->n_params();
	const uint32_t n_pos_enc = (uint32_t)m_nerf_network->pos_encoding()->n_params();
	set_trainable_param_ranges({{0, n_density}, {n_density + n_rgb, n_density + n_rgb + n_pos_enc}});

	auto hg_enc = dynamic_cast<MultiLevelEncoding<network_precision_t>*>(m_encoding.get());
	if (hg_enc) {
		hg_enc->set_max_level(1.0f);
	}
	const float saved_learning_rate = m_optimizer->learning_rate();
	m_optimizer->set_learning_rate(t.pretrain_learning_rate);

	float terms[4] = {};
	for (uint32_t step = 0; step < t.pretrain_steps; ++step) {
		linear_kernel(sample_pointcloud_fit_batch, 0, stream,
			batch_size, n_surface, (uint32_t)n_points, m_rng, cloud.data(), positions.data(), normals.data()
		);
		m_rng.advance();

		linear_kernel(
			generate_nerf_network_inputs_from_positions,
			0,
			stream,
			batch_size,
			m_aabb,
			positions.data(),
			PitchedPtr<NerfCoordinate>((NerfCoordinate*)coords.data(), 1, 0, extra_stride),
			m_nerf.training.extra_dims_gpu.data(),
			nullptr,
			false
		);

		auto ctx = m_nerf_network->forward(stream, coords_matrix, &out_matrix, false, false);
		// Unscaled: under LOSS_SCALE the taps' 1/(4a) overflows the half gradients.
		linear_kernel(pointcloud_fit_loss_kernel, 0, stream,
			batch_size, n_surface, padded_output_width, normals.data(), mlp_out.data(), dloss_dmlp_out.data(), loss_terms.data()
		);
		m_nerf_network->backward(stream, *ctx, coords_matrix, out_matrix, dloss_matrix, nullptr, false, GradientMode::Overwrite);
		m_trainer->optimizer_step(stream, 1.0f);

		if (step % 100 == 0 || step + 1 == t.pretrain_steps) {
			for (uint32_t k = 0; k < 4; ++k) {
				terms[k] = reduce_sum(loss_terms.data() + k * batch_size, batch_size, stream);
			}
			CUDA_CHECK_THROW(cudaStreamSynchronize(stream));
			tlog::info() << "pretrain " << step << " eikonal=" << terms[0] << " surface=" << terms[1] << " normal=" << terms[2] << " offsurface=" << terms[3];
		}
	}

	m_optimizer->set_learning_rate(saved_learning_rate);
	set_trainable_param_ranges({});
	return terms[0] + terms[1] + terms[2] + terms[3];
}

// Mirrors the target compositing of compute_loss_kernel_train_nerf; per-camera exposure is not
// applied, since nothing in the point-cloud init pipeline sets it.
inline __device__ vec3 rgb_target_from_texel(vec4 texsamp, vec3 background_color, bool linear_colors, EColorSpace color_space) {
	background_color = srgb_to_linear(background_color);

	if (linear_colors || color_space == EColorSpace::Linear) {
		const vec3 target = texsamp.rgb() + (1.0f - texsamp.a) * background_color;
		return linear_colors ? target : linear_to_srgb(target);
	}

	background_color = linear_to_srgb(background_color);
	return texsamp.a > 0.0f
		? linear_to_srgb(texsamp.rgb() / texsamp.a) * texsamp.a + (1.0f - texsamp.a) * background_color
		: background_color;
}

void Testbed::set_trainable_param_ranges(const std::vector<std::pair<uint32_t, uint32_t>>& ranges) {
	nlohmann::json* leaf_optimizer_config = &m_network_config["optimizer"];
	while (leaf_optimizer_config->contains("nested")) {
		leaf_optimizer_config = &(*leaf_optimizer_config)["nested"];
	}

	nlohmann::json json_ranges = nlohmann::json::array();
	for (const auto& range : ranges) {
		json_ranges.push_back({range.first, range.second});
	}

	(*leaf_optimizer_config)["trainable_ranges"] = json_ranges;
	m_optimizer->update_hyperparams(m_network_config["optimizer"]);

	if (m_nerf_network) {
		const uint32_t rgb_begin = (uint32_t)m_nerf_network->density_network()->n_params();
		const uint32_t rgb_end = rgb_begin + (uint32_t)m_nerf_network->rgb_network()->n_params();
		bool geom_frozen = !ranges.empty();
		for (const auto& range : ranges) {
			if (range.first < rgb_begin || range.second > rgb_end) {
				geom_frozen = false;
				break;
			}
		}
		m_nerf_network->set_geometry_frozen(geom_frozen);
	}
}

double Testbed::param_range_checksum(uint32_t begin, uint32_t end) {
	if (end <= begin || end > (uint32_t)m_network->n_params()) {
		throw std::runtime_error{"param_range_checksum: invalid range."};
	}

	const uint32_t n = end - begin;
	std::vector<network_precision_t> host(n);
	CUDA_CHECK_THROW(cudaMemcpy(host.data(), m_trainer->params() + begin, n * sizeof(network_precision_t), cudaMemcpyDeviceToHost));

	double sum = 0.0;
	for (uint32_t i = 0; i < n; ++i) {
		sum += (double)(float)host[i] * (double)(i + 1);
	}

	return sum;
}

std::vector<uint32_t> Testbed::param_block_sizes() const {
	return {
		(uint32_t)m_nerf_network->density_network()->n_params(),
		(uint32_t)m_nerf_network->rgb_network()->n_params(),
		(uint32_t)m_nerf_network->pos_encoding()->n_params(),
		(uint32_t)m_nerf_network->dir_encoding()->n_params(),
	};
}

float Testbed::pretrain_from_mesh(const float* vertices, const uint32_t* faces, size_t n_faces) {
	if (n_faces == 0) {
		throw std::runtime_error{"pretrain_from_mesh: empty mesh."};
	}

	const auto& t = m_nerf.training;

	cudaStream_t stream = m_stream.get();

	const vec3* v = (const vec3*)vertices;
	ScopeGuard pretrain_mesh_cleanup{[&]() {
		cudaStreamSynchronize(stream);
		m_sdf.triangle_bvh.reset();
		m_sdf.triangles_gpu.free_memory();
		m_sdf.triangle_cdf.free_memory();
		m_sdf.triangles_cpu.clear();
		m_sdf.triangles_cpu.shrink_to_fit();
		m_sdf.triangle_weights.clear();
		m_sdf.triangle_weights.shrink_to_fit();
		m_sdf.triangle_distribution = {};
	}};
	m_sdf.triangles_cpu.resize(n_faces);
	for (size_t f = 0; f < n_faces; ++f) {
		m_sdf.triangles_cpu[f] = {v[faces[f * 3]], v[faces[f * 3 + 1]], v[faces[f * 3 + 2]]};
	}

	m_sdf.triangle_bvh = TriangleBvh::make();
	m_sdf.triangle_bvh->build(m_sdf.triangles_cpu, 8);
	m_sdf.triangles_gpu.resize_and_copy_from_host(m_sdf.triangles_cpu);

	m_sdf.triangle_weights.resize(n_faces);
	for (size_t f = 0; f < n_faces; ++f) {
		m_sdf.triangle_weights[f] = m_sdf.triangles_cpu[f].surface_area();
	}
	m_sdf.triangle_distribution.build(m_sdf.triangle_weights);
	m_sdf.triangle_cdf.resize_and_copy_from_host(m_sdf.triangle_distribution.cdf);

	m_sdf.mesh_sdf_mode = EMeshSdfMode::Watertight;
	// load_mesh sets m_bounding_radius to |0.5|, which scales the near-surface offset.
	m_sdf.training.surface_offset_scale = length(vec3(0.5f)) / m_bounding_radius;

	const uint32_t batch_size = next_multiple(t.pretrain_mesh_batch_size, BATCH_SIZE_GRANULARITY);

	const auto& density_model = m_nerf_network->density_model();
	density_model->set_jit_fusion(m_nerf_network->jit_fusion());
	const uint32_t sdf_width = density_model->padded_output_width();

	GPUMemory<vec3> positions(batch_size);
	GPUMemory<float> distances(batch_size);
	GPUMemory<network_precision_t> sdf_out(batch_size * sdf_width);
	GPUMemory<network_precision_t> dloss_dsdf(batch_size * sdf_width);
	GPUMemory<float> loss_values(batch_size * sdf_width);

	const GPUMatrix<float> position_matrix((float*)positions.data(), 3, batch_size);
	const GPUMatrix<float> distance_matrix(distances.data(), 1, batch_size);
	GPUMatrix<network_precision_t> sdf_matrix(sdf_out.data(), sdf_width, batch_size);
	GPUMatrix<network_precision_t> dloss_matrix(dloss_dsdf.data(), sdf_width, batch_size);
	GPUMatrix<float> loss_matrix(loss_values.data(), sdf_width, batch_size);

	std::unique_ptr<Loss<network_precision_t>> mape{create_loss<network_precision_t>({{"otype", "MAPE"}})};

	const uint32_t n_density = (uint32_t)m_nerf_network->density_network()->n_params();
	const uint32_t n_rgb = (uint32_t)m_nerf_network->rgb_network()->n_params();
	const uint32_t n_pos_enc = (uint32_t)m_nerf_network->pos_encoding()->n_params();
	set_trainable_param_ranges({{0, n_density}, {n_density + n_rgb, n_density + n_rgb + n_pos_enc}});

	auto hg_enc = dynamic_cast<MultiLevelEncoding<network_precision_t>*>(m_encoding.get());
	if (hg_enc) {
		hg_enc->set_max_level(1.0f);
	}
	const float saved_learning_rate = m_optimizer->learning_rate();
	m_optimizer->set_learning_rate(t.pretrain_learning_rate);

	for (uint32_t step = 0; step < t.pretrain_steps; ++step) {
		generate_training_samples_sdf(positions.data(), distances.data(), batch_size, stream, false);
		linear_kernel(warp_positions_in_place_kernel, 0, stream, batch_size, m_aabb, positions.data());

		auto ctx = density_model->forward(stream, position_matrix, &sdf_matrix, false, false);
		mape->evaluate(stream, LOSS_SCALE() * t.pretrain_sdf_weight, sdf_matrix, distance_matrix, loss_matrix, dloss_matrix);
		density_model->backward(stream, *ctx, position_matrix, sdf_matrix, dloss_matrix, nullptr, false, GradientMode::Overwrite);
		m_trainer->optimizer_step(stream, LOSS_SCALE());

		if (step % 100 == 0) {
			const float loss = reduce_sum(loss_values.data(), batch_size * sdf_width, stream);
			CUDA_CHECK_THROW(cudaStreamSynchronize(stream));
			tlog::info() << "pretrain " << step << " mape=" << loss;
		}
	}

	m_optimizer->set_learning_rate(saved_learning_rate);
	set_trainable_param_ranges({});

	const float loss = reduce_sum(loss_values.data(), batch_size * sdf_width, stream);
	CUDA_CHECK_THROW(cudaStreamSynchronize(stream));
	return loss;
}

// Uniform pixels over all training images, with the foreground taken as empty (T = 1 at the cube exit).
__global__ void generate_background_pretrain_batch(
	const uint32_t n_rays,
	default_rng_t rng,
	const uint32_t n_training_images,
	const TrainingImageMetadata* __restrict__ metadata,
	const TrainingXForm* __restrict__ training_xforms,
	Buffer2DView<const vec2> distortion,
	BoundingBox aabb,
	const uint32_t n_samples,
	const vec3 background_color,
	const bool linear_colors,
	const EColorSpace color_space,
	const float* __restrict__ extra_dims_gpu,
	uint32_t n_extra_dims,
	float* __restrict__ coords,
	float* __restrict__ intervals,
	vec3* __restrict__ targets
) {
	const uint32_t i = threadIdx.x + blockIdx.x * blockDim.x;
	if (i >= n_rays) return;

	rng.advance((size_t)i * N_MAX_RANDOM_SAMPLES_PER_RAY());
	const uint32_t img = min((uint32_t)(random_val(rng) * n_training_images), n_training_images - 1);
	const TrainingImageMetadata& m = metadata[img];
	const vec2 uv = random_val_2d(rng);
	const mat4x3 xform = get_xform_given_rolling_shutter(training_xforms[img], m.rolling_shutter, uv, random_val(rng));

	Ray ray = m.rays
		? m.rays[pixel_idx(uv, m.resolution, 0)]
		: uv_to_ray(0, uv, m.resolution, m.focal_length, xform, m.principal_point, vec3(0.0f), 0.0f, 1.0f, 0.0f, {}, {}, m.lens, distortion);
	if (!ray.is_valid()) ray = {xform[3], xform[2]};

	background_samples(ray.o, normalize(ray.d), aabb, random_val(rng), n_samples, extra_dims_gpu + img * n_extra_dims, n_extra_dims,
		coords + (size_t)i * n_samples * (BACKGROUND_INPUT_DIMS + n_extra_dims), intervals + (size_t)i * n_samples);
	targets[i] = rgb_target_from_texel(read_rgba_opaque(uv, m.resolution, m.pixels), background_color, linear_colors, color_space);
}

// The background half of compute_loss_kernel_train_nerf, with the foreground transmittance fixed at 1.
__global__ void background_pretrain_loss(
	const uint32_t n_rays,
	const uint32_t n_samples,
	const uint32_t output_width,
	const float loss_scale,
	const vec3 background_color,
	const ELossType loss_type,
	const ENerfActivation rgb_activation,
	const ENerfActivation density_activation,
	const float* __restrict__ intervals,
	const vec3* __restrict__ targets,
	const network_precision_t* __restrict__ output,
	network_precision_t* __restrict__ dloss_doutput,
	float* __restrict__ loss
) {
	const uint32_t i = threadIdx.x + blockIdx.x * blockDim.x;
	if (i >= n_rays) return;

	const float* dt = intervals + (size_t)i * n_samples;
	const network_precision_t* out = output + (size_t)i * n_samples * output_width;
	network_precision_t* dL = dloss_doutput + (size_t)i * n_samples * output_width;

	vec3 rgb_ray = vec3(0.0f);
	float T = 1.0f;
	for (uint32_t j = 0; j < n_samples; ++j) {
		const tvec<network_precision_t, 4> val = *(const tvec<network_precision_t, 4>*)(out + (size_t)j * output_width);
		const float alpha = 1.0f - __expf(-network_to_density(float(val[3]), density_activation) * dt[j]);
		rgb_ray += alpha * T * network_to_rgb_vec(val, rgb_activation);
		T *= 1.0f - alpha;
	}
	rgb_ray += T * background_color;

	const LossAndGradient lg = loss_and_gradient(targets[i], rgb_ray, loss_type);
	loss[i] = mean(lg.loss) / (float)n_rays;
	const float scale = loss_scale / (float)n_rays;

	vec3 rgb_ray2 = vec3(0.0f);
	T = 1.0f;
	for (uint32_t j = 0; j < n_samples; ++j) {
		const tvec<network_precision_t, 4> val = *(const tvec<network_precision_t, 4>*)(out + (size_t)j * output_width);
		const vec3 rgb = network_to_rgb_vec(val, rgb_activation);
		const float raw_density = float(val[3]);
		const float alpha = 1.0f - __expf(-network_to_density(raw_density, density_activation) * dt[j]);
		const float weight = alpha * T;
		const float T_before = T;
		rgb_ray2 += weight * rgb;
		T *= 1.0f - alpha;

		const vec3 suffix = rgb_ray - rgb_ray2;
		const vec3 dloss_by_drgb = weight * lg.gradient;
		const float dloss_by_dalpha = dot(lg.gradient, T_before * rgb - suffix / fmaxf(1.0f - alpha, 1e-4f));

		tvec<network_precision_t, 4> local;
		local[0] = scale * dloss_by_drgb.x * network_to_rgb_derivative(float(val[0]), rgb_activation);
		local[1] = scale * dloss_by_drgb.y * network_to_rgb_derivative(float(val[1]), rgb_activation);
		local[2] = scale * dloss_by_drgb.z * network_to_rgb_derivative(float(val[2]), rgb_activation);
		local[3] = scale * dloss_by_dalpha * (1.0f - alpha) * dt[j] * network_to_density_derivative(raw_density, density_activation);
		*(tvec<network_precision_t, 4>*)(dL + (size_t)j * output_width) = local;
	}
}

float Testbed::pretrain_background(uint32_t n_steps, uint32_t n_rays) {
	if (!m_background_network || m_nerf.training.n_samples_bg == 0) {
		throw std::runtime_error{"pretrain_background: the network config has no background model."};
	}
	if (m_nerf.training.n_images_for_training == 0) {
		throw std::runtime_error{"pretrain_background: no training images."};
	}

	cudaStream_t stream = m_stream.get();
	n_rays = next_multiple(n_rays, BATCH_SIZE_GRANULARITY);
	const uint32_t n_samples = m_nerf.training.n_samples_bg;
	const uint32_t n_bg = n_rays * n_samples;
	const uint32_t width = m_background_network->padded_output_width();
	const bool linear_colors = m_nerf.training.linear_colors;
	const vec3 background_color = linear_colors ? srgb_to_linear(m_background_color.rgb()) : m_background_color.rgb();
	const uint32_t n_input_dims = m_background_network->input_width();

	GPUMemory<float> coords((size_t)n_bg * n_input_dims);
	GPUMemory<float> intervals(n_bg);
	GPUMemory<vec3> targets(n_rays);
	GPUMemory<network_precision_t> mlp_out((size_t)n_bg * width);
	GPUMemory<network_precision_t> dloss_dmlp_out((size_t)n_bg * width);
	GPUMemory<float> loss(n_rays);
	CUDA_CHECK_THROW(cudaMemsetAsync(dloss_dmlp_out.data(), 0, dloss_dmlp_out.get_bytes(), stream));

	GPUMatrix<float> coords_matrix(coords.data(), n_input_dims, n_bg);
	GPUMatrix<network_precision_t> out_matrix(mlp_out.data(), width, n_bg);
	GPUMatrix<network_precision_t> dloss_matrix(dloss_dmlp_out.data(), width, n_bg);

	for (uint32_t step = 0; step < n_steps; ++step) {
		linear_kernel(generate_background_pretrain_batch, 0, stream,
			n_rays, m_rng, m_nerf.training.n_images_for_training,
			m_nerf.training.dataset.metadata_gpu.data(), m_nerf.training.transforms_gpu.data(), m_distortion.view(),
			m_aabb, n_samples, background_color, linear_colors, m_color_space,
			m_nerf.training.extra_dims_gpu.data(), n_input_dims - BACKGROUND_INPUT_DIMS,
			coords.data(), intervals.data(), targets.data()
		);
		m_rng.advance();

		auto bg_ctx = m_background_network->forward(stream, coords_matrix, &out_matrix, false, false);
		linear_kernel(background_pretrain_loss, 0, stream,
			n_rays, n_samples, width, LOSS_SCALE(), background_color, m_nerf.training.loss_type,
			m_nerf.background_rgb_activation, m_nerf.background_density_activation,
			intervals.data(), targets.data(), mlp_out.data(), dloss_dmlp_out.data(), loss.data()
		);
		m_background_network->backward(stream, *bg_ctx, coords_matrix, out_matrix, dloss_matrix, nullptr, false, GradientMode::Overwrite);
		m_background_trainer->optimizer_step(stream, LOSS_SCALE());

		if (step % 100 == 0 || step + 1 == n_steps) {
			const float l = reduce_sum(loss.data(), n_rays, stream);
			CUDA_CHECK_THROW(cudaStreamSynchronize(stream));
			tlog::info() << "background init " << step << " loss=" << l;
		}
	}

	const float total = reduce_sum(loss.data(), n_rays, stream);
	CUDA_CHECK_THROW(cudaStreamSynchronize(stream));
	return total;
}

void Testbed::train_nerf(uint32_t target_batch_size, bool get_loss_scalar, cudaStream_t stream) {
	if (m_nerf.training.n_images_for_training == 0) {
		return;
	}
	if (m_background_network) {
		if (m_nerf.training.n_samples_bg == 0) {
			throw std::runtime_error{"Background n_samples must be positive."};
		}
	}

	if (m_nerf.training.include_sharpness_in_error) {
		size_t n_cells = NERF_GRID_N_CELLS() * NERF_CASCADES();
		if (m_nerf.training.sharpness_grid.size() < n_cells) {
			m_nerf.training.sharpness_grid.enlarge(NERF_GRID_N_CELLS() * NERF_CASCADES());
			CUDA_CHECK_THROW(cudaMemsetAsync(m_nerf.training.sharpness_grid.data(), 0, m_nerf.training.sharpness_grid.get_bytes(), stream));
		}

		if (m_training_step == 0) {
			CUDA_CHECK_THROW(cudaMemsetAsync(m_nerf.training.sharpness_grid.data(), 0, m_nerf.training.sharpness_grid.get_bytes(), stream));
		} else {
			linear_kernel(
				decay_sharpness_grid_nerf, 0, stream, m_nerf.training.sharpness_grid.size(), 0.95f, m_nerf.training.sharpness_grid.data()
			);
		}
	}
	m_nerf.training.counters_rgb.prepare_for_training_steps(stream);

	m_nerf.training.variance_gradient_gpu.enlarge(1);
	CUDA_CHECK_THROW(cudaMemsetAsync(m_nerf.training.variance_gradient_gpu.data(), 0, sizeof(float), stream));

	if (m_nerf.training.n_steps_since_cam_update == 0) {
		CUDA_CHECK_THROW(
			cudaMemsetAsync(m_nerf.training.cam_pos_gradient_gpu.data(), 0, m_nerf.training.cam_pos_gradient_gpu.get_bytes(), stream)
		);
		CUDA_CHECK_THROW(
			cudaMemsetAsync(m_nerf.training.cam_rot_gradient_gpu.data(), 0, m_nerf.training.cam_rot_gradient_gpu.get_bytes(), stream)
		);
		CUDA_CHECK_THROW(cudaMemsetAsync(
			m_nerf.training.cam_exposure_gradient_gpu.data(), 0, m_nerf.training.cam_exposure_gradient_gpu.get_bytes(), stream
		));
		CUDA_CHECK_THROW(cudaMemsetAsync(m_distortion.map->gradients(), 0, sizeof(float) * m_distortion.map->n_params(), stream));
		CUDA_CHECK_THROW(cudaMemsetAsync(m_distortion.map->gradient_weights(), 0, sizeof(float) * m_distortion.map->n_params(), stream));
		CUDA_CHECK_THROW(cudaMemsetAsync(
			m_nerf.training.cam_focal_length_gradient_gpu.data(), 0, m_nerf.training.cam_focal_length_gradient_gpu.get_bytes(), stream
		));
	}

	if (m_nerf.training.n_steps_since_error_map_update == 0 && !m_nerf.training.dataset.metadata.empty()) {
		uint32_t n_samples_per_image = (m_nerf.training.n_steps_between_error_map_updates * m_nerf.training.counters_rgb.rays_per_batch) /
			m_nerf.training.dataset.n_images;
		ivec2 res = m_nerf.training.dataset.metadata[0].resolution;
		m_nerf.training.error_map.resolution = min(ivec2((int)(std::sqrt(std::sqrt((float)n_samples_per_image)) * (3.5f * m_nerf.training.error_map_scale))), res);
		m_nerf.training.error_map.data.resize(product(m_nerf.training.error_map.resolution) * m_nerf.training.dataset.n_images);
		CUDA_CHECK_THROW(cudaMemsetAsync(m_nerf.training.error_map.data.data(), 0, m_nerf.training.error_map.data.get_bytes(), stream));
	}

	float* envmap_gradient = m_nerf.training.train_envmap ? m_envmap.envmap->gradients() : nullptr;
	if (envmap_gradient) {
		CUDA_CHECK_THROW(cudaMemsetAsync(envmap_gradient, 0, sizeof(float) * m_envmap.envmap->n_params(), stream));
	}

	train_nerf_step(target_batch_size, m_nerf.training.counters_rgb, stream);

	train_offsurface_step(1024, stream);

	m_trainer->optimizer_step(stream, LOSS_SCALE());

	if (m_background_trainer && m_nerf.training.n_samples_bg > 0) {
		m_background_trainer->optimizer_step(stream, LOSS_SCALE());
	}

	if (!m_nerf.training.step_readback_pinned) {
		Testbed::Nerf::Training::StepReadback* raw_rb = nullptr;
		CUDA_CHECK_THROW(cudaHostAlloc((void**)&raw_rb, sizeof(Testbed::Nerf::Training::StepReadback), cudaHostAllocDefault));
		m_nerf.training.step_readback_pinned.reset(raw_rb);
	}
	auto* rb = m_nerf.training.step_readback_pinned.get();
	CUDA_CHECK_THROW(cudaMemcpyAsync(&rb->variance_gradient, m_nerf.training.variance_gradient_gpu.data(), sizeof(float), cudaMemcpyDeviceToHost, stream));
	CUDA_CHECK_THROW(cudaMemcpyAsync(&rb->numsteps, m_nerf.training.counters_rgb.numsteps_counter.data(), sizeof(uint32_t), cudaMemcpyDeviceToHost, stream));
	CUDA_CHECK_THROW(cudaMemcpyAsync(&rb->numsteps_compacted, m_nerf.training.counters_rgb.numsteps_counter_compacted.data(), sizeof(uint32_t), cudaMemcpyDeviceToHost, stream));

	if (envmap_gradient) {
		m_envmap.trainer->optimizer_step(stream, LOSS_SCALE());
	}

	CUDA_CHECK_THROW(cudaStreamSynchronize(stream));

	m_nerf.training.variance_opt.set_learning_rate(m_nerf.training.variance_learning_rate);
	m_nerf.training.variance_opt.step(rb->variance_gradient / LOSS_SCALE());

	++m_training_step;

	float loss_scalar = m_nerf.training.counters_rgb.update_after_training(target_batch_size, get_loss_scalar, m_background_network != nullptr, m_background_network ? m_nerf.training.n_samples_bg : 0, stream, rb->numsteps, rb->numsteps_compacted);
	bool zero_records = m_nerf.training.counters_rgb.measured_batch_size == 0 && !m_background_network;
	if (get_loss_scalar) {
		m_loss_scalar.update(loss_scalar);
	}

	if (zero_records) {
		m_loss_scalar.set(0.f);
		tlog::warning() << "Nerf training generated 0 samples. Aborting training.";
		m_train = false;
	}

	// Compute CDFs from the error map
	m_nerf.training.n_steps_since_error_map_update += 1;
	// This is low-overhead enough to warrant always being on.
	// It makes for useful visualizations of the training error.
	bool accumulate_error = true;
	if (accumulate_error && m_nerf.training.n_steps_since_error_map_update >= m_nerf.training.n_steps_between_error_map_updates) {
		m_nerf.training.error_map.cdf_resolution = m_nerf.training.error_map.resolution;
		m_nerf.training.error_map.cdf_x_cond_y.resize(product(m_nerf.training.error_map.cdf_resolution) * m_nerf.training.dataset.n_images);
		m_nerf.training.error_map.cdf_y.resize(m_nerf.training.error_map.cdf_resolution.y * m_nerf.training.dataset.n_images);
		m_nerf.training.error_map.cdf_img.resize(m_nerf.training.dataset.n_images);

		CUDA_CHECK_THROW(
			cudaMemsetAsync(m_nerf.training.error_map.cdf_x_cond_y.data(), 0, m_nerf.training.error_map.cdf_x_cond_y.get_bytes(), stream)
		);
		CUDA_CHECK_THROW(cudaMemsetAsync(m_nerf.training.error_map.cdf_y.data(), 0, m_nerf.training.error_map.cdf_y.get_bytes(), stream));
		CUDA_CHECK_THROW(cudaMemsetAsync(m_nerf.training.error_map.cdf_img.data(), 0, m_nerf.training.error_map.cdf_img.get_bytes(), stream));

		const dim3 threads = {16, 8, 1};
		const dim3 blocks = {
			div_round_up((uint32_t)m_nerf.training.error_map.cdf_resolution.y, threads.x),
			div_round_up((uint32_t)m_nerf.training.dataset.n_images, threads.y),
			1
		};
		construct_cdf_2d<<<blocks, threads, 0, stream>>>(
			m_nerf.training.dataset.n_images,
			m_nerf.training.error_map.cdf_resolution.y,
			m_nerf.training.error_map.cdf_resolution.x,
			m_nerf.training.error_map.data.data(),
			m_nerf.training.error_map.cdf_x_cond_y.data(),
			m_nerf.training.error_map.cdf_y.data()
		);
		linear_kernel(
			construct_cdf_1d,
			0,
			stream,
			m_nerf.training.dataset.n_images,
			m_nerf.training.error_map.cdf_resolution.y,
			m_nerf.training.error_map.cdf_y.data(),
			m_nerf.training.error_map.cdf_img.data()
		);

		// Compute image CDF on the CPU. It's single-threaded anyway. No use parallelizing.
		m_nerf.training.error_map.pmf_img_cpu.resize(m_nerf.training.error_map.cdf_img.size());
		m_nerf.training.error_map.cdf_img.copy_to_host(m_nerf.training.error_map.pmf_img_cpu);
		std::vector<float> cdf_img_cpu = m_nerf.training.error_map.pmf_img_cpu; // Copy unnormalized PDF into CDF buffer
		float cum = 0;
		for (float& f : cdf_img_cpu) {
			cum += f;
			f = cum;
		}
		float norm = 1.0f / cum;
		for (size_t i = 0; i < cdf_img_cpu.size(); ++i) {
			constexpr float MIN_PMF = 0.1f;
			m_nerf.training.error_map.pmf_img_cpu[i] = (1.0f - MIN_PMF) * m_nerf.training.error_map.pmf_img_cpu[i] * norm +
				MIN_PMF / (float)m_nerf.training.dataset.n_images;
			cdf_img_cpu[i] = (1.0f - MIN_PMF) * cdf_img_cpu[i] * norm + MIN_PMF * (float)(i + 1) / (float)m_nerf.training.dataset.n_images;
		}
		m_nerf.training.error_map.cdf_img.copy_from_host(cdf_img_cpu);

		// Reset counters and decrease update rate.
		m_nerf.training.n_steps_since_error_map_update = 0;
		m_nerf.training.n_rays_since_error_map_update = 0;
		m_nerf.training.error_map.is_cdf_valid = true;

		m_nerf.training.n_steps_between_error_map_updates = (uint32_t)(m_nerf.training.n_steps_between_error_map_updates * m_nerf.training.error_map_growth);
	}

	// Get extrinsics gradients
	m_nerf.training.n_steps_since_cam_update += 1;

	bool train_camera = m_nerf.training.optimize_extrinsics || m_nerf.training.optimize_distortion ||
		m_nerf.training.optimize_focal_length || m_nerf.training.optimize_exposure;
	if (train_camera && m_nerf.training.n_steps_since_cam_update >= m_nerf.training.n_steps_between_cam_updates) {
		float per_camera_loss_scale = (float)m_nerf.training.n_images_for_training / LOSS_SCALE() /
			(float)m_nerf.training.n_steps_between_cam_updates;

		if (m_nerf.training.optimize_extrinsics) {
			CUDA_CHECK_THROW(cudaMemcpyAsync(
				m_nerf.training.cam_pos_gradient.data(),
				m_nerf.training.cam_pos_gradient_gpu.data(),
				m_nerf.training.cam_pos_gradient_gpu.get_bytes(),
				cudaMemcpyDeviceToHost,
				stream
			));
			CUDA_CHECK_THROW(cudaMemcpyAsync(
				m_nerf.training.cam_rot_gradient.data(),
				m_nerf.training.cam_rot_gradient_gpu.data(),
				m_nerf.training.cam_rot_gradient_gpu.get_bytes(),
				cudaMemcpyDeviceToHost,
				stream
			));

			CUDA_CHECK_THROW(cudaStreamSynchronize(stream));

			// Optimization step
			for (uint32_t i = 0; i < m_nerf.training.n_images_for_training; ++i) {
				vec3 pos_gradient = m_nerf.training.cam_pos_gradient[i] * per_camera_loss_scale;
				vec3 rot_gradient = m_nerf.training.cam_rot_gradient[i] * per_camera_loss_scale;

				float l2_reg = m_nerf.training.extrinsic_l2_reg;
				pos_gradient += m_nerf.training.cam_pos_offset[i].variable() * l2_reg;
				rot_gradient += m_nerf.training.cam_rot_offset[i].variable() * l2_reg;

				m_nerf.training.cam_pos_offset[i].set_learning_rate(
					std::max(
						m_nerf.training.extrinsic_learning_rate * std::pow(0.33f, (float)(m_nerf.training.cam_pos_offset[i].step() / 128)),
						m_optimizer->learning_rate() / 1000.0f
					)
				);
				m_nerf.training.cam_rot_offset[i].set_learning_rate(
					std::max(
						m_nerf.training.extrinsic_learning_rate * std::pow(0.33f, (float)(m_nerf.training.cam_rot_offset[i].step() / 128)),
						m_optimizer->learning_rate() / 1000.0f
					)
				);

				m_nerf.training.cam_pos_offset[i].step(pos_gradient);
				m_nerf.training.cam_rot_offset[i].step(rot_gradient);
			}

			m_nerf.training.update_transforms();
		}

		if (m_nerf.training.optimize_distortion) {
			linear_kernel(
				safe_divide, 0, stream, m_distortion.map->n_params(), m_distortion.map->gradients(), m_distortion.map->gradient_weights()
			);
			m_distortion.trainer->optimizer_step(stream, LOSS_SCALE() * (float)m_nerf.training.n_steps_between_cam_updates);
		}

		if (m_nerf.training.optimize_focal_length) {
			CUDA_CHECK_THROW(cudaMemcpyAsync(
				&m_nerf.training.cam_focal_length_gradient,
				m_nerf.training.cam_focal_length_gradient_gpu.data(),
				m_nerf.training.cam_focal_length_gradient_gpu.get_bytes(),
				cudaMemcpyDeviceToHost,
				stream
			));
			CUDA_CHECK_THROW(cudaStreamSynchronize(stream));
			vec2 focal_length_gradient = m_nerf.training.cam_focal_length_gradient * per_camera_loss_scale;
			float l2_reg = m_nerf.training.intrinsic_l2_reg;
			focal_length_gradient += m_nerf.training.cam_focal_length_offset.variable() * l2_reg;
			m_nerf.training.cam_focal_length_offset.set_learning_rate(
				std::max(
					1e-3f * std::pow(0.33f, (float)(m_nerf.training.cam_focal_length_offset.step() / 128)), m_optimizer->learning_rate() / 1000.0f
				)
			);
			m_nerf.training.cam_focal_length_offset.step(focal_length_gradient);
			m_nerf.training.dataset.update_metadata();
		}

		if (m_nerf.training.optimize_exposure) {
			CUDA_CHECK_THROW(cudaMemcpyAsync(
				m_nerf.training.cam_exposure_gradient.data(),
				m_nerf.training.cam_exposure_gradient_gpu.data(),
				m_nerf.training.cam_exposure_gradient_gpu.get_bytes(),
				cudaMemcpyDeviceToHost,
				stream
			));

			vec3 mean_exposure = vec3(0.0f);

			// Optimization step
			for (uint32_t i = 0; i < m_nerf.training.n_images_for_training; ++i) {
				vec3 gradient = m_nerf.training.cam_exposure_gradient[i] * per_camera_loss_scale;

				float l2_reg = m_nerf.training.exposure_l2_reg;
				gradient += m_nerf.training.cam_exposure[i].variable() * l2_reg;

				m_nerf.training.cam_exposure[i].set_learning_rate(m_optimizer->learning_rate());
				m_nerf.training.cam_exposure[i].step(gradient);

				mean_exposure += m_nerf.training.cam_exposure[i].variable();
			}

			mean_exposure /= (float)m_nerf.training.n_images_for_training;

			// Renormalize
			std::vector<vec3> cam_exposures(m_nerf.training.n_images_for_training);
			for (uint32_t i = 0; i < m_nerf.training.n_images_for_training; ++i) {
				cam_exposures[i] = m_nerf.training.cam_exposure[i].variable() -= mean_exposure;
			}

			CUDA_CHECK_THROW(cudaMemcpyAsync(
				m_nerf.training.cam_exposure_gpu.data(),
				cam_exposures.data(),
				m_nerf.training.n_images_for_training * sizeof(vec3),
				cudaMemcpyHostToDevice,
				stream
			));
		}

		m_nerf.training.n_steps_since_cam_update = 0;
	}
}

void Testbed::start_main_loop() {
	m_training_step = 0;
	m_nerf.training.n_steps_since_error_map_update = 0;
	m_nerf.training.n_rays_since_error_map_update = 0;
	m_nerf.training.n_steps_between_error_map_updates = 128;
	m_nerf.training.error_map.is_cdf_valid = false;
}

float Testbed::neus_anneal_t() const {
	const auto& t = m_nerf.training;
	if (t.anneal_steps == 0) {
		return 1.0f;
	}
	return std::min(1.0f, t.anneal_start + (1.0f - t.anneal_start) * (float)m_training_step / (float)t.anneal_steps);
}

// max(trained, floor); the floor is 0 before inv_s_floor_ramp_start, then log-linear from start to end.
float Testbed::neus_inv_s() const {
	const auto& t = m_nerf.training;
	const float inv_s = std::exp(10.0f * t.variance_opt.variable());
	if (t.inv_s_floor_end <= 0.0f || m_training_step < t.inv_s_floor_ramp_start) {
		return inv_s;
	}
	const float x = std::min(1.0f, (float)(m_training_step - t.inv_s_floor_ramp_start) / (float)std::max(t.inv_s_floor_ramp_steps, 1u));
	return std::max(inv_s, t.inv_s_floor_start * std::pow(t.inv_s_floor_end / t.inv_s_floor_start, x));
}

float Testbed::neus_cos_anneal_ratio() const {
	return neus_anneal_t();
}

float Testbed::fd_offset() const {
	return m_nerf_network->fd_offset();
}

// Neuralangelo's decay of the curvature weight by the grid growth factor per opened level, made
// continuous: the weight scales with the FD step, relative to the coarsest level's cell.
float Testbed::curvature_weight_at_level(float weight) const {
	return weight * m_nerf_network->fd_cell(m_nerf_network->fd_level()) / m_nerf_network->fd_cell(0.0f);
}

float Testbed::neus_c2f_t() const {
	const auto& t = m_nerf.training;
	if (t.c2f_steps == 0) {
		return 1.0f;
	}
	return std::min(1.0f, t.c2f_start + (1.0f - t.c2f_start) * (float)m_training_step / (float)t.c2f_steps);
}

float Testbed::rgb_blur_radius_now() const {
	const auto& t = m_nerf.training;
	if (t.rgb_blur_steps == 0) {
		return 0.0f;
	}
	return t.rgb_blur_radius * std::max(0.0f, 1.0f - (float)m_training_step / (float)t.rgb_blur_steps);
}

void Testbed::train_nerf_step(uint32_t target_batch_size, Testbed::NerfCounters& counters, cudaStream_t stream) {
	const uint32_t padded_output_width = m_network->padded_output_width();
	const uint32_t n_importance = m_nerf.training.n_importance;
	const uint32_t max_ray_samples = std::max(m_nerf.training.n_samples_per_ray + 2 * n_importance, 1u);
	const uint32_t max_samples = next_multiple(
		(uint32_t)std::min<uint64_t>((uint64_t)target_batch_size * 16, (uint64_t)counters.rays_per_batch * max_ray_samples),
		BATCH_SIZE_GRANULARITY
	);
	const uint32_t floats_per_coord = sizeof(NerfCoordinate) / sizeof(float) + m_nerf_network->n_extra_dims();
	const uint32_t extra_stride = m_nerf_network->n_extra_dims() * sizeof(float); // extra stride on top of base NerfCoordinate struct
	const uint32_t n_samples_bg = m_background_network ? m_nerf.training.n_samples_bg : 0;
	const bool use_bg = n_samples_bg > 0;
	const uint32_t bg_padded_output_width = use_bg ? m_background_network->padded_output_width() : 0;
	const uint32_t bg_floats_per_coord = use_bg ? m_background_network->input_width() : BACKGROUND_INPUT_DIMS;

	GPUMemoryArena::Allocation alloc;
	auto scratch = allocate_workspace_and_distribute<
		uint32_t,            // ray_indices
		Ray,                 // rays
		uint32_t,            // numsteps
		float,               // coords
		float,               // max_level
		network_precision_t, // mlp_out
		network_precision_t, // dloss_dmlp_out
		float,               // coords_compacted
		float,               // coords_gradient
		float,               // max_level_compacted
		uint32_t,            // ray_counter
		BgRayFgState,        // bg_fg_state
		uint32_t,            // bg_active_rays
		uint32_t             // bg_active_counter
		>(
		stream,
		&alloc,
		counters.rays_per_batch,
		counters.rays_per_batch,
		counters.rays_per_batch * 2,
		max_samples * floats_per_coord,
		max_samples,
		std::max(target_batch_size, max_samples) * padded_output_width,
		target_batch_size * padded_output_width,
		target_batch_size * floats_per_coord,
		target_batch_size * floats_per_coord,
		target_batch_size,
		1,
		use_bg ? counters.rays_per_batch : 1u,
		use_bg ? counters.rays_per_batch : 1u,
		1u
	);

	// TODO: C++17 structured binding
	uint32_t* ray_indices = std::get<0>(scratch);
	Ray* rays_unnormalized = std::get<1>(scratch);
	uint32_t* numsteps = std::get<2>(scratch);
	float* coords = std::get<3>(scratch);
	float* max_level = std::get<4>(scratch);
	network_precision_t* mlp_out = std::get<5>(scratch);
	network_precision_t* dloss_dmlp_out = std::get<6>(scratch);
	float* coords_compacted = std::get<7>(scratch);
	float* coords_gradient = std::get<8>(scratch);
	float* max_level_compacted = std::get<9>(scratch);
	uint32_t* ray_counter = std::get<10>(scratch);
	BgRayFgState* bg_fg_state = std::get<11>(scratch);
	uint32_t* bg_active_rays = std::get<12>(scratch);
	uint32_t* bg_active_counter = std::get<13>(scratch);

	uint32_t max_inference;
	if (counters.measured_batch_size_before_compaction == 0) {
		counters.measured_batch_size_before_compaction = max_inference = max_samples;
	} else {
		max_inference = next_multiple(std::min(counters.measured_batch_size_before_compaction, max_samples), BATCH_SIZE_GRANULARITY);
	}

	GPUMatrix<float> compacted_coords_matrix((float*)coords_compacted, floats_per_coord, target_batch_size);
	GPUMatrix<network_precision_t> compacted_rgbsigma_matrix(mlp_out, padded_output_width, target_batch_size);

	GPUMatrix<network_precision_t> gradient_matrix(dloss_dmlp_out, padded_output_width, target_batch_size);

	if (m_training_step == 0) {
		counters.n_rays_total = 0;
	}

	uint32_t n_rays_total = counters.n_rays_total;
	counters.n_rays_total += counters.rays_per_batch;
	m_nerf.training.n_rays_since_error_map_update += counters.rays_per_batch;

	// If we have an envmap, prepare its gradient buffer
	float* envmap_gradient = m_nerf.training.train_envmap ? m_envmap.envmap->gradients() : nullptr;

	bool sample_focal_plane_proportional_to_error = m_nerf.training.error_map.is_cdf_valid &&
		m_nerf.training.sample_focal_plane_proportional_to_error;
	bool sample_image_proportional_to_error = m_nerf.training.error_map.is_cdf_valid && m_nerf.training.sample_image_proportional_to_error;
	bool include_sharpness_in_error = m_nerf.training.include_sharpness_in_error;
	// This is low-overhead enough to warrant always being on.
	// It makes for useful visualizations of the training error.
	bool accumulate_error = true;

	CUDA_CHECK_THROW(cudaMemsetAsync(ray_counter, 0, sizeof(uint32_t), stream));
	CUDA_CHECK_THROW(cudaMemsetAsync(dloss_dmlp_out, 0, (size_t)target_batch_size * padded_output_width * sizeof(network_precision_t), stream));
	if (use_bg) {
		CUDA_CHECK_THROW(cudaMemsetAsync(coords_compacted, 0, (size_t)target_batch_size * floats_per_coord * sizeof(float), stream));
	}

	auto hg_enc = dynamic_cast<MultiLevelEncoding<network_precision_t>*>(m_encoding.get());

	const NerfRayBatch batch{
		ray_counter, counters.numsteps_counter.data(), ray_indices, rays_unnormalized, numsteps, {(NerfCoordinate*)coords, 1, 0, extra_stride}
	};
	linear_kernel(
		generate_training_samples_nerf,
		0,
		stream,
		counters.rays_per_batch,
		m_aabb,
		max_inference,
		n_rays_total,
		m_rng,
		batch,
		m_nerf.training.n_images_for_training,
		m_nerf.training.dataset.metadata_gpu.data(),
		m_nerf.training.transforms_gpu.data(),
		m_nerf.density_grid_bitfield.data(),
		m_nerf.max_cascade,
		m_max_level_rand_training,
		max_level,
		m_nerf.training.snap_to_pixel_centers,
		m_nerf.training.train_envmap,
		m_nerf.training.n_samples_per_ray,
		m_distortion.view(),
		sample_focal_plane_proportional_to_error ? m_nerf.training.error_map.cdf_x_cond_y.data() : nullptr,
		sample_focal_plane_proportional_to_error ? m_nerf.training.error_map.cdf_y.data() : nullptr,
		sample_image_proportional_to_error ? m_nerf.training.error_map.cdf_img.data() : nullptr,
		m_nerf.training.error_map.cdf_resolution,
		m_nerf.training.extra_dims_gpu.data(),
		m_nerf_network->n_extra_dims(),
		n_importance,
		use_bg
	);

	if (use_bg) {
		CUDA_CHECK_THROW(cudaMemsetAsync(bg_active_counter, 0, sizeof(uint32_t), stream));
	}

	if (hg_enc) {
		hg_enc->set_max_level(neus_c2f_t());
		hg_enc->set_max_level_gpu(m_max_level_rand_training ? max_level : nullptr);
	}

	GPUMatrix<float> coords_matrix(coords, floats_per_coord, max_inference);
	GPUMatrix<network_precision_t> rgbsigma_matrix(mlp_out, padded_output_width, max_inference);
	infer_nerf_samples(
		stream, *m_nerf_network, m_aabb, batch, counters.rays_per_batch, n_importance, m_nerf.training.projected_area,
		m_nerf.training.noise, coords_matrix, rgbsigma_matrix, false, m_max_level_rand_training
	);

	if (hg_enc) {
		hg_enc->set_max_level_gpu(m_max_level_rand_training ? max_level_compacted : nullptr);
	}

	if (use_bg) {
		linear_kernel(
			foreground_prepass_bg_train_nerf,
			0,
			stream,
			counters.rays_per_batch,
			m_aabb,
			n_rays_total,
			m_rng,
			target_batch_size,
			ray_counter,
			padded_output_width,
			m_background_color.rgb(),
			m_color_space,
			m_nerf.training.linear_colors,
			m_nerf.training.n_images_for_training,
			m_nerf.training.dataset.metadata_gpu.data(),
			mlp_out,
			counters.numsteps_counter_compacted.data(),
			ray_indices,
			rays_unnormalized,
			numsteps,
			PitchedPtr<const NerfCoordinate>((NerfCoordinate*)coords, 1, 0, extra_stride),
			m_max_level_rand_training,
			m_nerf.rgb_activation,
			m_nerf.training.snap_to_pixel_centers,
			sample_focal_plane_proportional_to_error ? m_nerf.training.error_map.cdf_x_cond_y.data() : nullptr,
			sample_focal_plane_proportional_to_error ? m_nerf.training.error_map.cdf_y.data() : nullptr,
			sample_image_proportional_to_error ? m_nerf.training.error_map.cdf_img.data() : nullptr,
			m_nerf.training.error_map.cdf_resolution,
			m_nerf.training.cam_exposure_gpu.data(),
			rgb_blur_radius_now(),
			neus_inv_s(),
			neus_cos_anneal_ratio(),
			m_nerf.training.projected_area,
			m_nerf.training.noise,
			bg_fg_state,
			bg_active_rays,
			bg_active_counter
		);

		if (!m_nerf.training.step_readback_pinned) {
			Testbed::Nerf::Training::StepReadback* raw_rb = nullptr;
			CUDA_CHECK_THROW(cudaHostAlloc((void**)&raw_rb, sizeof(Testbed::Nerf::Training::StepReadback), cudaHostAllocDefault));
			m_nerf.training.step_readback_pinned.reset(raw_rb);
		}
		auto* rb = m_nerf.training.step_readback_pinned.get();
		CUDA_CHECK_THROW(cudaMemcpyAsync(&rb->bg_active_rays, bg_active_counter, sizeof(uint32_t), cudaMemcpyDeviceToHost, stream));
		CUDA_CHECK_THROW(cudaStreamSynchronize(stream));
		const uint32_t n_bg_active_rays = rb->bg_active_rays;

		// Evaluate & backprop background ONLY for foreground-unoccluded rays in single-forward chunks,
		// freeing chunk activations before foreground training_step allocates its workspace.
		if (n_bg_active_rays > 0) {
			constexpr uint32_t MAX_BG_TRAIN_CHUNK = 1u << 19;
			const uint32_t max_chunk_rays = std::max(1u, MAX_BG_TRAIN_CHUNK / n_samples_bg);
			const uint32_t max_chunk_samples = next_multiple(std::min(n_bg_active_rays, max_chunk_rays) * n_samples_bg, BATCH_SIZE_GRANULARITY);

			GPUMemoryArena::Allocation bg_alloc;
			auto bg_scratch = allocate_workspace_and_distribute<float, float, network_precision_t, network_precision_t>(
				stream, &bg_alloc,
				max_chunk_samples * bg_floats_per_coord,
				max_chunk_samples,
				max_chunk_samples * bg_padded_output_width,
				max_chunk_samples * bg_padded_output_width
			);
			float* chunk_bg_coords = std::get<0>(bg_scratch);
			float* chunk_bg_dt = std::get<1>(bg_scratch);
			network_precision_t* chunk_bg_out = std::get<2>(bg_scratch);
			network_precision_t* chunk_bg_dloss = std::get<3>(bg_scratch);

			for (uint32_t ray_off = 0; ray_off < n_bg_active_rays; ray_off += max_chunk_rays) {
				const uint32_t chunk_rays = std::min(max_chunk_rays, n_bg_active_rays - ray_off);
				const uint32_t chunk_samples = next_multiple(chunk_rays * n_samples_bg, BATCH_SIZE_GRANULARITY);

				linear_kernel(
					generate_active_background_samples_nerf, 0, stream,
					chunk_rays + 1,
					chunk_rays,
					chunk_samples,
					counters.rays_per_batch,
					bg_active_rays + ray_off,
					rays_unnormalized,
					m_rng,
					n_samples_bg,
					m_aabb,
					n_rays_total,
					m_nerf.training.n_images_for_training,
					ray_indices,
					sample_image_proportional_to_error ? m_nerf.training.error_map.cdf_img.data() : nullptr,
					m_nerf.training.extra_dims_gpu.data(),
					bg_floats_per_coord - BACKGROUND_INPUT_DIMS,
					chunk_bg_coords,
					chunk_bg_dt
				);

				GPUMatrix<float> chunk_coords_mat(chunk_bg_coords, bg_floats_per_coord, chunk_samples);
				GPUMatrix<network_precision_t> chunk_out_mat(chunk_bg_out, bg_padded_output_width, chunk_samples);
				GPUMatrix<network_precision_t> chunk_dloss_mat(chunk_bg_dloss, bg_padded_output_width, chunk_samples);

				auto bg_ctx = m_background_network->forward(stream, chunk_coords_mat, &chunk_out_mat, false, false);

				linear_kernel(
					compute_bg_loss_chunk_kernel, 0, stream,
					chunk_rays + 1,
					chunk_rays,
					chunk_samples,
					counters.rays_per_batch,
					n_samples_bg,
					(int)bg_padded_output_width,
					LOSS_SCALE(),
					m_background_color.rgb(),
					m_color_space,
					m_nerf.training.linear_colors,
					m_nerf.training.loss_type,
					m_nerf.background_rgb_activation,
					m_nerf.background_density_activation,
					bg_active_rays + ray_off,
					bg_fg_state,
					chunk_bg_dt,
					chunk_bg_out,
					chunk_bg_dloss
				);

				m_background_network->backward(
					stream, *bg_ctx, chunk_coords_mat, chunk_out_mat, chunk_dloss_mat, nullptr, false,
					ray_off == 0 ? GradientMode::Overwrite : GradientMode::Accumulate
				);
			}
		} else {
			CUDA_CHECK_THROW(cudaMemsetAsync(
				m_background_network->gradients(), 0, sizeof(network_precision_t) * m_background_network->n_params(), stream
			));
		}

		linear_kernel(
			compute_fg_loss_after_bg_train_nerf,
			0,
			stream,
			counters.rays_per_batch,
			m_aabb,
			ray_counter,
			LOSS_SCALE(),
			padded_output_width,
			m_nerf.training.linear_colors,
			m_nerf.training.dataset.metadata_gpu.data(),
			mlp_out,
			rays_unnormalized,
			numsteps,
			bg_fg_state,
			PitchedPtr<const NerfCoordinate>((NerfCoordinate*)coords, 1, 0, extra_stride),
			PitchedPtr<NerfCoordinate>((NerfCoordinate*)coords_compacted, 1, 0, extra_stride),
			dloss_dmlp_out,
			m_nerf.training.loss_type,
			m_nerf.training.depth_loss_type,
			counters.loss.data(),
			m_max_level_rand_training,
			max_level_compacted,
			m_nerf.rgb_activation,
			accumulate_error ? m_nerf.training.error_map.data.data() : nullptr,
			m_nerf.training.error_map.resolution,
			include_sharpness_in_error ? m_nerf.training.dataset.sharpness_data.data() : nullptr,
			m_nerf.training.dataset.sharpness_resolution,
			m_nerf.training.sharpness_grid.data(),
			m_nerf.max_cascade,
			m_nerf.training.cam_exposure_gpu.data(),
			m_nerf.training.optimize_exposure ? m_nerf.training.cam_exposure_gradient_gpu.data() : nullptr,
			m_nerf.training.depth_supervision_lambda,
			neus_inv_s(),
			neus_cos_anneal_ratio(),
			m_nerf.training.projected_area,
			m_nerf.training.noise,
			m_nerf.training.eikonal_weight,
			curvature_weight_at_level(m_nerf.training.curvature_weight),
			fd_offset(),
			neus_inv_s() == std::exp(10.0f * m_nerf.training.variance_opt.variable()) ? m_nerf.training.variance_gradient_gpu.data() : nullptr
		);
	} else {
		linear_kernel(
			compute_loss_kernel_train_nerf,
			0,
			stream,
			counters.rays_per_batch,
			m_aabb,
			n_rays_total,
			m_rng,
			target_batch_size,
			ray_counter,
			LOSS_SCALE(),
			padded_output_width,
			m_envmap.view(),
			envmap_gradient,
			m_envmap.resolution,
			m_envmap.loss_type,
			m_background_color.rgb(),
			m_color_space,
			m_nerf.training.random_bg_color,
			m_nerf.training.linear_colors,
			m_nerf.training.n_images_for_training,
			m_nerf.training.dataset.metadata_gpu.data(),
			mlp_out,
			counters.numsteps_counter_compacted.data(),
			ray_indices,
			rays_unnormalized,
			numsteps,
			PitchedPtr<const NerfCoordinate>((NerfCoordinate*)coords, 1, 0, extra_stride),
			PitchedPtr<NerfCoordinate>((NerfCoordinate*)coords_compacted, 1, 0, extra_stride),
			dloss_dmlp_out,
			m_nerf.training.loss_type,
			m_nerf.training.depth_loss_type,
			counters.loss.data(),
			m_max_level_rand_training,
			max_level_compacted,
			m_nerf.rgb_activation,
			m_nerf.density_activation,
			m_nerf.training.snap_to_pixel_centers,
			accumulate_error ? m_nerf.training.error_map.data.data() : nullptr,
			sample_focal_plane_proportional_to_error ? m_nerf.training.error_map.cdf_x_cond_y.data() : nullptr,
			sample_focal_plane_proportional_to_error ? m_nerf.training.error_map.cdf_y.data() : nullptr,
			sample_image_proportional_to_error ? m_nerf.training.error_map.cdf_img.data() : nullptr,
			m_nerf.training.error_map.resolution,
			m_nerf.training.error_map.cdf_resolution,
			include_sharpness_in_error ? m_nerf.training.dataset.sharpness_data.data() : nullptr,
			m_nerf.training.dataset.sharpness_resolution,
			m_nerf.training.sharpness_grid.data(),
			m_nerf.density_grid.data(),
			m_nerf.density_grid_mean.data(),
			m_nerf.max_cascade,
			m_nerf.training.cam_exposure_gpu.data(),
			m_nerf.training.optimize_exposure ? m_nerf.training.cam_exposure_gradient_gpu.data() : nullptr,
			m_nerf.training.depth_supervision_lambda,
			rgb_blur_radius_now(),
			m_nerf.training.near_distance,
			neus_inv_s(),
			neus_cos_anneal_ratio(),
			m_nerf.training.projected_area,
			m_nerf.training.noise,
			m_nerf.training.eikonal_weight,
			curvature_weight_at_level(m_nerf.training.curvature_weight),
			fd_offset(),
			nullptr,
			nullptr,
			nullptr,
			0u,
			0,
			m_nerf.background_rgb_activation,
			m_nerf.background_density_activation,
			// no variance gradient while the floor binds
			neus_inv_s() == std::exp(10.0f * m_nerf.training.variance_opt.variable()) ? m_nerf.training.variance_gradient_gpu.data() : nullptr
		);
	}

	fill_rollover_and_rescale<network_precision_t><<<n_blocks_linear(target_batch_size * padded_output_width), N_THREADS_LINEAR, 0, stream>>>(
		target_batch_size, padded_output_width, counters.numsteps_counter_compacted.data(), dloss_dmlp_out
	);
	fill_rollover<float><<<n_blocks_linear(target_batch_size * floats_per_coord), N_THREADS_LINEAR, 0, stream>>>(
		target_batch_size, floats_per_coord, counters.numsteps_counter_compacted.data(), (float*)coords_compacted
	);
	fill_rollover<float><<<n_blocks_linear(target_batch_size), N_THREADS_LINEAR, 0, stream>>>(
		target_batch_size, 1, counters.numsteps_counter_compacted.data(), max_level_compacted
	);

	bool train_camera = m_nerf.training.optimize_extrinsics || m_nerf.training.optimize_distortion || m_nerf.training.optimize_focal_length;
	GPUMatrix<float> coords_gradient_matrix((float*)coords_gradient, floats_per_coord, target_batch_size);

	m_trainer->training_step(
		stream,
		compacted_coords_matrix,
		{},
		nullptr,
		false,
		train_camera ? &coords_gradient_matrix : nullptr,
		false,
		GradientMode::Overwrite,
		&gradient_matrix
	);

	if (train_camera) {
		// Compute camera gradients
		linear_kernel(
			compute_cam_gradient_train_nerf,
			0,
			stream,
			counters.rays_per_batch,
			n_rays_total,
			m_rng,
			m_aabb,
			ray_counter,
			m_nerf.training.transforms_gpu.data(),
			m_nerf.training.snap_to_pixel_centers,
			m_nerf.training.optimize_extrinsics ? m_nerf.training.cam_pos_gradient_gpu.data() : nullptr,
			m_nerf.training.optimize_extrinsics ? m_nerf.training.cam_rot_gradient_gpu.data() : nullptr,
			m_nerf.training.n_images_for_training,
			m_nerf.training.dataset.metadata_gpu.data(),
			ray_indices,
			rays_unnormalized,
			numsteps,
			PitchedPtr<NerfCoordinate>((NerfCoordinate*)coords_compacted, 1, 0, extra_stride),
			PitchedPtr<NerfCoordinate>((NerfCoordinate*)coords_gradient, 1, 0, extra_stride),
			m_nerf.training.optimize_distortion ? m_distortion.map->gradients() : nullptr,
			m_nerf.training.optimize_distortion ? m_distortion.map->gradient_weights() : nullptr,
			m_distortion.resolution,
			m_nerf.training.optimize_focal_length ? m_nerf.training.cam_focal_length_gradient_gpu.data() : nullptr,
			sample_focal_plane_proportional_to_error ? m_nerf.training.error_map.cdf_x_cond_y.data() : nullptr,
			sample_focal_plane_proportional_to_error ? m_nerf.training.error_map.cdf_y.data() : nullptr,
			sample_image_proportional_to_error ? m_nerf.training.error_map.cdf_img.data() : nullptr,
			m_nerf.training.error_map.cdf_resolution
		);
	}

	m_rng.advance();

	if (hg_enc) {
		hg_enc->set_max_level_gpu(nullptr);
	}
}


void Testbed::training_prep_nerf(uint32_t batch_size, cudaStream_t stream) {
	if (m_nerf.training.n_images_for_training == 0) {
		return;
	}

	if (m_nerf.training.freeze_density_grid && m_training_step > 0) {
		return;
	}

	float alpha = m_nerf.training.density_grid_decay;
	uint32_t n_cascades = m_nerf.max_cascade + 1;

	if (m_training_step < 256) {
		update_density_grid_nerf(alpha, NERF_GRID_N_CELLS() * n_cascades, 0, stream);
	} else {
		update_density_grid_nerf(alpha, NERF_GRID_N_CELLS() / 4 * n_cascades, NERF_GRID_N_CELLS() / 4 * n_cascades, stream);
	}
}

std::vector<float> Testbed::sdf_and_gradient_at(const std::vector<vec3>& positions) {
	const uint32_t n = (uint32_t)positions.size();
	const uint32_t n_padded = next_multiple(n, BATCH_SIZE_GRANULARITY);
	const uint32_t floats_per_coord = sizeof(NerfCoordinate) / sizeof(float) + m_nerf_network->n_extra_dims();
	const uint32_t extra_stride = m_nerf_network->n_extra_dims() * sizeof(float);
	const uint32_t padded_output_width = m_nerf_network->padded_output_width();

	std::vector<vec3> padded = positions;
	padded.resize(n_padded, positions.empty() ? vec3(0.0f) : positions.back());

	GPUMemory<vec3> pos_gpu(n_padded);
	pos_gpu.copy_from_host(padded);

	GPUMemory<float> coords(n_padded * floats_per_coord);
	GPUMemory<network_precision_t> mlp_out(n_padded * padded_output_width);

	GPUMatrix<float> positions_matrix((float*)coords.data(), floats_per_coord, n_padded);
	GPUMatrix<network_precision_t> output_matrix(mlp_out.data(), padded_output_width, n_padded);

	linear_kernel(
		generate_nerf_network_inputs_from_positions,
		0,
		m_stream.get(),
		n_padded,
		m_aabb,
		pos_gpu.data(),
		PitchedPtr<NerfCoordinate>((NerfCoordinate*)coords.data(), 1, 0, extra_stride),
		m_nerf.get_rendering_extra_dims(m_stream.get()),
		nullptr,
		false
	);

	m_nerf_network->inference_mixed_precision(m_stream.get(), positions_matrix, output_matrix);

	std::vector<network_precision_t> host(n_padded * padded_output_width);
	mlp_out.copy_to_host(host);
	CUDA_CHECK_THROW(cudaStreamSynchronize(m_stream.get()));

	std::vector<float> result(n * 5);
	for (uint32_t i = 0; i < n; ++i) {
		for (uint32_t d = 0; d < 4; ++d) {
			result[i * 5 + d] = (float)host[i * padded_output_width + 3 + d];
		}
		result[i * 5 + 4] = (float)host[i * padded_output_width + ANISOTROPY_ROW];
	}

	return result;
}

void Testbed::optimise_mesh_step(uint32_t n_steps) {
	uint32_t n_verts = (uint32_t)m_mesh.verts.size();
	if (!n_verts) {
		return;
	}

	const uint32_t padded_output_width = m_nerf_network->padded_density_output_width();
	const uint32_t floats_per_coord = sizeof(NerfCoordinate) / sizeof(float) + m_nerf_network->n_extra_dims();
	const uint32_t extra_stride = m_nerf_network->n_extra_dims() * sizeof(float);
	GPUMemory<float> coords(n_verts * floats_per_coord);
	GPUMemory<network_precision_t> mlp_out(n_verts * padded_output_width);

	GPUMatrix<float> positions_matrix((float*)coords.data(), floats_per_coord, n_verts);
	GPUMatrix<network_precision_t, RM> density_matrix(mlp_out.data(), padded_output_width, n_verts);

	const float* extra_dims_gpu = m_nerf.get_rendering_extra_dims(m_stream.get());

	for (uint32_t i = 0; i < n_steps; ++i) {
		linear_kernel(
			generate_nerf_network_inputs_from_positions,
			0,
			m_stream.get(),
			n_verts,
			m_aabb,
			m_mesh.verts.data(),
			PitchedPtr<NerfCoordinate>((NerfCoordinate*)coords.data(), 1, 0, extra_stride),
			extra_dims_gpu,
			nullptr,
			false
		);

		// For each optimizer step, we need the density at the given pos...
		m_nerf_network->density(m_stream.get(), positions_matrix, density_matrix);
		// ...as well as the input gradient w.r.t. density, which we will store in the nerf coords.
		m_nerf_network->input_gradient(m_stream.get(), 3, positions_matrix, positions_matrix);
		// and the 1ring centroid for laplacian smoothing
		compute_mesh_1ring(m_mesh.verts, m_mesh.indices, m_mesh.verts_smoothed, m_mesh.vert_normals);

		// With these, we can compute a gradient that points towards the threshold-crossing of density...
		compute_mesh_opt_gradients(
			m_mesh.thresh,
			m_mesh.verts,
			m_mesh.vert_normals,
			m_mesh.verts_smoothed,
			mlp_out.data(),
			floats_per_coord,
			(const float*)coords.data(),
			m_mesh.verts_gradient,
			m_mesh.smooth_amount,
			m_mesh.density_amount,
			m_mesh.inflate_amount
		);

		// ...that we can pass to the optimizer.
		m_mesh.verts_optimizer->step(
			m_stream.get(), 1.0f, (float*)m_mesh.verts.data(), (float*)m_mesh.verts.data(), (float*)m_mesh.verts_gradient.data()
		);
	}
}

void Testbed::compute_mesh_vertex_colors() {
	uint32_t n_verts = (uint32_t)m_mesh.verts.size();
	if (!n_verts) {
		return;
	}

	m_mesh.vert_colors.resize(n_verts);
	m_mesh.vert_colors.memset(0);

	if (m_testbed_mode == ETestbedMode::Nerf) {
		const float* extra_dims_gpu = m_nerf.get_rendering_extra_dims(m_stream.get());

		const uint32_t floats_per_coord = sizeof(NerfCoordinate) / sizeof(float) + m_nerf_network->n_extra_dims();
		const uint32_t extra_stride = m_nerf_network->n_extra_dims() * sizeof(float);
		GPUMemory<float> coords(n_verts * floats_per_coord);
		const uint32_t output_width = m_nerf_network->output_width();
		GPUMemory<float> mlp_out(n_verts * output_width);

		GPUMatrix<float> positions_matrix((float*)coords.data(), floats_per_coord, n_verts);
		GPUMatrix<float> color_matrix(mlp_out.data(), output_width, n_verts);
		linear_kernel(
			generate_nerf_network_inputs_from_positions,
			0,
			m_stream.get(),
			n_verts,
			m_aabb,
			m_mesh.verts.data(),
			PitchedPtr<NerfCoordinate>((NerfCoordinate*)coords.data(), 1, 0, extra_stride),
			extra_dims_gpu,
			m_mesh.vert_normals.data(),
			true
		);
		m_network->inference(m_stream.get(), positions_matrix, color_matrix);
		linear_kernel(
			extract_srgb_with_activation,
			0,
			m_stream.get(),
			n_verts * 3,
			3,
			output_width,
			mlp_out.data(),
			(float*)m_mesh.vert_colors.data(),
			m_nerf.rgb_activation,
			m_nerf.training.linear_colors
		);
	}
}

void Testbed::fill_density_on_grid(GPUMemory<float>& density, ivec3 res3d, const BoundingBox& aabb, const mat3& render_aabb_to_local, bool acquire_jit_guard) {
	const uint32_t n_elements = (res3d.x * res3d.y * res3d.z);
	density.enlarge(n_elements);

	const uint32_t batch_size = std::min(n_elements, 1u << 20);
	bool nerf_mode = m_testbed_mode == ETestbedMode::Nerf;

	const uint32_t padded_output_width = nerf_mode ? m_nerf_network->padded_density_output_width() : m_network->padded_output_width();

	GPUMemoryArena::Allocation alloc;
	auto scratch = allocate_workspace_and_distribute<NerfPosition, network_precision_t>(
		m_stream.get(), &alloc, batch_size, batch_size * padded_output_width
	);

	NerfPosition* positions = std::get<0>(scratch);
	network_precision_t* mlp_out = std::get<1>(scratch);

	BoundingBox unit_cube = BoundingBox{vec3(0.0f), vec3(1.0f)};

	// Hold a single JIT layout guard across all 1M chunks instead of converting weights on every chunk.
	ScopeGuard density_jit_guard;
	if (acquire_jit_guard && nerf_mode && m_nerf_network->can_jit_density()) {
		m_nerf_network->density_model()->set_jit_fusion(true);
		density_jit_guard = m_nerf_network->density_model()->jit_guard(m_stream.get(), true);
	}

	// Process 1m elements at a time so grid positions never require O(res^3) workspace.
	for (uint32_t offset = 0; offset < n_elements; offset += batch_size) {
		uint32_t local_batch_size = std::min(n_elements - offset, batch_size);

		linear_kernel(
			generate_grid_samples_nerf_uniform_range,
			0,
			m_stream.get(),
			local_batch_size,
			offset,
			res3d,
			aabb,
			render_aabb_to_local,
			nerf_mode ? m_aabb : unit_cube,
			positions
		);

		GPUMatrix<network_precision_t, RM> density_matrix(mlp_out, padded_output_width, local_batch_size);

		GPUMatrix<float> positions_matrix((float*)positions, sizeof(NerfPosition) / sizeof(float), local_batch_size);
		if (nerf_mode) {
			m_nerf_network->density(m_stream.get(), positions_matrix, density_matrix);
		} else {
			m_network->inference_mixed_precision(m_stream.get(), positions_matrix, density_matrix);
		}
		linear_kernel(
			grid_samples_half_to_float,
			0,
			m_stream.get(),
			local_batch_size,
			m_aabb,
			density.data() + offset,
			mlp_out,
			m_nerf.density_activation,
			positions,
			nerf_mode ? m_nerf.density_grid.data() : nullptr,
			m_nerf.max_cascade
		);
	}
}

GPUMemory<float> Testbed::get_density_on_grid(ivec3 res3d, const BoundingBox& aabb, const mat3& render_aabb_to_local) {
	GPUMemory<float> density((size_t)res3d.x * res3d.y * res3d.z);
	fill_density_on_grid(density, res3d, aabb, render_aabb_to_local, true);
	return density;
}

GPUMemory<vec4> Testbed::get_rgba_on_grid(ivec3 res3d, vec3 ray_dir, bool voxel_centers, float depth, bool sdf_as_alpha) {
	const uint32_t n_elements = (res3d.x * res3d.y * res3d.z);
	GPUMemory<vec4> rgba(n_elements);

	const float* extra_dims_gpu = m_nerf.get_rendering_extra_dims(m_stream.get());

	const uint32_t floats_per_coord = sizeof(NerfCoordinate) / sizeof(float) + m_nerf_network->n_extra_dims();
	const uint32_t extra_stride = m_nerf_network->n_extra_dims() * sizeof(float);

	GPUMemory<float> positions(n_elements * floats_per_coord);

	const uint32_t batch_size = std::min(n_elements, 1u << 20);

	// generate inputs
	const dim3 threads = {16, 8, 1};
	const dim3 blocks = {
		div_round_up((uint32_t)res3d.x, threads.x), div_round_up((uint32_t)res3d.y, threads.y), div_round_up((uint32_t)res3d.z, threads.z)
	};
	generate_grid_samples_nerf_uniform_dir<<<blocks, threads, 0, m_stream.get()>>>(
		res3d,
		m_nerf.density_grid_ema_step,
		m_render_aabb,
		m_render_aabb_to_local,
		m_aabb,
		ray_dir,
		PitchedPtr<NerfCoordinate>((NerfCoordinate*)positions.data(), 1, 0, extra_stride),
		extra_dims_gpu,
		voxel_centers
	);

	// Only process 1m elements at a time
	for (uint32_t offset = 0; offset < n_elements; offset += batch_size) {
		uint32_t local_batch_size = std::min(n_elements - offset, batch_size);

		// run network
		GPUMatrix<float> positions_matrix((float*)(positions.data() + offset * floats_per_coord), floats_per_coord, local_batch_size);
		GPUMatrix<float> network_output(m_nerf_network->output_width(), local_batch_size, m_stream.get());
		m_network->inference(m_stream.get(), positions_matrix, network_output);

		linear_kernel(
			compute_nerf_rgba_kernel,
			0,
			m_stream.get(),
			local_batch_size,
			network_output.data(),
			m_nerf_network->output_width(),
			rgba.data() + offset,
			m_nerf.rgb_activation,
			depth,
			neus_inv_s(),
			m_nerf.training.projected_area,
			m_nerf.training.noise,
			sdf_as_alpha
		);
	}
	return rgba;
}

int Testbed::marching_cubes(ivec3 res3d, const BoundingBox& aabb, const mat3& render_aabb_to_local, float thresh, bool geometry_only) {
	res3d.x = next_multiple((unsigned int)res3d.x, 16u);
	res3d.y = next_multiple((unsigned int)res3d.y, 16u);
	res3d.z = next_multiple((unsigned int)res3d.z, 16u);

	if (thresh == std::numeric_limits<float>::max()) {
		thresh = m_mesh.thresh;
	}

	GPUMemory<float> density = get_density_on_grid(res3d, aabb, render_aabb_to_local);
	marching_cubes_gpu(m_stream.get(), aabb, render_aabb_to_local, res3d, thresh, density, m_mesh.verts, m_mesh.indices, !geometry_only);

	if (geometry_only) {
		m_mesh.vert_normals = {};
		m_mesh.vert_colors = {};
		m_mesh.verts_smoothed = {};
		m_mesh.verts_gradient = {};
		m_mesh.trainable_verts = nullptr;
		m_mesh.verts_optimizer = nullptr;
		return (int)(m_mesh.indices.size() / 3);
	}

	uint32_t n_verts = (uint32_t)m_mesh.verts.size();
	m_mesh.verts_gradient.resize(n_verts);

	m_mesh.trainable_verts = std::make_shared<TrainableBuffer<3, 1, float>>(std::array<int, 1>{{(int)n_verts}});
	m_mesh.verts_gradient.copy_from_device(m_mesh.verts); // Make sure the vertices don't get destroyed in the initialization

	pcg32 rnd{m_seed};
	m_mesh.trainable_verts->initialize_params(rnd, (float*)m_mesh.verts.data());
	m_mesh.trainable_verts->set_params((float*)m_mesh.verts.data(), (float*)m_mesh.verts.data(), (float*)m_mesh.verts_gradient.data());
	m_mesh.verts.copy_from_device(m_mesh.verts_gradient);

	m_mesh.verts_optimizer.reset(
		create_optimizer<float>({
			{"otype",         "Adam"},
			{"learning_rate", 1e-4  },
			{"beta1",         0.9f  },
			{"beta2",         0.99f },
    })
	);

	m_mesh.verts_optimizer->allocate(m_mesh.trainable_verts);

	compute_mesh_1ring(m_mesh.verts, m_mesh.indices, m_mesh.verts_smoothed, m_mesh.vert_normals);
	compute_mesh_vertex_colors();

	return (int)(m_mesh.indices.size() / 3);
}

uint8_t* Testbed::Nerf::get_density_grid_bitfield_mip(uint32_t mip) { return density_grid_bitfield.data() + grid_mip_offset(mip) / 8; }

void Testbed::Nerf::reset_extra_dims() {
	uint32_t n_extra_dims = training.dataset.n_extra_dims();
	std::vector<float> extra_dims_cpu(
		n_extra_dims * (training.dataset.n_images + 1)
	); // n_images + 1: get_rendering_extra_dims builds a light-dir dataset's render dims in the last slot
	float* dst = extra_dims_cpu.data();
	for (uint32_t i = 0; i < training.dataset.n_images; ++i) {
		vec3 light_dir = warp_direction(normalize(training.dataset.metadata[i].light_dir));
		for (uint32_t j = 0; j < n_extra_dims; ++j) {
			if (training.dataset.has_light_dirs && j < 3) {
				dst[j] = light_dir[j];
			} else {
				dst[j] = (float)i;
			}
		}
		dst += n_extra_dims;
	}
	training.extra_dims_gpu.resize_and_copy_from_host(extra_dims_cpu);

	rendering_extra_dims.resize(training.dataset.n_extra_dims());
	CUDA_CHECK_THROW(
		cudaMemcpy(rendering_extra_dims.data(), training.extra_dims_gpu.data(), rendering_extra_dims.bytes(), cudaMemcpyDeviceToDevice)
	);
}

const float* Testbed::Nerf::get_rendering_extra_dims(cudaStream_t stream) const {
	CHECK_THROW(rendering_extra_dims.size() == training.dataset.n_extra_dims());

	if (training.dataset.n_extra_dims() == 0) {
		return nullptr;
	}

	const float* extra_dims_src = rendering_extra_dims_from_training_view >= 0 ?
		training.extra_dims_gpu.data() + rendering_extra_dims_from_training_view * training.dataset.n_extra_dims() :
		rendering_extra_dims.data();

	if (!training.dataset.has_light_dirs) {
		return extra_dims_src;
	}

	// the dataset has light directions, so we must construct a temporary buffer and fill it as requested.
	// we use an extra 'slot' that was pre-allocated for us at the end of the extra_dims array.
	size_t size = training.dataset.n_extra_dims() * sizeof(float);
	float* dims_gpu = training.extra_dims_gpu.data() + training.dataset.n_images * training.dataset.n_extra_dims();
	CUDA_CHECK_THROW(cudaMemcpyAsync(dims_gpu, extra_dims_src, size, cudaMemcpyDeviceToDevice, stream));
	vec3 light_dir = warp_direction(normalize(light_dir));
	CUDA_CHECK_THROW(cudaMemcpyAsync(dims_gpu, &light_dir, min(size, sizeof(vec3)), cudaMemcpyHostToDevice, stream));
	return dims_gpu;
}

int Testbed::Nerf::find_closest_training_view(mat4x3 pose) const {
	int bestimage = training.view;
	float bestscore = std::numeric_limits<float>::infinity();
	for (int i = 0; i < training.n_images_for_training; ++i) {
		float score = distance(training.transforms[i].start[3], pose[3]);
		score += 0.25f * distance(training.transforms[i].start[2], pose[2]);
		if (score < bestscore) {
			bestscore = score;
			bestimage = i;
		}
	}

	return bestimage;
}

void Testbed::Nerf::set_rendering_extra_dims_from_training_view(int trainview) {
	if (!training.dataset.n_extra_dims()) {
		throw std::runtime_error{"Dataset does not have extra dims."};
	}

	if (trainview < 0 || trainview >= training.dataset.n_images) {
		throw std::runtime_error{"Invalid training view."};
	}

	rendering_extra_dims_from_training_view = trainview;
}

void Testbed::Nerf::set_rendering_extra_dims(const std::vector<float>& vals) {
	CHECK_THROW(rendering_extra_dims.size() == training.dataset.n_extra_dims());

	if (vals.size() != training.dataset.n_extra_dims()) {
		throw std::runtime_error{
			fmt::format("Invalid number of extra dims. Got {} but must be {}.", vals.size(), training.dataset.n_extra_dims())
		};
	}

	rendering_extra_dims_from_training_view = -1;
	rendering_extra_dims.copy_from_host(vals);
}

std::vector<float> Testbed::Nerf::get_rendering_extra_dims_cpu() const {
	CHECK_THROW(rendering_extra_dims.size() == training.dataset.n_extra_dims());

	if (training.dataset.n_extra_dims() == 0) {
		return {};
	}

	std::vector<float> extra_dims_cpu(training.dataset.n_extra_dims());
	CUDA_CHECK_THROW(cudaMemcpy(extra_dims_cpu.data(), get_rendering_extra_dims(nullptr), rendering_extra_dims.bytes(), cudaMemcpyDeviceToHost)
	);

	return extra_dims_cpu;
}

} // namespace ngp
