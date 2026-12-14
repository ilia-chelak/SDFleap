/*
 * Copyright (c) 2021-2022, NVIDIA CORPORATION.  All rights reserved.
 *
 * NVIDIA CORPORATION and its licensors retain all intellectual property
 * and proprietary rights in and to this software, related documentation
 * and any modifications thereto.  Any use, reproduction, disclosure or
 * distribution of this software and related documentation without an express
 * license agreement from NVIDIA CORPORATION is strictly prohibited.
 */

/** @file   nerf_network.h
 *  @brief  A network that maps a 3D position to an SDF value and a geometry
 *          feature, and that feature plus the SDF gradient, view direction and
 *          position to color.
 */

#pragma once

#include <neural-graphics-primitives/common.h>

#include <tiny-cuda-nn/common.h>

#include <tiny-cuda-nn/encoding.h>
#include <tiny-cuda-nn/encodings/composite.h>
#include <tiny-cuda-nn/encodings/multi_level_interface.h>
#include <tiny-cuda-nn/gpu_matrix.h>
#include <tiny-cuda-nn/gpu_memory.h>
#include <tiny-cuda-nn/multi_stream.h>
#include <tiny-cuda-nn/network.h>

#include <tiny-cuda-nn/network_with_input_encoding.h>

#include <cooperative_groups.h>
#include <cooperative_groups/reduce.h>

namespace ngp {

// Tap t of sample i: t=0 is the sample itself, t=1..4 its tetrahedron neighbours at offset
// a * tetra_direction(t-1) (Neuralangelo's 4-tap scheme).
static constexpr uint32_t N_FD_TAPS = 5;

// A sample's taps are adjacent so that their large, opposite-signed gradients cancel early in
// tcnn's half-precision weight-gradient accumulators instead of overflowing them.
inline NGP_HOST_DEVICE uint32_t fd_column(uint32_t i, uint32_t t) {
	return N_FD_TAPS * i + t;
}
// Floors the normal's normalization: 1/|grad| is otherwise unbounded and overflows half precision.
static constexpr float MIN_GRAD_LEN = 1e-3f;

inline NGP_HOST_DEVICE vec3 tetra_direction(uint32_t j) {
	return {j == 0 || j == 3 ? 1.0f : -1.0f, j >= 2 ? 1.0f : -1.0f, j == 1 || j == 3 ? 1.0f : -1.0f};
}

// Output row 7 is a * Laplacian; the loss-gradient row 7 is dL/d(Laplacian) / a^2, the gradient
// w.r.t. the raw second difference. Both stay in half range, unlike dL/d(Laplacian) itself.
inline NGP_HOST_DEVICE float laplacian_from_output(float row7, float a) {
	return row7 / a;
}

inline NGP_HOST_DEVICE float laplacian_dloss_row(float dL_dlaplacian, float a) {
	return dL_dlaplacian / (a * a);
}

// Output row 8: raw density channel ANISOTROPY_CHANNEL at the sample, the per-point anisotropy feature.
static constexpr uint32_t ANISOTROPY_ROW = 8;
static constexpr uint32_t ANISOTROPY_CHANNEL = 15;

// Dir encoding input rows: direction, normal, position, then the pass-through extra dims or the latent.
static constexpr uint32_t DIR_ENCODING_EXTRA_ROW = 9;

struct MatrixStrides {
	uint32_t row, col;
};

template <typename M>
inline MatrixStrides strides_of(const M& mat) {
	return mat.layout() == tcnn::CM ? MatrixStrides{1u, mat.stride()} : MatrixStrides{mat.stride(), 1u};
}

static __global__ void expand_fd_taps(
	const uint32_t batch_size,
	const float* __restrict__ coords,
	const MatrixStrides coords_stride,
	const float a,
	float* __restrict__ taps
) {
	const uint32_t i = threadIdx.x + blockIdx.x * blockDim.x;
	if (i >= batch_size) return;

	const float* src = coords + i * coords_stride.col;
	const vec3 pos = {src[0], src[coords_stride.row], src[2 * coords_stride.row]};

	for (uint32_t t = 0; t < N_FD_TAPS; ++t) {
		const vec3 p = t == 0 ? pos : pos + a * tetra_direction(t - 1);
		float* dst = taps + fd_column(i, t) * 3;
		dst[0] = p.x; dst[1] = p.y; dst[2] = p.z;
	}
}

// fd[i] = (gradient, a * Laplacian) of sample i, from its centre and tap SDF values.
template <typename T>
__global__ void reduce_fd_taps(
	const uint32_t batch_size,
	const uint32_t n_geom_dims,
	const bool colour_reads_anisotropy,
	const uint32_t n_extra_dims,
	const uint32_t dir_offset,
	const float a,
	const T* __restrict__ sdf_out,
	const MatrixStrides sdf_stride,
	const float* __restrict__ coords,
	const MatrixStrides coords_stride,
	T* __restrict__ rgb_in,
	const MatrixStrides rgb_in_stride,
	float* __restrict__ dir_in,
	const MatrixStrides dir_in_stride,
	vec4* __restrict__ fd
) {
	const uint32_t i = threadIdx.x + blockIdx.x * blockDim.x;
	if (i >= batch_size) return;

	const T* centre = sdf_out + fd_column(i, 0) * sdf_stride.col;
	for (uint32_t d = 0; d < n_geom_dims; ++d) {
		rgb_in[i * rgb_in_stride.col + d * rgb_in_stride.row] = d == ANISOTROPY_CHANNEL && !colour_reads_anisotropy ? (T)0.0f : centre[d * sdf_stride.row];
	}

	vec3 g = vec3(0.0f);
	float second_difference = -2.0f * (float)centre[0];
	for (uint32_t j = 0; j < 4; ++j) {
		const float f = (float)sdf_out[fd_column(i, j + 1) * sdf_stride.col];
		g += f * tetra_direction(j);
		second_difference += 0.5f * f;
	}
	g /= 4.0f * a;
	fd[i] = {g.x, g.y, g.z, second_difference / a};

	const vec3 normal = g / fmaxf(length(g), MIN_GRAD_LEN);
	const float* src = coords + i * coords_stride.col;
	float* dst = dir_in + i * dir_in_stride.col;

	for (uint32_t d = 0; d < 3; ++d) {
		dst[d * dir_in_stride.row] = src[(dir_offset + d) * coords_stride.row];
		dst[(3 + d) * dir_in_stride.row] = normal[d];
		dst[(6 + d) * dir_in_stride.row] = src[d * coords_stride.row];
	}

	for (uint32_t d = 0; d < n_extra_dims; ++d) {
		dst[(DIR_ENCODING_EXTRA_ROW + d) * dir_in_stride.row] = src[(dir_offset + 3 + d) * coords_stride.row];
	}
}

// Runs after the color network, which writes over the same output rows.
template <typename T>
__global__ void write_sdf_and_fd(
	const uint32_t batch_size,
	const T* __restrict__ sdf_out,
	const MatrixStrides sdf_stride,
	const vec4* __restrict__ fd,
	T* __restrict__ output,
	const MatrixStrides output_stride
) {
	const uint32_t i = threadIdx.x + blockIdx.x * blockDim.x;
	if (i >= batch_size) return;

	T* out = output + i * output_stride.col;
	out[3 * output_stride.row] = sdf_out[fd_column(i, 0) * sdf_stride.col];
	out[ANISOTROPY_ROW * output_stride.row] = sdf_out[fd_column(i, 0) * sdf_stride.col + ANISOTROPY_CHANNEL * sdf_stride.row];
	for (uint32_t j = 0; j < 4; ++j) {
		out[(4 + j) * output_stride.row] = (T)fd[i][j];
	}
}

// Spreads the incoming loss gradient over the taps: the SDF value and geometry features go to the
// centre, dL/d(gradient) (including dL/d(normal) through the normalization) and dL/d(second
// difference) to the taps. Zeroes the non-SDF rows of taps 1..4 inline so dL_dsdf_out needs no memset.
template <typename T, typename N_T>
__global__ void scatter_fd_taps(
	const uint32_t batch_size,
	const uint32_t n_geom_dims,
	const bool colour_reads_anisotropy,
	const float a,
	const vec4* __restrict__ fd,
	const T* __restrict__ dL_doutput,
	const MatrixStrides dL_doutput_stride,
	const T* __restrict__ dL_drgb_in,
	const MatrixStrides dL_drgb_in_stride,
	const N_T* __restrict__ dL_dn_src,
	const MatrixStrides dL_dn_stride,
	const uint32_t dL_dn_row_offset,
	T* __restrict__ dL_dsdf_out,
	const MatrixStrides dL_dsdf_out_stride
) {
	const uint32_t i = threadIdx.x + blockIdx.x * blockDim.x;
	if (i >= batch_size) return;

	const T* dL_dout = dL_doutput + i * dL_doutput_stride.col;
	const float dL_dsecond_difference = (float)dL_dout[7 * dL_doutput_stride.row];

	T* dL_dcentre = dL_dsdf_out + fd_column(i, 0) * dL_dsdf_out_stride.col;
	for (uint32_t d = 0; d < n_geom_dims; ++d) {
		dL_dcentre[d * dL_dsdf_out_stride.row] = d == ANISOTROPY_CHANNEL && !colour_reads_anisotropy ? (T)0.0f : dL_drgb_in[i * dL_drgb_in_stride.col + d * dL_drgb_in_stride.row];
	}
	dL_dcentre[0] = (T)((float)dL_dcentre[0] + (float)dL_dout[3 * dL_doutput_stride.row] - 2.0f * dL_dsecond_difference);
	dL_dcentre[ANISOTROPY_CHANNEL * dL_dsdf_out_stride.row] = (T)((float)dL_dcentre[ANISOTROPY_CHANNEL * dL_dsdf_out_stride.row] + (float)dL_dout[ANISOTROPY_ROW * dL_doutput_stride.row]);

	vec3 dL_dgrad;
	for (uint32_t j = 0; j < 3; ++j) {
		dL_dgrad[j] = (float)dL_dout[(4 + j) * dL_doutput_stride.row];
	}

	if (dL_dn_src) {
		vec3 dL_dn;
		for (uint32_t j = 0; j < 3; ++j) {
			dL_dn[j] = (float)dL_dn_src[i * dL_dn_stride.col + (dL_dn_row_offset + j) * dL_dn_stride.row];
		}

		// Jacobian of g -> g/max(|g|, MIN_GRAD_LEN); the floor is a constant in the clamped branch.
		const vec3 g = fd[i].xyz();
		const float len = length(g);
		if (len > MIN_GRAD_LEN) {
			const vec3 n = g / len;
			dL_dgrad += (dL_dn - n * dot(n, dL_dn)) / len;
		} else {
			dL_dgrad += dL_dn / MIN_GRAD_LEN;
		}
	}

	dL_dgrad /= 4.0f * a;
	for (uint32_t j = 0; j < 4; ++j) {
		dL_dsdf_out[fd_column(i, j + 1) * dL_dsdf_out_stride.col] =
			(T)(dot(tetra_direction(j), dL_dgrad) + 0.5f * dL_dsecond_difference);
	}
}

static __global__ void accumulate_tap_position_gradients(
	const uint32_t batch_size,
	const float* __restrict__ dL_dtaps,
	const float* __restrict__ dL_ddir_in,
	const MatrixStrides dL_ddir_in_stride,
	const uint32_t n_extra_dims,
	const uint32_t dir_offset,
	float* __restrict__ dL_dinput,
	const MatrixStrides dL_dinput_stride
) {
	const uint32_t i = threadIdx.x + blockIdx.x * blockDim.x;
	if (i >= batch_size) return;

	vec3 dL_dpos = vec3(0.0f);
	for (uint32_t t = 0; t < N_FD_TAPS; ++t) {
		const float* src = dL_dtaps + fd_column(i, t) * 3;
		dL_dpos += vec3{src[0], src[1], src[2]};
	}

	const float* dir = dL_ddir_in + i * dL_ddir_in_stride.col;
	float* dst = dL_dinput + i * dL_dinput_stride.col;

	for (uint32_t d = 0; d < 3; ++d) {
		dst[d * dL_dinput_stride.row] = dL_dpos[d] + dir[(6 + d) * dL_ddir_in_stride.row];
		dst[(dir_offset + d) * dL_dinput_stride.row] = dir[d * dL_ddir_in_stride.row];
	}

	dst[3 * dL_dinput_stride.row] = 0.0f; // dt

	for (uint32_t d = 0; d < n_extra_dims; ++d) {
		dst[(dir_offset + 3 + d) * dL_dinput_stride.row] = dir[(DIR_ENCODING_EXTRA_ROW + d) * dL_ddir_in_stride.row];
	}
}

// The networks also run over padding columns that hold stale floats; the clamp keeps their
// lookups inside the table.
inline NGP_HOST_DEVICE uint32_t latent_image(float index, uint32_t n_images) {
	return min((uint32_t)index, n_images - 1);
}

// dst gets the latent of each sample's image from the table.
template <typename T, typename D>
__global__ void gather_latents(
	const uint32_t batch_size,
	const uint32_t n_latent,
	const uint32_t n_images,
	const T* __restrict__ table,
	const float* __restrict__ index,
	const MatrixStrides index_stride,
	D* __restrict__ dst,
	const MatrixStrides dst_stride
) {
	const uint32_t i = threadIdx.x + blockIdx.x * blockDim.x;
	if (i >= batch_size) return;

	const T* latent = table + latent_image(index[i * index_stride.col], n_images) * n_latent;
	for (uint32_t k = 0; k < n_latent; ++k) {
		dst[i * dst_stride.col + k * dst_stride.row] = (D)latent[k];
	}
}

// Neighbouring samples mostly share an image: each warp sums per image, then one atomic per image.
template <typename G>
__global__ void scatter_latent_gradients(
	const uint32_t batch_size,
	const uint32_t n_latent,
	const uint32_t n_images,
	const float* __restrict__ index,
	const MatrixStrides index_stride,
	const G* __restrict__ dL_dlatent,
	const MatrixStrides dL_dlatent_stride,
	float* __restrict__ dL_dtable
) {
	const uint32_t i = threadIdx.x + blockIdx.x * blockDim.x;
	if (i >= batch_size) return;

	const uint32_t image = latent_image(index[i * index_stride.col], n_images);
	const auto peers = cooperative_groups::labeled_partition(cooperative_groups::coalesced_threads(), image);
	float* dst = dL_dtable + image * n_latent;
	for (uint32_t k = 0; k < n_latent; ++k) {
		const float sum = cooperative_groups::reduce(peers, (float)dL_dlatent[i * dL_dlatent_stride.col + k * dL_dlatent_stride.row], cooperative_groups::plus<float>());
		if (peers.thread_rank() == 0) {
			atomicAdd(&dst[k], sum);
		}
	}
}

template <typename T>
__global__ void write_latent_gradients(const uint32_t n_elements, const float* __restrict__ dL_dtable, const bool accumulate, T* __restrict__ gradients) {
	const uint32_t i = threadIdx.x + blockIdx.x * blockDim.x;
	if (i >= n_elements) return;

	gradients[i] = (T)(accumulate ? (float)gradients[i] + dL_dtable[i] : dL_dtable[i]);
}

// Sums in float: many samples share an image, too many for half-precision atomics.
// dL_dlatent holds the latent's gradient at rows [latent_row, latent_row + n_latent).
template <typename T, typename G>
void backward_latents(
	cudaStream_t stream,
	const uint32_t n_latent,
	const uint32_t n_images,
	const GPUMatrixDynamic<float>& input,
	const uint32_t index_row,
	const GPUMatrixDynamic<G>& dL_dlatent,
	const uint32_t latent_row,
	const GradientMode mode,
	T* gradients
) {
	if (mode == GradientMode::Ignore) return;

	GPUMatrix<float> dL_dtable{n_latent, n_images, stream};
	CUDA_CHECK_THROW(cudaMemsetAsync(dL_dtable.data(), 0, dL_dtable.n_bytes(), stream));
	linear_kernel(scatter_latent_gradients<G>, 0, stream,
		input.n(), n_latent, n_images,
		input.data() + index_row * strides_of(input).row, strides_of(input),
		dL_dlatent.data() + latent_row * strides_of(dL_dlatent).row, strides_of(dL_dlatent),
		dL_dtable.data()
	);
	linear_kernel(write_latent_gradients<T>, 0, stream, n_latent * n_images, dL_dtable.data(), mode == GradientMode::Accumulate, gradients);
}

template <typename T>
__global__ void extract_rgb_and_zero_pad(
	const uint32_t batch_size,
	const uint32_t rgb_stride,
	const uint32_t output_stride,
	const T* __restrict__ rgbd,
	T* __restrict__ rgb
) {
	const uint32_t i = threadIdx.x + blockIdx.x * blockDim.x;
	if (i >= batch_size) return;

	const T* src = rgbd + (size_t)i * output_stride;
	T* dst = rgb + (size_t)i * rgb_stride;
	if (sizeof(T) == 2 && rgb_stride == 16 && (((uintptr_t)dst & 15u) == 0u)) {
		uint4 v0 = {0u, 0u, 0u, 0u};
		T* p = (T*)&v0;
		p[0] = src[0];
		p[1] = src[1];
		p[2] = src[2];
		((uint4*)dst)[0] = v0;
		((uint4*)dst)[1] = uint4{0u, 0u, 0u, 0u};
		return;
	}
	dst[0] = src[0];
	dst[1] = src[1];
	dst[2] = src[2];
	for (uint32_t d = 3; d < rgb_stride; ++d) {
		dst[d] = (T)0.0f;
	}
}

template <typename T>
class NerfNetwork : public Network<float, T> {
public:
	using json = nlohmann::json;

	// With n_latent_dims > 0, the single extra input dim is the sample's image index into an
	// n_latent_dims x n_images table of the network's params.
	NerfNetwork(uint32_t n_pos_dims, uint32_t n_dir_dims, uint32_t n_extra_dims, uint32_t dir_offset, uint32_t n_latent_dims, uint32_t n_images, const json& pos_encoding, const json& dir_encoding, const json& density_network, const json& rgb_network) : m_n_pos_dims{n_pos_dims}, m_n_dir_dims{n_dir_dims}, m_dir_offset{dir_offset}, m_n_extra_dims{n_extra_dims}, m_n_latent_dims{n_latent_dims}, m_n_images{n_images} {
		m_pos_encoding.reset(create_encoding<T>(n_pos_dims, pos_encoding, density_network.contains("otype") && (equals_case_insensitive(density_network["otype"], "FullyFusedMLP") || equals_case_insensitive(density_network["otype"], "MegakernelMLP")) ? 16u : 8u));
		m_grid = dynamic_cast<MultiLevelEncoding<T>*>(m_pos_encoding.get());
		if (!m_grid) {
			throw std::runtime_error{"NerfNetwork: the FD step follows the grid's c2f level, so the pos encoding must be a grid."};
		}
		const json grid = m_pos_encoding->hyperparams();
		m_grid_n_levels = grid["n_levels"];
		m_grid_base_resolution = grid["base_resolution"];
		m_grid_log2_per_level_scale = std::log2(grid["per_level_scale"].get<float>());

		uint32_t rgb_alignment = minimum_alignment(rgb_network);
		// With latents the one extra dim is the image index, which the dir encoding does not see.
		m_n_passthrough_dims = n_latent_dims ? 0 : n_extra_dims;
		m_dir_encoding.reset(create_encoding<T>(DIR_ENCODING_EXTRA_ROW + m_n_passthrough_dims + m_n_latent_dims, dir_encoding, rgb_alignment));

		json local_density_network_config = density_network;
		local_density_network_config["n_input_dims"] = m_pos_encoding->padded_output_width();
		if (!density_network.contains("n_output_dims")) {
			local_density_network_config["n_output_dims"] = 16;
		}
		m_density_network.reset(create_network<T>(local_density_network_config));

		m_rgb_network_input_width = next_multiple(m_dir_encoding->padded_output_width() + m_density_network->padded_output_width(), rgb_alignment);

		json local_rgb_network_config = rgb_network;
		local_rgb_network_config["n_input_dims"] = m_rgb_network_input_width;
		local_rgb_network_config["n_output_dims"] = 3;
		m_rgb_network.reset(create_network<T>(local_rgb_network_config));

		m_density_model = std::make_shared<NetworkWithInputEncoding<T>>(m_pos_encoding, m_density_network);

		// When dir_encoding passes rows 3.. (normal, pos, extra/latents) straight through a unit
		// Identity encoding, backward with dL_dinput == nullptr can read dL/dnormal (and dL/dlatent)
		// directly from dL_drgb_network_input without running SH backward over unused view dirs.
		if (auto* comp = dynamic_cast<CompositeEncoding<T>*>(m_dir_encoding.get())) {
			if (comp->n_nested() == 2 &&
				dir_encoding.value("reduction", "Concatenation") == "Concatenation" &&
				dir_encoding.contains("nested") && dir_encoding["nested"].is_array() && dir_encoding["nested"].size() == 2 &&
				!dir_encoding["nested"][0].contains("dims_to_encode_begin") &&
				!dir_encoding["nested"][1].contains("dims_to_encode_begin") &&
				comp->nested(0)->input_width() == 3 &&
				comp->nested(0)->n_params() == 0 &&
				comp->nested(1)->n_params() == 0
			) {
				const json id_hp = comp->nested(1)->hyperparams();
				if (id_hp.value("otype", "") == "Identity" &&
					id_hp.value("scale", 1.0f) == 1.0f &&
					id_hp.value("offset", 0.0f) == 0.0f
				) {
					m_can_bypass_dir_bwd = true;
					m_dir_normal_row_in_rgb_in = m_density_network->padded_output_width() + comp->nested(0)->output_width();
					m_dir_latent_row_in_rgb_in = m_dir_normal_row_in_rgb_in + (DIR_ENCODING_EXTRA_ROW - 3);
				}
			}
		}
	}

	virtual ~NerfNetwork() { }

	void set_geometry_frozen(bool frozen) {
		m_geometry_frozen = frozen;
	}

	bool geometry_frozen() const {
		return m_geometry_frozen;
	}

	bool can_jit_density() const {
		return m_grid->max_level() >= 1.0f && m_grid->max_level_gpu() == nullptr && tcnn::supports_jit_fusion();
	}

	// Read at every forward pass, so changes to the pointee apply without a reset.
	void set_fd_tap_cells_source(const float* tap_cells) {
		m_fd_tap_cells = tap_cells;
	}

	// Read at every pass, so changes to the pointee apply without a reset.
	void set_projected_area_source(const EProjectedArea* projected_area) {
		m_projected_area = projected_area;
	}

	bool colour_reads_anisotropy() const {
		return *m_projected_area != EProjectedArea::Mixture;
	}

	// Continuous index of the finest fully open grid level: level l is fully open once the
	// raised-cosine window reaches l + 1.
	float fd_level() const {
		return clamp((float)m_grid_n_levels * m_grid->max_level() - 1.0f, 0.0f, (float)m_grid_n_levels - 1.0f);
	}

	// tcnn's grid_scale, at a continuous level.
	float fd_cell(float level) const {
		return 1.0f / (exp2f(level * m_grid_log2_per_level_scale) * (float)m_grid_base_resolution - 1.0f);
	}

	// Per-axis tap offset a; the tap distance a * sqrt(3) is fd_tap_cells cells of fd_level().
	float fd_offset() const {
		if (!m_fd_tap_cells) {
			throw std::runtime_error{"NerfNetwork: set_fd_tap_cells_source was not called."};
		}
		return *m_fd_tap_cells * fd_cell(fd_level()) / std::sqrt(3.0f);
	}

	void inference_mixed_precision_impl(cudaStream_t stream, const GPUMatrixDynamic<float>& input, GPUMatrixDynamic<T>& output, bool use_inference_params = true) override {
		uint32_t batch_size = input.n();
		// Chunk large inference batches so the 5x FD-tap workspace never bloats the persistent arena.
		constexpr uint32_t MAX_INFERENCE_CHUNK = 1u << 18;
		const bool use_jit_density = can_jit_density();
		ScopeGuard density_jit_guard;
		if (use_jit_density) {
			m_density_model->set_jit_fusion(true);
			density_jit_guard = m_density_model->jit_guard(stream, use_inference_params);
		}
		if (batch_size > MAX_INFERENCE_CHUNK && input.layout() == tcnn::CM && output.layout() == tcnn::CM) {
			for (uint32_t offset = 0; offset < batch_size; offset += MAX_INFERENCE_CHUNK) {
				uint32_t chunk = std::min(MAX_INFERENCE_CHUNK, batch_size - offset);
				auto in_slice = input.slice_cols(offset, chunk);
				auto out_slice = output.slice_cols(offset, chunk);
				inference_mixed_precision_chunk(stream, in_slice, out_slice, use_inference_params, use_jit_density);
			}
			return;
		}
		inference_mixed_precision_chunk(stream, input, output, use_inference_params, use_jit_density);
	}

	void inference_mixed_precision_chunk(cudaStream_t stream, const GPUMatrixDynamic<float>& input, GPUMatrixDynamic<T>& output, bool use_inference_params, bool use_jit_density) {
		uint32_t batch_size = input.n();
		uint32_t n_taps = batch_size * N_FD_TAPS;
		const float a = fd_offset();

		GPUMatrix<float> taps{3, n_taps, stream};
		GPUMatrixDynamic<T> sdf_network_output{m_density_network->padded_output_width(), n_taps, stream, m_dir_encoding->preferred_output_layout()};
		GPUMatrixDynamic<T> rgb_network_input{m_rgb_network_input_width, batch_size, stream, m_dir_encoding->preferred_output_layout()};
		GPUMatrix<float> dir_encoding_input{m_dir_encoding->input_width(), batch_size, stream};
		GPUMatrix<float> fd{4, batch_size, stream};

		linear_kernel(expand_fd_taps, 0, stream, batch_size, input.data(), strides_of(input), a, taps.data());

		if (use_jit_density) {
			m_density_model->inference_mixed_precision(stream, taps, sdf_network_output, use_inference_params);
		} else {
			GPUMatrixDynamic<T> sdf_network_input{m_pos_encoding->padded_output_width(), n_taps, stream, m_pos_encoding->preferred_output_layout()};
			m_pos_encoding->inference_mixed_precision(stream, taps, sdf_network_input, use_inference_params);
			m_density_network->inference_mixed_precision(stream, sdf_network_input, sdf_network_output, use_inference_params);
		}

		linear_kernel(reduce_fd_taps<T>, 0, stream,
			batch_size, m_density_network->padded_output_width(), colour_reads_anisotropy(), m_n_passthrough_dims, m_dir_offset, a,
			sdf_network_output.data(), strides_of(sdf_network_output),
			input.data(), strides_of(input),
			rgb_network_input.data(), strides_of(rgb_network_input),
			dir_encoding_input.data(), strides_of(dir_encoding_input),
			(vec4*)fd.data()
		);
		gather_latents(stream, input, dir_encoding_input, use_inference_params);

		auto dir_out = rgb_network_input.slice_rows(m_density_network->padded_output_width(), m_dir_encoding->padded_output_width());
		m_dir_encoding->inference_mixed_precision(stream, dir_encoding_input, dir_out, use_inference_params);

		GPUMatrixDynamic<T> rgb_network_output{output.data(), m_rgb_network->padded_output_width(), batch_size, output.layout()};
		m_rgb_network->inference_mixed_precision(stream, rgb_network_input, rgb_network_output, use_inference_params);

		linear_kernel(write_sdf_and_fd<T>, 0, stream,
			batch_size,
			sdf_network_output.data(), strides_of(sdf_network_output),
			(const vec4*)fd.data(),
			output.data(), strides_of(output)
		);
	}

	uint32_t padded_density_output_width() const {
		return m_density_network->padded_output_width();
	}

	std::unique_ptr<Context> forward_impl(cudaStream_t stream, const GPUMatrixDynamic<float>& input, GPUMatrixDynamic<T>* output = nullptr, bool use_inference_params = false, bool prepare_input_gradients = false) override {
		uint32_t batch_size = input.n();
		uint32_t n_taps = batch_size * N_FD_TAPS;

		auto forward = std::make_unique<ForwardContext>();
		forward->a = fd_offset();
		const bool freeze_geom = m_geometry_frozen && !prepare_input_gradients;

		forward->rgb_network_input = GPUMatrixDynamic<T>{m_rgb_network_input_width, batch_size, stream, m_dir_encoding->preferred_output_layout()};

		if (freeze_geom) {
			GPUMatrix<float> taps{3, n_taps, stream};
			GPUMatrixDynamic<T> sdf_out{m_density_network->padded_output_width(), n_taps, stream, m_dir_encoding->preferred_output_layout()};
			GPUMatrix<float> dir_in{m_dir_encoding->input_width(), batch_size, stream};
			GPUMatrix<float> fd{4, batch_size, stream};

			linear_kernel(expand_fd_taps, 0, stream, batch_size, input.data(), strides_of(input), forward->a, taps.data());
			if (can_jit_density()) {
				m_density_model->set_jit_fusion(true);
				m_density_model->inference_mixed_precision(stream, taps, sdf_out, use_inference_params);
			} else {
				GPUMatrixDynamic<T> sdf_in{m_pos_encoding->padded_output_width(), n_taps, stream, m_pos_encoding->preferred_output_layout()};
				m_pos_encoding->inference_mixed_precision(stream, taps, sdf_in, use_inference_params);
				m_density_network->inference_mixed_precision(stream, sdf_in, sdf_out, use_inference_params);
			}

			linear_kernel(reduce_fd_taps<T>, 0, stream,
				batch_size, m_density_network->padded_output_width(), colour_reads_anisotropy(), m_n_passthrough_dims, m_dir_offset, forward->a,
				sdf_out.data(), strides_of(sdf_out),
				input.data(), strides_of(input),
				forward->rgb_network_input.data(), strides_of(forward->rgb_network_input),
				dir_in.data(), strides_of(dir_in),
				(vec4*)fd.data()
			);
			gather_latents(stream, input, dir_in, use_inference_params);

			auto dir_out = forward->rgb_network_input.slice_rows(m_density_network->padded_output_width(), m_dir_encoding->padded_output_width());
			m_dir_encoding->inference_mixed_precision(stream, dir_in, dir_out, use_inference_params);

			if (output) {
				forward->rgb_network_output = GPUMatrixDynamic<T>{output->data(), m_rgb_network->padded_output_width(), batch_size, output->layout()};
			}
			forward->rgb_network_ctx = m_rgb_network->forward(stream, forward->rgb_network_input, output ? &forward->rgb_network_output : nullptr, use_inference_params, false);

			if (output) {
				linear_kernel(write_sdf_and_fd<T>, 0, stream,
					batch_size,
					sdf_out.data(), strides_of(sdf_out),
					(const vec4*)fd.data(),
					output->data(), strides_of(*output)
				);
			}
			return forward;
		}

		forward->taps = GPUMatrix<float>{3, n_taps, stream};
		forward->density_network_input = GPUMatrixDynamic<T>{m_pos_encoding->padded_output_width(), n_taps, stream, m_pos_encoding->preferred_output_layout()};
		forward->density_network_output = GPUMatrixDynamic<T>{m_density_network->padded_output_width(), n_taps, stream, m_dir_encoding->preferred_output_layout()};
		forward->dir_encoding_input = GPUMatrix<float>{m_dir_encoding->input_width(), batch_size, stream};
		forward->fd = GPUMatrix<float>{4, batch_size, stream};

		linear_kernel(expand_fd_taps, 0, stream, batch_size, input.data(), strides_of(input), forward->a, forward->taps.data());

		forward->pos_encoding_ctx = m_pos_encoding->forward(stream, forward->taps, &forward->density_network_input, use_inference_params, prepare_input_gradients);
		forward->density_network_ctx = m_density_network->forward(stream, forward->density_network_input, &forward->density_network_output, use_inference_params, true);

		linear_kernel(reduce_fd_taps<T>, 0, stream,
			batch_size, m_density_network->padded_output_width(), colour_reads_anisotropy(), m_n_passthrough_dims, m_dir_offset, forward->a,
			forward->density_network_output.data(), strides_of(forward->density_network_output),
			input.data(), strides_of(input),
			forward->rgb_network_input.data(), strides_of(forward->rgb_network_input),
			forward->dir_encoding_input.data(), strides_of(forward->dir_encoding_input),
			(vec4*)forward->fd.data()
		);
		gather_latents(stream, input, forward->dir_encoding_input, use_inference_params);

		auto dir_out = forward->rgb_network_input.slice_rows(m_density_network->padded_output_width(), m_dir_encoding->padded_output_width());
		forward->dir_encoding_ctx = m_dir_encoding->forward(stream, forward->dir_encoding_input, &dir_out, use_inference_params, prepare_input_gradients || !m_can_bypass_dir_bwd);

		if (output) {
			forward->rgb_network_output = GPUMatrixDynamic<T>{output->data(), m_rgb_network->padded_output_width(), batch_size, output->layout()};
		}

		forward->rgb_network_ctx = m_rgb_network->forward(stream, forward->rgb_network_input, output ? &forward->rgb_network_output : nullptr, use_inference_params, true);

		if (output) {
			linear_kernel(write_sdf_and_fd<T>, 0, stream,
				batch_size,
				forward->density_network_output.data(), strides_of(forward->density_network_output),
				(const vec4*)forward->fd.data(),
				output->data(), strides_of(*output)
			);
		}

		return forward;
	}

	void backward_impl(
		cudaStream_t stream,
		const Context& ctx,
		const GPUMatrixDynamic<float>& input,
		const GPUMatrixDynamic<T>& output,
		const GPUMatrixDynamic<T>& dL_doutput,
		GPUMatrixDynamic<float>* dL_dinput = nullptr,
		bool use_inference_params = false,
		GradientMode param_gradients_mode = GradientMode::Overwrite
	) override {
		const auto& forward = dynamic_cast<const ForwardContext&>(ctx);

		uint32_t batch_size = input.n();
		uint32_t n_taps = batch_size * N_FD_TAPS;

		GPUMatrix<T> dL_drgb{m_rgb_network->padded_output_width(), batch_size, stream};
		linear_kernel(extract_rgb_and_zero_pad<T>, 0, stream,
			batch_size, dL_drgb.m(), dL_doutput.m(), dL_doutput.data(), dL_drgb.data()
		);

		const GPUMatrixDynamic<T> rgb_network_output{(T*)output.data(), m_rgb_network->padded_output_width(), batch_size, output.layout()};
		if (!forward.density_network_ctx && !dL_dinput) {
			m_rgb_network->backward(stream, *forward.rgb_network_ctx, forward.rgb_network_input, rgb_network_output, dL_drgb, nullptr, use_inference_params, param_gradients_mode);
			return;
		}

		GPUMatrixDynamic<T> dL_drgb_network_input{m_rgb_network_input_width, batch_size, stream, m_dir_encoding->preferred_output_layout()};
		m_rgb_network->backward(stream, *forward.rgb_network_ctx, forward.rgb_network_input, rgb_network_output, dL_drgb, &dL_drgb_network_input, use_inference_params, param_gradients_mode);

		GPUMatrixDynamic<T> dL_ddensity_network_output{m_density_network->padded_output_width(), n_taps, stream, m_dir_encoding->preferred_output_layout()};
		if (dL_ddensity_network_output.layout() == tcnn::RM) {
			// Row 0 is completely overwritten for all 5 taps by scatter_fd_taps; only zero rows 1..m-1.
			CUDA_CHECK_THROW(cudaMemsetAsync(
				dL_ddensity_network_output.data() + n_taps,
				0,
				(size_t)(m_density_network->padded_output_width() - 1) * n_taps * sizeof(T),
				stream
			));
		} else {
			CUDA_CHECK_THROW(cudaMemsetAsync(dL_ddensity_network_output.data(), 0, dL_ddensity_network_output.n_bytes(), stream));
		}
		GPUMatrix<float> dL_ddir_encoding_input;
		if (!dL_dinput && m_can_bypass_dir_bwd) {
			if (m_n_latent_dims) {
				backward_latents(stream, m_n_latent_dims, m_n_images, input, m_dir_offset + m_n_dir_dims, dL_drgb_network_input, m_dir_latent_row_in_rgb_in, param_gradients_mode, m_latent_gradients);
			}
			linear_kernel(scatter_fd_taps<T, T>, 0, stream,
				batch_size, m_density_network->padded_output_width(), colour_reads_anisotropy(), forward.a,
				(const vec4*)forward.fd.data(),
				dL_doutput.data(), strides_of(dL_doutput),
				dL_drgb_network_input.data(), strides_of(dL_drgb_network_input),
				dL_drgb_network_input.data(), strides_of(dL_drgb_network_input),
				m_dir_normal_row_in_rgb_in,
				dL_ddensity_network_output.data(), strides_of(dL_ddensity_network_output)
			);
		} else {
			GPUMatrixDynamic<T> dL_ddir_encoding_output = dL_drgb_network_input.slice_rows(m_density_network->padded_output_width(), m_dir_encoding->padded_output_width());
			dL_ddir_encoding_input = GPUMatrix<float>{m_dir_encoding->input_width(), batch_size, stream};
			auto dir_out = forward.rgb_network_input.slice_rows(m_density_network->padded_output_width(), m_dir_encoding->padded_output_width());
			m_dir_encoding->backward(
				stream,
				*forward.dir_encoding_ctx,
				forward.dir_encoding_input,
				dir_out,
				dL_ddir_encoding_output,
				&dL_ddir_encoding_input,
				use_inference_params,
				param_gradients_mode
			);
			if (m_n_latent_dims) {
				backward_latents(stream, m_n_latent_dims, m_n_images, input, m_dir_offset + m_n_dir_dims, dL_ddir_encoding_input, DIR_ENCODING_EXTRA_ROW, param_gradients_mode, m_latent_gradients);
			}

			linear_kernel(scatter_fd_taps<T, float>, 0, stream,
				batch_size, m_density_network->padded_output_width(), colour_reads_anisotropy(), forward.a,
				(const vec4*)forward.fd.data(),
				dL_doutput.data(), strides_of(dL_doutput),
				dL_drgb_network_input.data(), strides_of(dL_drgb_network_input),
				dL_ddir_encoding_input.data(), strides_of(dL_ddir_encoding_input),
				3u,
				dL_ddensity_network_output.data(), strides_of(dL_ddensity_network_output)
			);
		}

		GPUMatrixDynamic<T> dL_ddensity_network_input{m_pos_encoding->padded_output_width(), n_taps, stream, m_pos_encoding->preferred_output_layout()};
		m_density_network->backward(stream, *forward.density_network_ctx, forward.density_network_input, forward.density_network_output, dL_ddensity_network_output, &dL_ddensity_network_input, use_inference_params, param_gradients_mode);

		GPUMatrix<float> dL_dtaps;
		if (dL_dinput) {
			dL_dtaps = GPUMatrix<float>{3, n_taps, stream};
		}
		m_pos_encoding->backward(
			stream,
			*forward.pos_encoding_ctx,
			forward.taps,
			forward.density_network_input,
			dL_ddensity_network_input,
			dL_dinput ? &dL_dtaps : nullptr,
			use_inference_params,
			param_gradients_mode
		);

		if (dL_dinput) {
			linear_kernel(accumulate_tap_position_gradients, 0, stream,
				batch_size,
				dL_dtaps.data(),
				dL_ddir_encoding_input.data(), strides_of(dL_ddir_encoding_input),
				m_n_passthrough_dims, m_dir_offset,
				dL_dinput->data(), strides_of(*dL_dinput)
			);
		}
	}

	void density(cudaStream_t stream, const GPUMatrixDynamic<float>& input, GPUMatrixDynamic<T>& output, bool use_inference_params = true, bool allow_jit = true) {
		if (input.layout() != CM) {
			throw std::runtime_error("NerfNetwork::density input must be in column major format.");
		}

		m_density_model->set_jit_fusion(allow_jit && can_jit_density());
		m_density_model->inference_mixed_precision(stream, input.slice_rows(0, m_pos_encoding->input_width()), output, use_inference_params);
	}

	void set_params_impl(T* params, T* inference_params, T* gradients) override {
		m_density_model->set_params(params, inference_params, gradients);

		size_t offset = 0;
		m_density_network->set_params(params + offset, inference_params + offset, gradients + offset);
		offset += m_density_network->n_params();

		m_rgb_network->set_params(params + offset, inference_params + offset, gradients + offset);
		offset += m_rgb_network->n_params();

		m_pos_encoding->set_params(params + offset, inference_params + offset, gradients + offset);
		offset += m_pos_encoding->n_params();

		m_dir_encoding->set_params(params + offset, inference_params + offset, gradients + offset);
		offset += m_dir_encoding->n_params();

		m_latents = params + offset;
		m_latents_inference = inference_params + offset;
		m_latent_gradients = gradients + offset;
	}

	void initialize_params(pcg32& rnd, float* params_full_precision, float scale = 1) override {
		m_density_network->initialize_params(rnd, params_full_precision, scale);

		// Zero output layer: raw SDF output is a uniform 0 at init, not an arbitrary value from random init.
		auto last_layer = m_density_network->layer_sizes().back();
		size_t last_layer_n_params = (size_t)last_layer.first * last_layer.second;
		CUDA_CHECK_THROW(cudaMemset(
			params_full_precision + m_density_network->n_params() - last_layer_n_params,
			0,
			last_layer_n_params * sizeof(float)
		));

		params_full_precision += m_density_network->n_params();

		m_rgb_network->initialize_params(rnd, params_full_precision, scale);
		params_full_precision += m_rgb_network->n_params();

		m_pos_encoding->initialize_params(rnd, params_full_precision, scale);
		params_full_precision += m_pos_encoding->n_params();

		m_dir_encoding->initialize_params(rnd, params_full_precision, scale);
		params_full_precision += m_dir_encoding->n_params();

		CUDA_CHECK_THROW(cudaMemset(params_full_precision, 0, (size_t)m_n_latent_dims * m_n_images * sizeof(float)));
	}

	size_t n_params() const override {
		return m_pos_encoding->n_params() + m_density_network->n_params() + m_dir_encoding->n_params() + m_rgb_network->n_params() + (size_t)m_n_latent_dims * m_n_images;
	}

	uint32_t padded_output_width() const override {
		return std::max(m_rgb_network->padded_output_width(), output_width());
	}

	uint32_t input_width() const override {
		return m_dir_offset + m_n_dir_dims + m_n_extra_dims;
	}

	uint32_t output_width() const override {
		return 9;
	}

	uint32_t n_extra_dims() const {
		return m_n_extra_dims;
	}

	uint32_t required_input_alignment() const override {
		return 1;
	}

	std::vector<std::pair<uint32_t, uint32_t>> layer_sizes() const override {
		auto layers = m_density_network->layer_sizes();
		auto rgb_layers = m_rgb_network->layer_sizes();
		layers.insert(layers.end(), rgb_layers.begin(), rgb_layers.end());
		return layers;
	}

	uint32_t width(uint32_t layer) const override {
		if (layer == 0) {
			return m_pos_encoding->padded_output_width();
		} else if (layer < m_density_network->num_forward_activations() + 1) {
			return m_density_network->width(layer - 1);
		} else if (layer == m_density_network->num_forward_activations() + 1) {
			return m_rgb_network_input_width;
		} else {
			return m_rgb_network->width(layer - 2 - m_density_network->num_forward_activations());
		}
	}

	uint32_t num_forward_activations() const override {
		return m_density_network->num_forward_activations() + m_rgb_network->num_forward_activations() + 2;
	}

	std::pair<const T*, MatrixLayout> forward_activations(const Context& ctx, uint32_t layer) const override {
		const auto& forward = dynamic_cast<const ForwardContext&>(ctx);
		if (layer == 0) {
			return {forward.density_network_input.data(), m_pos_encoding->preferred_output_layout()};
		} else if (layer < m_density_network->num_forward_activations() + 1) {
			return m_density_network->forward_activations(*forward.density_network_ctx, layer - 1);
		} else if (layer == m_density_network->num_forward_activations() + 1) {
			return {forward.rgb_network_input.data(), m_dir_encoding->preferred_output_layout()};
		} else {
			return m_rgb_network->forward_activations(*forward.rgb_network_ctx, layer - 2 - m_density_network->num_forward_activations());
		}
	}

	const std::shared_ptr<Encoding<T>>& pos_encoding() const {
		return m_pos_encoding;
	}

	const std::shared_ptr<Encoding<T>>& dir_encoding() const {
		return m_dir_encoding;
	}

	const std::shared_ptr<Network<T>>& density_network() const {
		return m_density_network;
	}

	const std::shared_ptr<NetworkWithInputEncoding<T>>& density_model() const {
		return m_density_model;
	}

	const std::shared_ptr<Network<T>>& rgb_network() const {
		return m_rgb_network;
	}

	json hyperparams() const override {
		json density_network_hyperparams = m_density_network->hyperparams();
		density_network_hyperparams["n_output_dims"] = m_density_network->padded_output_width();
		return {
			{"otype", "NerfNetwork"},
			{"pos_encoding", m_pos_encoding->hyperparams()},
			{"dir_encoding", m_dir_encoding->hyperparams()},
			{"density_network", density_network_hyperparams},
			{"rgb_network", m_rgb_network->hyperparams()},
		};
	}

private:
	void gather_latents(cudaStream_t stream, const GPUMatrixDynamic<float>& input, GPUMatrix<float>& dir_encoding_input, bool use_inference_params) const {
		if (!m_n_latent_dims) return;
		linear_kernel(ngp::gather_latents<T, float>, 0, stream,
			input.n(), m_n_latent_dims, m_n_images, use_inference_params ? m_latents_inference : m_latents,
			input.data() + (m_dir_offset + m_n_dir_dims) * strides_of(input).row, strides_of(input),
			dir_encoding_input.data() + DIR_ENCODING_EXTRA_ROW * strides_of(dir_encoding_input).row, strides_of(dir_encoding_input)
		);
	}

	std::shared_ptr<Encoding<T>> m_pos_encoding;
	std::shared_ptr<Network<T>> m_density_network;
	std::shared_ptr<Encoding<T>> m_dir_encoding;
	std::shared_ptr<Network<T>> m_rgb_network;
	std::shared_ptr<NetworkWithInputEncoding<T>> m_density_model;
	MultiLevelEncoding<T>* m_grid;
	uint32_t m_grid_n_levels;
	uint32_t m_grid_base_resolution;
	float m_grid_log2_per_level_scale;
	const float* m_fd_tap_cells = nullptr;
	const EProjectedArea* m_projected_area = nullptr;

	uint32_t m_rgb_network_input_width;
	uint32_t m_n_pos_dims;
	uint32_t m_n_dir_dims;
	uint32_t m_n_extra_dims;
	uint32_t m_n_passthrough_dims;
	uint32_t m_dir_offset;
	uint32_t m_n_latent_dims;
	uint32_t m_n_images;
	bool m_geometry_frozen = false;
	bool m_can_bypass_dir_bwd = false;
	uint32_t m_dir_normal_row_in_rgb_in = 0;
	uint32_t m_dir_latent_row_in_rgb_in = 0;
	T* m_latents = nullptr;
	T* m_latents_inference = nullptr;
	T* m_latent_gradients = nullptr;

	struct ForwardContext : public Context {
		float a;
		GPUMatrix<float> taps;
		GPUMatrixDynamic<T> density_network_input;
		GPUMatrixDynamic<T> density_network_output;
		GPUMatrix<float> dir_encoding_input;
		GPUMatrixDynamic<T> rgb_network_input;
		GPUMatrixDynamic<T> rgb_network_output;
		GPUMatrix<float> fd;

		std::unique_ptr<Context> pos_encoding_ctx;
		std::unique_ptr<Context> density_network_ctx;
		std::unique_ptr<Context> dir_encoding_ctx;
		std::unique_ptr<Context> rgb_network_ctx;
	};
};

}
