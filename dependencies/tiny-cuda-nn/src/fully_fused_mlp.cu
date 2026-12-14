/*
 * Copyright (c) 2020-2025, NVIDIA CORPORATION.  All rights reserved.
 *
 * Redistribution and use in source and binary forms, with or without modification, are permitted
 * provided that the following conditions are met:
 *     * Redistributions of source code must retain the above copyright notice, this list of
 *       conditions and the following disclaimer.
 *     * Redistributions in binary form must reproduce the above copyright notice, this list of
 *       conditions and the following disclaimer in the documentation and/or other materials
 *       provided with the distribution.
 *     * Neither the name of the NVIDIA CORPORATION nor the names of its contributors may be used
 *       to endorse or promote products derived from this software without specific prior written
 *       permission.
 *
 * THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS" AND ANY EXPRESS OR
 * IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE IMPLIED WARRANTIES OF MERCHANTABILITY AND
 * FITNESS FOR A PARTICULAR PURPOSE ARE DISCLAIMED. IN NO EVENT SHALL NVIDIA CORPORATION BE LIABLE
 * FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL DAMAGES (INCLUDING,
 * BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES; LOSS OF USE, DATA, OR PROFITS;
 * OR BUSINESS INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT,
 * STRICT LIABILITY, OR TOR (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
 * OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
 */

/** @file   fully_fused_mlp.cu
 *  @author Thomas Müller and Nikolaus Binder, NVIDIA
 *  @brief  Fully fused CUDA implementation of a multi-layer perceptron. Supports online training
 *          and simultaneous inference.
 */

#include <tiny-cuda-nn/networks/fully_fused_mlp.h>

#include <tiny-cuda-nn/common_device.h>
#include <tiny-cuda-nn/cutlass_matmul.h>
#include <tiny-cuda-nn/multi_stream.h>

#include <mma.h>

namespace tcnn {

void check_shmem_error(cudaError_t error) {
	if (error != cudaSuccess) {
		throw std::runtime_error{"FullyFusedMLP: insufficient shared memory available on the GPU. Reduce `n_neurons` or use `CutlassMLP` (better compatibility but slower) instead."};
	}
}

template <uint32_t WIDTH, uint32_t N_ITERS, typename OUT_T, bool BACKWARD=false>
__device__ void threadblock_layer(Activation activation, __half* __restrict__ act_shmem, const __half* __restrict__ weights_this_layer, OUT_T* __restrict__ out_intermediate_threadblock_this_layer, const OUT_T* __restrict__ activation_aux = nullptr) {
	// act_shmem contains the intermediate activations (shared memory) of the thread block's chunk of the batch.
	//           Can be forward activations or backward activations, depending on caller.
	// weights_this_layer points to the weight matrix of the current layer.
	// out_intermediate_threadblock_this_layer points to the location where intermediate activations produced by the thread block should be written to.
	//                  Can be nullptr if nothing should be written.
	// activation_aux points to additional arguments that the activation function may depend on. Points to the hidden forward activations when computing backward activations.

	constexpr uint32_t SKEW = WIDTH % 16 == 0 ? 8 : 0;
	constexpr uint32_t N_BLOCKS = WIDTH / 16;

	using namespace nvcuda;

	// If we're performing the backward pass, weights must be loaded in transposed form, which
	// is achieved by interpreting the memory in row_major instead of col_major order.
	using weights_layout_t = std::conditional_t<BACKWARD, wmma::row_major, wmma::col_major>;

	// Fragments
	wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> act_frag;
	wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, weights_layout_t> weights_frag[N_BLOCKS];
	wmma::fragment<wmma::accumulator, 16, 16, 16, OUT_T> result_frag[N_ITERS];

	// Indices
	const uint32_t li = threadIdx.x; // index in warp ("lane index")
	const uint32_t wi = threadIdx.y; // index in block ("warp index")

	const uint32_t lane_offset = (8 * li) % WIDTH;
	const uint32_t row = (8 * li + wi * 8 * 32) / WIDTH;

	const uint32_t weights_col = 16 * wi;

	__syncthreads();

	// Load N_BLOCKS chunks of weights from global memory into registers.
	TCNN_PRAGMA_UNROLL
	for (uint32_t i = 0; i < N_BLOCKS; ++i) {
		if (BACKWARD) {
			// If we're performing the backward pass, additional index swizzling is needed to
			// load the weights in transposed form.
			wmma::load_matrix_sync(weights_frag[i], weights_this_layer + 16 * i * WIDTH + weights_col, WIDTH);
		} else {
			wmma::load_matrix_sync(weights_frag[i], weights_this_layer + 16 * i + weights_col * WIDTH, WIDTH);
		}
	}

	TCNN_PRAGMA_UNROLL
	for (uint32_t l = 0; l < N_ITERS; ++l) {
		wmma::fill_fragment(result_frag[l], 0.0f);

		TCNN_PRAGMA_UNROLL
		for (uint32_t i = 0; i < N_BLOCKS; ++i) {
			// Load a chunk of intermediate activations from shared memory and multiply with chunk of weights
			wmma::load_matrix_sync(act_frag, act_shmem + 16 * i + (16 * l) * (WIDTH + SKEW), WIDTH + SKEW);
			wmma::mma_sync(result_frag[l], act_frag, weights_frag[i], result_frag[l]);
		}

		// Activation
		if (BACKWARD) {
			// Load the temporary forward matrix for the relu transfer
			wmma::load_matrix_sync(act_frag, activation_aux + weights_col + l * 16 * WIDTH, WIDTH);
			warp_activation_backward<__half>(activation, result_frag[l], act_frag, result_frag[l]);
		} else {
			warp_activation<__half>(activation, result_frag[l], result_frag[l]);
		}
	}

	__syncthreads();

	TCNN_PRAGMA_UNROLL
	for (uint32_t l = 0; l < N_ITERS; ++l) {
		wmma::store_matrix_sync(act_shmem + weights_col + l * 16 * (WIDTH + SKEW), result_frag[l], WIDTH + SKEW, wmma::mem_row_major);
	}

	if (out_intermediate_threadblock_this_layer != nullptr) {
		__syncthreads();

		TCNN_PRAGMA_UNROLL
		for (uint32_t l = 0; l < N_ITERS; ++l) {
			*(int4*)&out_intermediate_threadblock_this_layer[lane_offset + (row + 16 * l) * WIDTH] = *(int4*)&act_shmem[lane_offset + (row + 16 * l) * (WIDTH + SKEW)];
		}
	}
}

template <uint32_t WIDTH, uint32_t N_ITERS>
__device__ void threadblock_load_input_static(__half* __restrict__ act_shmem, const __half* __restrict__ input_threadblock) {
	// act_shmem will be filled by the thread block's chunk of input_threadblock

	constexpr uint32_t SKEW = WIDTH % 16 == 0 ? 8 : 0;

	// Indices
	const uint32_t li = threadIdx.x; // index in warp ("lane index")
	const uint32_t wi = threadIdx.y; // index in block ("warp index")

	const uint32_t lane_offset = (8 * li) % WIDTH;
	const uint32_t row = (8 * li + wi * 8 * 32) / WIDTH;

	TCNN_PRAGMA_UNROLL
	for (uint32_t i = 0; i < N_ITERS; ++i) {
		*(int4*)&act_shmem[lane_offset + (row + 16 * i) * (WIDTH + SKEW)] = *(int4*)&input_threadblock[lane_offset + (row + 16 * i) * WIDTH];
	}
}

template <uint32_t WIDTH, uint32_t N_ITERS>
__device__ void threadblock_input_layer_backward(
	__half* __restrict__ act_shmem,
	const __half* __restrict__ weights_first_layer,
	__half* __restrict__ dL_dinput,
	const uint32_t elem_idx_base,
	const uint32_t in_width,
	const uint32_t dL_dinput_stride,
	const bool dL_dinput_rm
) {
	constexpr uint32_t SKEW = WIDTH % 16 == 0 ? 8 : 0;
	constexpr uint32_t N_BLOCKS = WIDTH / 16;
	constexpr uint32_t ELEMS = 16 * N_ITERS;

	using namespace nvcuda;

	const uint32_t li = threadIdx.x;
	const uint32_t wi = threadIdx.y;
	const uint32_t tid = li + wi * 32;
	const uint32_t in_blocks = in_width / 16;
	const uint32_t warps_per_col = (in_blocks <= 2 && N_BLOCKS >= in_blocks) ? (N_BLOCKS / in_blocks) : 1u;
	const uint32_t col_block = wi / warps_per_col;
	const uint32_t sub_warp = wi % warps_per_col;
	const uint32_t iters_per_warp = N_ITERS / warps_per_col;
	const uint32_t l_begin = sub_warp * iters_per_warp;
	const bool active_warp = col_block < in_blocks;

	wmma::fragment<wmma::accumulator, 16, 16, 16, __half> result_frag[N_ITERS];

	__syncthreads();

	if (active_warp) {
		wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> act_frag;
		wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::row_major> weights_frag[N_BLOCKS];

		TCNN_PRAGMA_UNROLL
		for (uint32_t i = 0; i < N_BLOCKS; ++i) {
			wmma::load_matrix_sync(weights_frag[i], weights_first_layer + 16 * i * in_width + 16 * col_block, in_width);
		}

		for (uint32_t li_idx = 0; li_idx < iters_per_warp; ++li_idx) {
			const uint32_t l = l_begin + li_idx;
			wmma::fill_fragment(result_frag[li_idx], (__half)0.0f);
			TCNN_PRAGMA_UNROLL
			for (uint32_t i = 0; i < N_BLOCKS; ++i) {
				wmma::load_matrix_sync(act_frag, act_shmem + 16 * i + (16 * l) * (WIDTH + SKEW), WIDTH + SKEW);
				wmma::mma_sync(result_frag[li_idx], act_frag, weights_frag[i], result_frag[li_idx]);
			}
		}
	}

	__syncthreads();

	if (dL_dinput_rm) {
		constexpr uint32_t RM_LD = ELEMS + 8;
		if (active_warp) {
			for (uint32_t li_idx = 0; li_idx < iters_per_warp; ++li_idx) {
				const uint32_t l = l_begin + li_idx;
				wmma::store_matrix_sync(act_shmem + (16 * col_block) * RM_LD + 16 * l, result_frag[li_idx], RM_LD, wmma::mem_col_major);
			}
		}
		__syncthreads();

		constexpr uint32_t ROW_INT4 = ELEMS / 8;
		const uint32_t total_int4 = in_width * ROW_INT4;
		for (uint32_t idx = tid; idx < total_int4; idx += 32 * N_BLOCKS) {
			const uint32_t r = idx / ROW_INT4;
			const uint32_t c8 = idx - r * ROW_INT4;
			*(int4*)&dL_dinput[(size_t)r * dL_dinput_stride + elem_idx_base + c8 * 8] = *(const int4*)&act_shmem[r * RM_LD + c8 * 8];
		}
	} else {
		const uint32_t CM_LD = in_width + 8;
		if (active_warp) {
			for (uint32_t li_idx = 0; li_idx < iters_per_warp; ++li_idx) {
				const uint32_t l = l_begin + li_idx;
				wmma::store_matrix_sync(act_shmem + (16 * l) * CM_LD + 16 * col_block, result_frag[li_idx], CM_LD, wmma::mem_row_major);
			}
		}
		__syncthreads();

		const uint32_t row_int4 = in_width / 8;
		const uint32_t total_int4 = ELEMS * row_int4;
		for (uint32_t idx = tid; idx < total_int4; idx += 32 * N_BLOCKS) {
			const uint32_t r = idx / row_int4;
			const uint32_t c8 = idx - r * row_int4;
			*(int4*)&dL_dinput[(size_t)(elem_idx_base + r) * dL_dinput_stride + c8 * 8] = *(const int4*)&act_shmem[r * CM_LD + c8 * 8];
		}
	}
}

template <uint32_t WIDTH, uint32_t N_ITERS, Activation ACTIVATION, typename OUTPUT_LAYOUT>
__global__ void kernel_mlp_fused_backward(
	const __half* __restrict__ dL_doutput,
	const __half* __restrict__ weights,
	__half* __restrict__ out_intermediate,
	const __half* __restrict__ forward,
	__half* __restrict__ dL_dinput,
	const __half* __restrict__ weights_first_layer,
	const uint32_t output_stride,
	const uint32_t batch_size,
	const uint32_t out_width,
	const uint32_t n_hidden_matmuls,
	const uint32_t dL_dinput_width,
	const uint32_t dL_dinput_stride,
	const bool dL_dinput_rm
) {
	// `dL_doutput` points to the input matrix of the backward pass, i.e. the loss gradients. Assumed to be 16 neurons wide.
	// `weights` points to the weight matrices (contiguous in memory).
	// `out_intermediate` points to the memory where backpropagated activation gradients should be written.
	// `forward` points to the memory where the intermediate activations of the forward pass are located. (needed for activation backprop)

	constexpr uint32_t SKEW = WIDTH % 16 == 0 ? 8 : 0;

	// Indices
	const uint32_t li = threadIdx.x; // index in warp ("lane index")
	const uint32_t wi = threadIdx.y; // index in block ("warp index")
	const uint32_t bi = blockIdx.x;  // block index

	// Shared memory contains the intermediate activations of blockDim.y*16 elements.
	// A skew is applied to the matrix storage to avoid bank conflicts.
	extern __shared__ __half shmem[];
	__half* act_shmem = shmem;

	const uint32_t lane_offset = (8 * li) % WIDTH;
	const uint32_t row = (8 * li + wi * 8 * 32) / WIDTH;

	// Multipying one 16-row chunk of intermediate activations with the weight matrix requires all warps of the block.
	// Thus, each block computes exactly one 16-row chunk of the next layer's intermediate activations.
	const uint32_t elem_idx_base = 16 * bi * N_ITERS;
	const uint32_t elem_idx = elem_idx_base;

	const uint32_t weights_stride = WIDTH * WIDTH;
	const uint32_t layer_stride = WIDTH * batch_size;

	// Backprop through last layer
	if (out_width <= 16) {
		using namespace nvcuda;

		// Fragments in registers
		wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, OUTPUT_LAYOUT> act_frag;
		wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::row_major> weights_frag;
		wmma::fragment<wmma::accumulator, 16, 16, 16, __half> result_frag[N_ITERS];

		// Load the relevant chunk of the last layer's weight matrix from global memory into registers
		const uint32_t weights_col = 16 * wi;

		wmma::load_matrix_sync(weights_frag, weights + weights_stride * n_hidden_matmuls + weights_col, WIDTH);

		TCNN_PRAGMA_UNROLL
		for (uint32_t l = 0; l < N_ITERS; ++l) {
			wmma::fill_fragment(result_frag[l], 0.0f);

			// Load a chunk of output gradients from shared memory and multiply with previously loaded weights
			if (std::is_same<OUTPUT_LAYOUT, wmma::row_major>::value) {
				wmma::load_matrix_sync(act_frag, dL_doutput + (elem_idx + 16 * l) * output_stride, output_stride);
			} else {
				wmma::load_matrix_sync(act_frag, dL_doutput + (elem_idx + 16 * l), output_stride);
			}

			// NOTE: activation transfer of the _output_ activation is expected to be done _prior_ to calling this kernel
			//       in a separate pass, because the tranfered activation gradient is also needed to compute the weight
			//       gradient of the last weight matrix (see backward()).
			wmma::mma_sync(result_frag[l], act_frag, weights_frag, result_frag[l]);

			// Load the temporary forward matrix for the relu transfer
			wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> forward_frag;
			wmma::load_matrix_sync(forward_frag, forward + layer_stride * n_hidden_matmuls + weights_col + (elem_idx + l * 16) * WIDTH, WIDTH);

			warp_activation_backward<__half>(ACTIVATION, result_frag[l], forward_frag, result_frag[l]);
		}

		__syncthreads();

		TCNN_PRAGMA_UNROLL
		for (uint32_t l = 0; l < N_ITERS; ++l) {
			wmma::store_matrix_sync(act_shmem + weights_col + (16 * l) * (WIDTH + SKEW), result_frag[l], WIDTH + SKEW, wmma::mem_row_major);
		}

		__syncthreads();

		TCNN_PRAGMA_UNROLL
		for (uint32_t i = 0; i < N_ITERS; ++i) {
			*(int4*)&out_intermediate[lane_offset + (row + elem_idx + i * 16) * WIDTH] = *(int4*)&act_shmem[lane_offset + (row + 16 * i) * (WIDTH + SKEW)];
		}
	} else {
		// If the output width is larger than 16, we will have used CUTLASS for backpropping through the last layer.
		// Load the resulting gradients.
		threadblock_load_input_static<WIDTH, N_ITERS>(act_shmem, out_intermediate + elem_idx * WIDTH);
	}

	// Backprop through hidden layers
	for (uint32_t k = 0; k < n_hidden_matmuls; ++k) {
		threadblock_layer<WIDTH, N_ITERS, __half, true>(ACTIVATION, act_shmem, weights + weights_stride * (n_hidden_matmuls - k - 1), out_intermediate + layer_stride * (k + 1) + elem_idx_base * WIDTH, forward + layer_stride * (n_hidden_matmuls - k - 1) + elem_idx_base * WIDTH);
	}

	// Compute loss gradients w.r.t. input directly from act_shmem (no extra gmem read of backward_tmp).
	if (dL_dinput != nullptr) {
		if (!dL_dinput_rm && dL_dinput_width == WIDTH && dL_dinput_stride == WIDTH) {
			threadblock_layer<WIDTH, N_ITERS, __half, true>(Activation::None, act_shmem, weights_first_layer, dL_dinput + elem_idx_base * WIDTH);
		} else {
			threadblock_input_layer_backward<WIDTH, N_ITERS>(act_shmem, weights_first_layer, dL_dinput, elem_idx_base, dL_dinput_width, dL_dinput_stride, dL_dinput_rm);
		}
	}
}

template <uint32_t WIDTH, typename T, Activation ACTIVATION>
std::enable_if_t<!std::is_same<__half, T>::value> mlp_fused_backward(
	cudaStream_t stream,
	const GPUMatrix<T, RM>& weights_first_layer,
	const GPUMatrix<T, RM>& weights,
	const GPUMatrixDynamic<T>& dL_doutput,
	GPUMatrix<T>& temporaries,
	const GPUMatrix<T>& forward,
	GPUMatrixDynamic<T>* dL_dinput,
	const uint32_t n_hidden_matmuls
) {
	throw std::runtime_error{"The fully fused backward pass only supports __half precision."};
}

template <uint32_t WIDTH, typename T, Activation ACTIVATION>
std::enable_if_t<std::is_same<__half, T>::value> mlp_fused_backward(
	cudaStream_t stream,
	const GPUMatrix<T, RM>& weights_first_layer,
	const GPUMatrix<T, RM>& weights,
	const GPUMatrixDynamic<T>& dL_doutput,
	GPUMatrix<T>& temporaries,
	const GPUMatrix<T>& forward,
	GPUMatrixDynamic<T>* dL_dinput,
	const uint32_t n_hidden_matmuls
) {
	const uint32_t batch_size = dL_doutput.cols();
	const uint32_t out_width = dL_doutput.rows();
	constexpr uint32_t SKEW = WIDTH % 16 == 0 ? 8 : 0;
	constexpr uint32_t N_BLOCKS = WIDTH / 16;

	const uint32_t N_ITERS = WIDTH >= 256 ? 2 : 8;

	CHECK_THROW(forward.cols() == batch_size);
	CHECK_THROW(batch_size % (16 * N_ITERS) == 0);
	CHECK_THROW(!dL_dinput || dL_dinput->layout() == RM || dL_dinput->stride() == dL_dinput->m());

	const dim3 threads = { 32u, N_BLOCKS, 1 }; // 32 threads = 1 warp, 8 warps per block for 16 rows, up to 2x 8 warps can share input (does not help vs. 1)

	uint32_t n_elems_per_block = 16 * N_ITERS;
	uint32_t n_blocks = div_round_up(batch_size, n_elems_per_block);

	int shmem_size = sizeof(__half) * ((16 * N_ITERS) * (WIDTH + SKEW)); // WIDTH rows of input and 16 * threads.z rows of weights
	const dim3 blocks = { n_blocks, 1u, 1u };

	const uint32_t dL_dinput_width = dL_dinput ? dL_dinput->m() : 0u;
	const uint32_t dL_dinput_stride = dL_dinput ? dL_dinput->stride() : 0u;
	const bool dL_dinput_rm = dL_dinput && dL_dinput->layout() == RM;

	// The kernels operate with transposed layouts compared with the MLP code
	if (dL_doutput.layout() == RM) {
		check_shmem_error(cudaFuncSetAttribute(kernel_mlp_fused_backward<WIDTH, N_ITERS, ACTIVATION, nvcuda::wmma::col_major>, cudaFuncAttributeMaxDynamicSharedMemorySize, shmem_size));
		kernel_mlp_fused_backward<WIDTH, N_ITERS, ACTIVATION, nvcuda::wmma::col_major><<<blocks, threads, shmem_size, stream>>>(dL_doutput.data(), weights.data(), temporaries.data(), forward.data(), dL_dinput ? dL_dinput->data() : nullptr, weights_first_layer.data(), dL_doutput.stride(), batch_size, out_width, n_hidden_matmuls, dL_dinput_width, dL_dinput_stride, dL_dinput_rm);
	} else {
		check_shmem_error(cudaFuncSetAttribute(kernel_mlp_fused_backward<WIDTH, N_ITERS, ACTIVATION, nvcuda::wmma::row_major>, cudaFuncAttributeMaxDynamicSharedMemorySize, shmem_size));
		kernel_mlp_fused_backward<WIDTH, N_ITERS, ACTIVATION, nvcuda::wmma::row_major><<<blocks, threads, shmem_size, stream>>>(dL_doutput.data(), weights.data(), temporaries.data(), forward.data(), dL_dinput ? dL_dinput->data() : nullptr, weights_first_layer.data(), dL_doutput.stride(), batch_size, out_width, n_hidden_matmuls, dL_dinput_width, dL_dinput_stride, dL_dinput_rm);
	}
}

// Memory-bandwidth-bound WMMA weight-gradient kernel: D (M x N, RM) = A (M x K) * B (N x K)^T + beta * D.
// Accumulates in FP32 across split-K threadblocks with atomic epilogue, avoiding CUTLASS's slow ReduceSplitK.
template <int M, int N, bool A_RM, bool B_RM>
__global__ void wgrad_wmma_kernel(
	const __half* __restrict__ A,
	const __half* __restrict__ B,
	float* __restrict__ accum_fp32,
	const uint32_t K,
	const uint32_t stride_A,
	const uint32_t stride_B
) {
	using namespace nvcuda;
	constexpr int M_TILES = M / 16;
	constexpr int N_TILES = N / 16;
	constexpr int K_STEP = 64;
	constexpr int SKEW = 8;
	constexpr int A_LD = A_RM ? (K_STEP + SKEW) : (M + SKEW);
	constexpr int B_LD = B_RM ? (K_STEP + SKEW) : (N + SKEW);
	constexpr int A_SMEM_ELEMS = A_RM ? (M * A_LD) : (K_STEP * A_LD);
	constexpr int B_SMEM_ELEMS = B_RM ? (N * B_LD) : (K_STEP * B_LD);
	constexpr int TOTAL_TILES = M_TILES * N_TILES;
	constexpr int WARPS_PER_TILE_GROUP = (TOTAL_TILES <= 4) ? 4 : 8;
	constexpr int K_SPLITS = 8 / WARPS_PER_TILE_GROUP;
	constexpr int TILES_PER_WARP = (TOTAL_TILES + WARPS_PER_TILE_GROUP - 1) / WARPS_PER_TILE_GROUP;

	__shared__ union {
		__half ab[A_SMEM_ELEMS + B_SMEM_ELEMS];
		float out[K_SPLITS * M * N];
	} smem;
	__half* A_smem = smem.ab;
	__half* B_smem = smem.ab + A_SMEM_ELEMS;

	const int tid = threadIdx.x;
	const int warp_id = tid >> 5;
	const int k_group = warp_id / WARPS_PER_TILE_GROUP;
	const int local_warp = warp_id % WARPS_PER_TILE_GROUP;

	wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc[TILES_PER_WARP];
	TCNN_PRAGMA_UNROLL
	for (int t = 0; t < TILES_PER_WARP; ++t) {
		wmma::fill_fragment(acc[t], 0.0f);
	}

	using A_FRAG_LAYOUT = typename std::conditional<A_RM, wmma::row_major, wmma::col_major>::type;
	using B_FRAG_LAYOUT = typename std::conditional<B_RM, wmma::col_major, wmma::row_major>::type;

	const uint32_t k_chunks_total = K / K_STEP;
	const uint32_t chunks_per_block = (k_chunks_total + gridDim.x - 1) / gridDim.x;
	const uint32_t c_start = blockIdx.x * chunks_per_block;
	const uint32_t c_end = min(c_start + chunks_per_block, k_chunks_total);

	for (uint32_t c = c_start; c < c_end; ++c) {
		const uint32_t k0 = c * K_STEP;
		if (!A_RM) {
			constexpr int N_INT4 = (K_STEP * M) / 8;
			constexpr int ROW_INT4 = M / 8;
			TCNN_PRAGMA_UNROLL
			for (int idx = tid; idx < N_INT4; idx += 256) {
				int r = idx / ROW_INT4;
				int col = idx - r * ROW_INT4;
				*(int4*)&A_smem[r * A_LD + col * 8] = *(const int4*)&A[(size_t)(k0 + r) * stride_A + col * 8];
			}
		} else {
			constexpr int N_INT4 = (M * K_STEP) / 8;
			constexpr int ROW_INT4 = K_STEP / 8;
			TCNN_PRAGMA_UNROLL
			for (int idx = tid; idx < N_INT4; idx += 256) {
				int r = idx / ROW_INT4;
				int col = idx - r * ROW_INT4;
				*(int4*)&A_smem[r * A_LD + col * 8] = *(const int4*)&A[(size_t)r * stride_A + k0 + col * 8];
			}
		}
		if (!B_RM) {
			constexpr int N_INT4 = (K_STEP * N) / 8;
			constexpr int ROW_INT4 = N / 8;
			TCNN_PRAGMA_UNROLL
			for (int idx = tid; idx < N_INT4; idx += 256) {
				int r = idx / ROW_INT4;
				int col = idx - r * ROW_INT4;
				*(int4*)&B_smem[r * B_LD + col * 8] = *(const int4*)&B[(size_t)(k0 + r) * stride_B + col * 8];
			}
		} else {
			constexpr int N_INT4 = (N * K_STEP) / 8;
			constexpr int ROW_INT4 = K_STEP / 8;
			TCNN_PRAGMA_UNROLL
			for (int idx = tid; idx < N_INT4; idx += 256) {
				int r = idx / ROW_INT4;
				int col = idx - r * ROW_INT4;
				*(int4*)&B_smem[r * B_LD + col * 8] = *(const int4*)&B[(size_t)r * stride_B + k0 + col * 8];
			}
		}
		__syncthreads();

		constexpr int K_ITERS = (K_STEP / 16) / K_SPLITS;
		const int k_sub_base = k_group * K_ITERS * 16;

		TCNN_PRAGMA_UNROLL
		for (int ki = 0; ki < K_ITERS; ++ki) {
			const int ks = k_sub_base + ki * 16;
			TCNN_PRAGMA_UNROLL
			for (int t = 0; t < TILES_PER_WARP; ++t) {
				const int tile_idx = local_warp + t * WARPS_PER_TILE_GROUP;
				if (tile_idx < TOTAL_TILES) {
					const int mt = tile_idx / N_TILES;
					const int nt = tile_idx % N_TILES;
					wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, A_FRAG_LAYOUT> a_frag;
					wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, B_FRAG_LAYOUT> b_frag;
					const __half* a_ptr = A_RM ? (A_smem + (mt * 16) * A_LD + ks) : (A_smem + ks * A_LD + mt * 16);
					const __half* b_ptr = B_RM ? (B_smem + (nt * 16) * B_LD + ks) : (B_smem + ks * B_LD + nt * 16);
					wmma::load_matrix_sync(a_frag, a_ptr, A_LD);
					wmma::load_matrix_sync(b_frag, b_ptr, B_LD);
					wmma::mma_sync(acc[t], a_frag, b_frag, acc[t]);
				}
			}
		}
		__syncthreads();
	}

	float* group_smem = smem.out + k_group * (M * N);
	TCNN_PRAGMA_UNROLL
	for (int t = 0; t < TILES_PER_WARP; ++t) {
		const int tile_idx = local_warp + t * WARPS_PER_TILE_GROUP;
		if (tile_idx < TOTAL_TILES) {
			const int mt = tile_idx / N_TILES;
			const int nt = tile_idx % N_TILES;
			wmma::store_matrix_sync(group_smem + (mt * 16) * N + nt * 16, acc[t], N, wmma::mem_row_major);
		}
	}
	__syncthreads();
	for (int idx = tid; idx < M * N; idx += 256) {
		float sum = smem.out[idx];
		if (K_SPLITS == 2) sum += smem.out[M * N + idx];
		atomicAdd(&accum_fp32[idx], sum);
	}
}

__global__ void finalize_wgrad_half(const uint32_t n, const float* __restrict__ accum, __half* __restrict__ D, const float beta) {
	const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
	if (i >= n) return;
	D[i] = __float2half(beta == 0.0f ? accum[i] : (accum[i] + beta * __half2float(D[i])));
}

template <typename T>
bool try_wgrad_wmma(
	cudaStream_t stream,
	const GPUMatrixDynamic<T>& A,
	const GPUMatrixDynamic<T>& B,
	GPUMatrix<T, RM>& D,
	float* accum_fp32,
	float beta
) {
	return false;
}

template <>
bool try_wgrad_wmma<__half>(
	cudaStream_t stream,
	const GPUMatrixDynamic<__half>& A,
	const GPUMatrixDynamic<__half>& B,
	GPUMatrix<__half, RM>& D,
	float* accum_fp32,
	float beta
) {
	const uint32_t M = A.m();
	const uint32_t K = A.n();
	const uint32_t N = B.m();
	if (B.n() != K || D.m() != M || D.n() != N || D.stride() != N || (K % 64u) != 0u || K == 0u) {
		return false;
	}
	if ((A.stride() % 8u) != 0u || (B.stride() % 8u) != 0u || (((uintptr_t)A.data() & 15u) != 0u) || (((uintptr_t)B.data() & 15u) != 0u)) {
		return false;
	}
	const bool a_rm = A.layout() == RM;
	const bool b_rm = B.layout() == RM;
	const uint32_t n_blocks = std::min(256u, K / 64u);

	auto launch = [&](auto m_tag, auto n_tag, auto a_tag, auto b_tag) {
		constexpr int MM = decltype(m_tag)::value;
		constexpr int NN = decltype(n_tag)::value;
		constexpr bool ARM = decltype(a_tag)::value;
		constexpr bool BRM = decltype(b_tag)::value;
		CUDA_CHECK_THROW(cudaMemsetAsync(accum_fp32, 0, (size_t)MM * NN * sizeof(float), stream));
		wgrad_wmma_kernel<MM, NN, ARM, BRM><<<n_blocks, 256, 0, stream>>>(A.data(), B.data(), accum_fp32, K, A.stride(), B.stride());
		finalize_wgrad_half<<<div_round_up((uint32_t)(MM * NN), 256u), 256, 0, stream>>>((uint32_t)(MM * NN), accum_fp32, D.data(), beta);
		return true;
	};

	if (M == 64 && N == 64 && !a_rm && !b_rm) return launch(std::integral_constant<int, 64>{}, std::integral_constant<int, 64>{}, std::false_type{}, std::false_type{});
	if (M == 64 && N == 32 && !a_rm &&  b_rm) return launch(std::integral_constant<int, 64>{}, std::integral_constant<int, 32>{}, std::false_type{}, std::true_type{});
	if (M == 64 && N == 32 && !a_rm && !b_rm) return launch(std::integral_constant<int, 64>{}, std::integral_constant<int, 32>{}, std::false_type{}, std::false_type{});
	if (M == 64 && N == 48 && !a_rm &&  b_rm) return launch(std::integral_constant<int, 64>{}, std::integral_constant<int, 48>{}, std::false_type{}, std::true_type{});
	if (M == 64 && N == 48 && !a_rm && !b_rm) return launch(std::integral_constant<int, 64>{}, std::integral_constant<int, 48>{}, std::false_type{}, std::false_type{});
	if (M == 64 && N == 64 && !a_rm &&  b_rm) return launch(std::integral_constant<int, 64>{}, std::integral_constant<int, 64>{}, std::false_type{}, std::true_type{});
	if (M == 16 && N == 64 && !a_rm && !b_rm) return launch(std::integral_constant<int, 16>{}, std::integral_constant<int, 64>{}, std::false_type{}, std::false_type{});
	if (M == 16 && N == 64 &&  a_rm && !b_rm) return launch(std::integral_constant<int, 16>{}, std::integral_constant<int, 64>{}, std::true_type{}, std::false_type{});
	return false;
}

// Single-pass fused backward + all 3 weight gradients + dL_dinput for 2-hidden-layer 64-wide MLPs.
// Keeps intermediate backward activations in shared memory (zero backward_tmp DRAM traffic) and
// accumulates weight gradients in FP32 WMMA registers across the block's grid-stride loop.
template <Activation ACTIVATION, int IN_W, bool DOUT_RM, bool IN_RM, bool DIN_RM, bool COMPUTE_DIN, bool COMPUTE_WGRAD>
__global__ void mlp64_2h_fused_bwd_wgrad(
	const __half* __restrict__ dL_dout,
	const __half* __restrict__ h0,
	const __half* __restrict__ h1,
	const __half* __restrict__ input,
	const __half* __restrict__ W0,
	const __half* __restrict__ W1,
	const __half* __restrict__ Wout,
	__half* __restrict__ dL_din,
	float* __restrict__ dW0_acc,
	float* __restrict__ dW1_acc,
	float* __restrict__ dWout_acc,
	const uint32_t K,
	const uint32_t dout_stride,
	const uint32_t in_stride,
	const uint32_t din_stride
) {
	using namespace nvcuda;
	constexpr int W = 64;
	constexpr int ELEMS = 128;
	constexpr int SKEW = 8;
	constexpr int W_LD = W + SKEW;

	extern __shared__ __half smem[];
	__half* act_shmem = smem;
	__half* aux_shmem = smem + ELEMS * W_LD;

	const int tid = threadIdx.x;
	const int warp_id = tid >> 5;
	const int wg = warp_id >> 2;
	const int wi = warp_id & 3;

	wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::row_major> wout_frag;
	wmma::load_matrix_sync(wout_frag, Wout + 16 * wi, W);

	wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::row_major> w1_frag[4];
	TCNN_PRAGMA_UNROLL
	for (int i = 0; i < 4; ++i) {
		wmma::load_matrix_sync(w1_frag[i], W1 + (16 * i) * W + 16 * wi, W);
	}

	constexpr int IN_TILES = IN_W / 16;
	wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::row_major> w0_frag[4];
	const bool active_din = COMPUTE_DIN && (wi < IN_TILES);
	if (active_din) {
		TCNN_PRAGMA_UNROLL
		for (int i = 0; i < 4; ++i) {
			wmma::load_matrix_sync(w0_frag[i], W0 + (16 * i) * IN_W + 16 * wi, IN_W);
		}
	}

	wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc_wout;
	wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc_w1[2];
	constexpr int W0_TOTAL_TILES = 4 * IN_TILES;
	constexpr int W0_TILES_PER_WARP = (W0_TOTAL_TILES + 7) / 8;
	wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc_w0[W0_TILES_PER_WARP];

	if (COMPUTE_WGRAD) {
		wmma::fill_fragment(acc_wout, 0.0f);
		wmma::fill_fragment(acc_w1[0], 0.0f);
		wmma::fill_fragment(acc_w1[1], 0.0f);
		TCNN_PRAGMA_UNROLL
		for (int t = 0; t < W0_TILES_PER_WARP; ++t) {
			wmma::fill_fragment(acc_w0[t], 0.0f);
		}
	}

	const uint32_t total_chunks = K / ELEMS;
	const uint32_t chunks_per_block = (total_chunks + gridDim.x - 1) / gridDim.x;
	const uint32_t c_start = blockIdx.x * chunks_per_block;
	const uint32_t c_end = min(c_start + chunks_per_block, total_chunks);

	for (uint32_t c = c_start; c < c_end; ++c) {
		const uint32_t elem_base = c * ELEMS;

		TCNN_PRAGMA_UNROLL
		for (int idx = tid; idx < ELEMS * (W / 8); idx += 256) {
			int r = idx >> 3;
			int col8 = idx & 7;
			*(int4*)&aux_shmem[r * W_LD + col8 * 8] = *(const int4*)&h1[(size_t)(elem_base + r) * W + col8 * 8];
		}
		constexpr int DOUT_LD = 16 + SKEW;
		if (!DOUT_RM) {
			int r = tid >> 1;
			int col8 = tid & 1;
			*(int4*)&act_shmem[r * DOUT_LD + col8 * 8] = *(const int4*)&dL_dout[(size_t)(elem_base + r) * dout_stride + col8 * 8];
		} else {
			constexpr int DOUT_RM_LD = ELEMS + SKEW;
			int r = tid >> 4;
			int col8 = tid & 15;
			*(int4*)&act_shmem[r * DOUT_RM_LD + col8 * 8] = *(const int4*)&dL_dout[(size_t)r * dout_stride + elem_base + col8 * 8];
		}
		__syncthreads();

		if (COMPUTE_WGRAD) {
			const int k_base = wg * 64;
			using DOUT_A_LAYOUT = typename std::conditional<DOUT_RM, wmma::row_major, wmma::col_major>::type;
			constexpr int DOUT_A_LD = DOUT_RM ? (ELEMS + SKEW) : DOUT_LD;
			TCNN_PRAGMA_UNROLL
			for (int ki = 0; ki < 4; ++ki) {
				const int ks = k_base + ki * 16;
				wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, DOUT_A_LAYOUT> a_frag;
				wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::row_major> b_frag;
				const __half* a_ptr = DOUT_RM ? (act_shmem + ks) : (act_shmem + ks * DOUT_LD);
				wmma::load_matrix_sync(a_frag, a_ptr, DOUT_A_LD);
				wmma::load_matrix_sync(b_frag, aux_shmem + ks * W_LD + 16 * wi, W_LD);
				wmma::mma_sync(acc_wout, a_frag, b_frag, acc_wout);
			}
		}

		wmma::fragment<wmma::accumulator, 16, 16, 16, __half> bwd0_frag[4];
		{
			using DOUT_BWD_LAYOUT = typename std::conditional<DOUT_RM, wmma::col_major, wmma::row_major>::type;
			constexpr int DOUT_BWD_LD = DOUT_RM ? (ELEMS + SKEW) : DOUT_LD;
			TCNN_PRAGMA_UNROLL
			for (int l = 0; l < 4; ++l) {
				const int row0 = (wg * 4 + l) * 16;
				wmma::fill_fragment(bwd0_frag[l], (__half)0.0f);
				wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, DOUT_BWD_LAYOUT> a_frag;
				const __half* a_ptr = DOUT_RM ? (act_shmem + row0) : (act_shmem + row0 * DOUT_LD);
				wmma::load_matrix_sync(a_frag, a_ptr, DOUT_BWD_LD);
				wmma::mma_sync(bwd0_frag[l], a_frag, wout_frag, bwd0_frag[l]);

				wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> fwd_frag;
				wmma::load_matrix_sync(fwd_frag, aux_shmem + row0 * W_LD + 16 * wi, W_LD);
				warp_activation_backward<__half>(ACTIVATION, bwd0_frag[l], fwd_frag, bwd0_frag[l]);
			}
		}
		__syncthreads();

		TCNN_PRAGMA_UNROLL
		for (int l = 0; l < 4; ++l) {
			const int row0 = (wg * 4 + l) * 16;
			wmma::store_matrix_sync(act_shmem + row0 * W_LD + 16 * wi, bwd0_frag[l], W_LD, wmma::mem_row_major);
		}
		TCNN_PRAGMA_UNROLL
		for (int idx = tid; idx < ELEMS * (W / 8); idx += 256) {
			int r = idx >> 3;
			int col8 = idx & 7;
			*(int4*)&aux_shmem[r * W_LD + col8 * 8] = *(const int4*)&h0[(size_t)(elem_base + r) * W + col8 * 8];
		}
		__syncthreads();

		if (COMPUTE_WGRAD) {
			TCNN_PRAGMA_UNROLL
			for (int ki = 0; ki < 8; ++ki) {
				const int ks = ki * 16;
				TCNN_PRAGMA_UNROLL
				for (int t = 0; t < 2; ++t) {
					const int tile_idx = warp_id + t * 8;
					const int mt = tile_idx >> 2;
					const int nt = tile_idx & 3;
					wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::col_major> a_frag;
					wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::row_major> b_frag;
					wmma::load_matrix_sync(a_frag, act_shmem + ks * W_LD + 16 * mt, W_LD);
					wmma::load_matrix_sync(b_frag, aux_shmem + ks * W_LD + 16 * nt, W_LD);
					wmma::mma_sync(acc_w1[t], a_frag, b_frag, acc_w1[t]);
				}
			}
		}

		wmma::fragment<wmma::accumulator, 16, 16, 16, __half> bwd1_frag[4];
		{
			wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> a_frag;
			TCNN_PRAGMA_UNROLL
			for (int l = 0; l < 4; ++l) {
				const int row0 = (wg * 4 + l) * 16;
				wmma::fill_fragment(bwd1_frag[l], (__half)0.0f);
				TCNN_PRAGMA_UNROLL
				for (int i = 0; i < 4; ++i) {
					wmma::load_matrix_sync(a_frag, act_shmem + row0 * W_LD + 16 * i, W_LD);
					wmma::mma_sync(bwd1_frag[l], a_frag, w1_frag[i], bwd1_frag[l]);
				}
				wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> fwd_frag;
				wmma::load_matrix_sync(fwd_frag, aux_shmem + row0 * W_LD + 16 * wi, W_LD);
				warp_activation_backward<__half>(ACTIVATION, bwd1_frag[l], fwd_frag, bwd1_frag[l]);
			}
		}
		__syncthreads();

		TCNN_PRAGMA_UNROLL
		for (int l = 0; l < 4; ++l) {
			const int row0 = (wg * 4 + l) * 16;
			wmma::store_matrix_sync(act_shmem + row0 * W_LD + 16 * wi, bwd1_frag[l], W_LD, wmma::mem_row_major);
		}
		constexpr int IN_LD = IN_RM ? (ELEMS + SKEW) : (IN_W + SKEW);
		if (COMPUTE_WGRAD) {
			if (IN_RM) {
				constexpr int N_INT4 = IN_W * (ELEMS / 8);
				TCNN_PRAGMA_UNROLL
				for (int idx = tid; idx < N_INT4; idx += 256) {
					int r = idx >> 4;
					int col8 = idx & 15;
					*(int4*)&aux_shmem[r * IN_LD + col8 * 8] = *(const int4*)&input[(size_t)r * in_stride + elem_base + col8 * 8];
				}
			} else {
				constexpr int ROW_INT4 = IN_W / 8;
				constexpr int N_INT4 = ELEMS * ROW_INT4;
				TCNN_PRAGMA_UNROLL
				for (int idx = tid; idx < N_INT4; idx += 256) {
					int r = idx / ROW_INT4;
					int col8 = idx - r * ROW_INT4;
					*(int4*)&aux_shmem[r * IN_LD + col8 * 8] = *(const int4*)&input[(size_t)(elem_base + r) * in_stride + col8 * 8];
				}
			}
		}
		__syncthreads();

		if (COMPUTE_WGRAD) {
			using B_IN_LAYOUT = typename std::conditional<IN_RM, wmma::col_major, wmma::row_major>::type;
			TCNN_PRAGMA_UNROLL
			for (int ki = 0; ki < 8; ++ki) {
				const int ks = ki * 16;
				TCNN_PRAGMA_UNROLL
				for (int t = 0; t < W0_TILES_PER_WARP; ++t) {
					const int tile_idx = warp_id + t * 8;
					if (tile_idx < W0_TOTAL_TILES) {
						const int mt = tile_idx / IN_TILES;
						const int nt = tile_idx % IN_TILES;
						wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::col_major> a_frag;
						wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, B_IN_LAYOUT> b_frag;
						wmma::load_matrix_sync(a_frag, act_shmem + ks * W_LD + 16 * mt, W_LD);
						const __half* b_ptr = IN_RM ? (aux_shmem + (nt * 16) * IN_LD + ks) : (aux_shmem + ks * IN_LD + nt * 16);
						wmma::load_matrix_sync(b_frag, b_ptr, IN_LD);
						wmma::mma_sync(acc_w0[t], a_frag, b_frag, acc_w0[t]);
					}
				}
			}
		}

		if (COMPUTE_DIN) {
			wmma::fragment<wmma::accumulator, 16, 16, 16, __half> din_frag[4];
			if (active_din) {
				wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> a_frag;
				TCNN_PRAGMA_UNROLL
				for (int l = 0; l < 4; ++l) {
					const int row0 = (wg * 4 + l) * 16;
					wmma::fill_fragment(din_frag[l], (__half)0.0f);
					TCNN_PRAGMA_UNROLL
					for (int i = 0; i < 4; ++i) {
						wmma::load_matrix_sync(a_frag, act_shmem + row0 * W_LD + 16 * i, W_LD);
						wmma::mma_sync(din_frag[l], a_frag, w0_frag[i], din_frag[l]);
					}
				}
			}
			__syncthreads();
			if (DIN_RM) {
				constexpr int RM_LD = ELEMS + SKEW;
				if (active_din) {
					TCNN_PRAGMA_UNROLL
					for (int l = 0; l < 4; ++l) {
						const int row0 = (wg * 4 + l) * 16;
						wmma::store_matrix_sync(aux_shmem + (16 * wi) * RM_LD + row0, din_frag[l], RM_LD, wmma::mem_col_major);
					}
				}
				__syncthreads();
				constexpr int N_INT4 = IN_W * (ELEMS / 8);
				TCNN_PRAGMA_UNROLL
				for (int idx = tid; idx < N_INT4; idx += 256) {
					int r = idx >> 4;
					int col8 = idx & 15;
					*(int4*)&dL_din[(size_t)r * din_stride + elem_base + col8 * 8] = *(const int4*)&aux_shmem[r * RM_LD + col8 * 8];
				}
			} else {
				constexpr int CM_LD = IN_W + SKEW;
				if (active_din) {
					TCNN_PRAGMA_UNROLL
					for (int l = 0; l < 4; ++l) {
						const int row0 = (wg * 4 + l) * 16;
						wmma::store_matrix_sync(aux_shmem + row0 * CM_LD + 16 * wi, din_frag[l], CM_LD, wmma::mem_row_major);
					}
				}
				__syncthreads();
				constexpr int ROW_INT4 = IN_W / 8;
				constexpr int N_INT4 = ELEMS * ROW_INT4;
				TCNN_PRAGMA_UNROLL
				for (int idx = tid; idx < N_INT4; idx += 256) {
					int r = idx / ROW_INT4;
					int col8 = idx - r * ROW_INT4;
					*(int4*)&dL_din[(size_t)(elem_base + r) * din_stride + col8 * 8] = *(const int4*)&aux_shmem[r * CM_LD + col8 * 8];
				}
			}
		}
		__syncthreads();
	}

	if (COMPUTE_WGRAD) {
		float* f_smem = (float*)smem;
		wmma::store_matrix_sync(f_smem + wg * (16 * W) + 16 * wi, acc_wout, W, wmma::mem_row_major);
		__syncthreads();
		for (int idx = tid; idx < 16 * W; idx += 256) {
			atomicAdd(&dWout_acc[idx], f_smem[idx] + f_smem[16 * W + idx]);
		}
		__syncthreads();

		TCNN_PRAGMA_UNROLL
		for (int t = 0; t < 2; ++t) {
			const int tile_idx = warp_id + t * 8;
			const int mt = tile_idx >> 2;
			const int nt = tile_idx & 3;
			wmma::store_matrix_sync(f_smem + (mt * 16) * W + nt * 16, acc_w1[t], W, wmma::mem_row_major);
		}
		__syncthreads();
		for (int idx = tid; idx < W * W; idx += 256) {
			atomicAdd(&dW1_acc[idx], f_smem[idx]);
		}
		__syncthreads();

		TCNN_PRAGMA_UNROLL
		for (int t = 0; t < W0_TILES_PER_WARP; ++t) {
			const int tile_idx = warp_id + t * 8;
			if (tile_idx < W0_TOTAL_TILES) {
				const int mt = tile_idx / IN_TILES;
				const int nt = tile_idx % IN_TILES;
				wmma::store_matrix_sync(f_smem + (mt * 16) * IN_W + nt * 16, acc_w0[t], IN_W, wmma::mem_row_major);
			}
		}
		__syncthreads();
		for (int idx = tid; idx < W * IN_W; idx += 256) {
			atomicAdd(&dW0_acc[idx], f_smem[idx]);
		}
	}
}

__global__ void finalize_3wgrad_half(
	const uint32_t n0, const uint32_t n1, const uint32_t n2,
	const float* __restrict__ acc0, const float* __restrict__ acc1, const float* __restrict__ acc2,
	__half* __restrict__ D0, __half* __restrict__ D1, __half* __restrict__ D2,
	const float beta
) {
	const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
	if (i < n0) {
		D0[i] = __float2half(beta == 0.0f ? acc0[i] : (acc0[i] + beta * __half2float(D0[i])));
	} else if (i < n0 + n1) {
		const uint32_t j = i - n0;
		D1[j] = __float2half(beta == 0.0f ? acc1[j] : (acc1[j] + beta * __half2float(D1[j])));
	} else if (i < n0 + n1 + n2) {
		const uint32_t j = i - n0 - n1;
		D2[j] = __float2half(beta == 0.0f ? acc2[j] : (acc2[j] + beta * __half2float(D2[j])));
	}
}

template <typename T>
bool try_mlp64_2h_fused_bwd_wgrad(
	cudaStream_t stream,
	Activation activation,
	const GPUMatrixDynamic<T>& dL_doutput,
	const GPUMatrix<T>& h0,
	const GPUMatrix<T>& h1,
	const GPUMatrixDynamic<T>& input,
	const GPUMatrix<T, RM>& W0,
	const GPUMatrix<T, RM>& W1,
	const GPUMatrix<T, RM>& Wout,
	GPUMatrixDynamic<T>* dL_dinput,
	GPUMatrix<T, RM>& dW0,
	GPUMatrix<T, RM>& dW1,
	GPUMatrix<T, RM>& dWout,
	GradientMode param_gradients_mode
) {
	return false;
}

template <>
bool try_mlp64_2h_fused_bwd_wgrad<__half>(
	cudaStream_t stream,
	Activation activation,
	const GPUMatrixDynamic<__half>& dL_doutput,
	const GPUMatrix<__half>& h0,
	const GPUMatrix<__half>& h1,
	const GPUMatrixDynamic<__half>& input,
	const GPUMatrix<__half, RM>& W0,
	const GPUMatrix<__half, RM>& W1,
	const GPUMatrix<__half, RM>& Wout,
	GPUMatrixDynamic<__half>* dL_dinput,
	GPUMatrix<__half, RM>& dW0,
	GPUMatrix<__half, RM>& dW1,
	GPUMatrix<__half, RM>& dWout,
	GradientMode param_gradients_mode
) {
	const uint32_t K = dL_doutput.n();
	const uint32_t in_w = input.m();
	if (K == 0u || (K % 128u) != 0u || dL_doutput.m() != 16u) return false;
	if (in_w != 32u && in_w != 48u && in_w != 64u) return false;
	if ((dL_doutput.stride() % 8u) != 0u || (input.stride() % 8u) != 0u) return false;
	if ((((uintptr_t)dL_doutput.data() & 15u) != 0u) || (((uintptr_t)input.data() & 15u) != 0u)) return false;
	if (dL_dinput && (((dL_dinput->stride() % 8u) != 0u) || (((uintptr_t)dL_dinput->data() & 15u) != 0u))) return false;
	if (activation != Activation::LeakyReLU && activation != Activation::ReLU && activation != Activation::None) return false;

	const bool dout_rm = dL_doutput.layout() == RM;
	const bool in_rm = input.layout() == RM;
	const bool has_din = dL_dinput != nullptr;
	const bool din_rm = has_din && dL_dinput->layout() == RM;
	const bool do_wgrad = param_gradients_mode != GradientMode::Ignore;

	if (!has_din && !do_wgrad) return true;

	const uint32_t n0 = 64u * in_w;
	const uint32_t n1 = 64u * 64u;
	const uint32_t n2 = 16u * 64u;
	GPUMemoryArena::Allocation acc_alloc;
	float *acc0 = nullptr, *acc1 = nullptr, *acc2 = nullptr;
	if (do_wgrad) {
		acc_alloc = allocate_workspace(stream, (n0 + n1 + n2) * sizeof(float));
		acc0 = (float*)acc_alloc.data();
		acc1 = acc0 + n0;
		acc2 = acc1 + n1;
		CUDA_CHECK_THROW(cudaMemsetAsync(acc0, 0, (n0 + n1 + n2) * sizeof(float), stream));
	}

	const uint32_t n_blocks = std::min(256u, K / 128u);
	constexpr int shmem = 2 * 128 * 72 * sizeof(__half);
	const uint32_t din_stride = has_din ? dL_dinput->stride() : 0u;
	__half* din_ptr = has_din ? dL_dinput->data() : nullptr;

	auto dispatch_act = [&](auto in_w_tag, auto dout_rm_tag, auto in_rm_tag, auto din_rm_tag, auto din_tag, auto wgrad_tag) {
		constexpr int IW = decltype(in_w_tag)::value;
		constexpr bool DRM = decltype(dout_rm_tag)::value;
		constexpr bool IRM = decltype(in_rm_tag)::value;
		constexpr bool XRM = decltype(din_rm_tag)::value;
		constexpr bool CD = decltype(din_tag)::value;
		constexpr bool CW = decltype(wgrad_tag)::value;
		auto run_k = [&](auto act_tag) {
			constexpr Activation ACT = decltype(act_tag)::value;
			auto* k = mlp64_2h_fused_bwd_wgrad<ACT, IW, DRM, IRM, XRM, CD, CW>;
			check_shmem_error(cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, shmem));
			k<<<n_blocks, 256, shmem, stream>>>(
				dL_doutput.data(), h0.data(), h1.data(), input.data(),
				W0.data(), W1.data(), Wout.data(),
				din_ptr, acc0, acc1, acc2,
				K, dL_doutput.stride(), input.stride(), din_stride
			);
		};
		if (activation == Activation::LeakyReLU) run_k(std::integral_constant<Activation, Activation::LeakyReLU>{});
		else if (activation == Activation::ReLU) run_k(std::integral_constant<Activation, Activation::ReLU>{});
		else run_k(std::integral_constant<Activation, Activation::None>{});
	};

	bool dispatched = false;
	if (do_wgrad) {
		if (in_w == 32u &&  dout_rm &&  in_rm &&  has_din &&  din_rm) { dispatch_act(std::integral_constant<int, 32>{}, std::true_type{},  std::true_type{}, std::true_type{}, std::true_type{},  std::true_type{}); dispatched = true; }
		else if (in_w == 32u && !dout_rm &&  in_rm &&  has_din &&  din_rm) { dispatch_act(std::integral_constant<int, 32>{}, std::false_type{}, std::true_type{}, std::true_type{}, std::true_type{},  std::true_type{}); dispatched = true; }
		else if (in_w == 48u && !dout_rm &&  in_rm &&  has_din &&  din_rm) { dispatch_act(std::integral_constant<int, 48>{}, std::false_type{}, std::true_type{}, std::true_type{}, std::true_type{},  std::true_type{}); dispatched = true; }
		else if (in_w == 48u && !dout_rm &&  in_rm && !has_din)            { dispatch_act(std::integral_constant<int, 48>{}, std::false_type{}, std::true_type{}, std::true_type{}, std::false_type{}, std::true_type{}); dispatched = true; }
		else if (in_w == 32u && !dout_rm &&  in_rm && !has_din)            { dispatch_act(std::integral_constant<int, 32>{}, std::false_type{}, std::true_type{}, std::true_type{}, std::false_type{}, std::true_type{}); dispatched = true; }
		else if (in_w == 32u &&  dout_rm &&  in_rm && !has_din)            { dispatch_act(std::integral_constant<int, 32>{}, std::true_type{},  std::true_type{}, std::true_type{}, std::false_type{}, std::true_type{}); dispatched = true; }
		else if (in_w == 64u && !dout_rm &&  in_rm &&  has_din &&  din_rm) { dispatch_act(std::integral_constant<int, 64>{}, std::false_type{}, std::true_type{}, std::true_type{}, std::true_type{},  std::true_type{}); dispatched = true; }
		else if (in_w == 64u && !dout_rm &&  in_rm && !has_din)            { dispatch_act(std::integral_constant<int, 64>{}, std::false_type{}, std::true_type{}, std::true_type{}, std::false_type{}, std::true_type{}); dispatched = true; }
	}
	if (!dispatched) return false;

	if (do_wgrad) {
		const float beta = param_gradients_mode == GradientMode::Accumulate ? 1.0f : 0.0f;
		finalize_3wgrad_half<<<div_round_up(n0 + n1 + n2, 256u), 256, 0, stream>>>(
			n0, n1, n2, acc0, acc1, acc2, dW0.data(), dW1.data(), dWout.data(), beta
		);
	}
	return true;
}

template <uint32_t WIDTH, uint32_t N_ITERS, typename OUT_T, typename INPUT_LAYOUT>
__device__ void threadblock_input_layer_forward_dynamic(Activation activation, __half* __restrict__ act_shmem, const __half* __restrict__ input_threadblock, const __half* __restrict__ weights_this_layer, OUT_T* __restrict__ out_intermediate_threadblock_this_layer, const uint32_t in_width, const uint32_t batch_size) {
	// act_shmem contains the intermediate activations (shared memory) of the thread block's chunk of the batch
	// input_threadblock points to the thread block's chunk of the input batch in global memory
	// weights_this_layer points to the weight matrix of the current layer
	// out_intermediate_threadblock_this_layer points to the location where intermediate activations produced by the thread block should be written to.
	//                  Can be nullptr if nothing should be written.
	// in_width is the dynamic width of the input layer

	constexpr uint32_t SKEW = WIDTH % 16 == 0 ? 8 : 0;
	constexpr uint32_t INPUT_SKEW = 8;
	constexpr uint32_t N_BLOCKS = WIDTH / 16;

	using namespace nvcuda;

	// Fragments
	wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, INPUT_LAYOUT> act_frag;
	wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::col_major> weights_frag;
	wmma::fragment<wmma::accumulator, 16, 16, 16, OUT_T> result_frag[N_ITERS];

	// Indices
	const uint32_t li = threadIdx.x; // index in warp ("lane index")
	const uint32_t wi = threadIdx.y; // index in block ("warp index")

	const uint32_t lane_offset = (8 * li) % WIDTH;
	const uint32_t row = (8 * li + wi * 8 * 32) / WIDTH;

	const uint32_t weights_col = 16 * wi;

	__half* __restrict__ weights_shmem = act_shmem + 16 * (in_width + INPUT_SKEW);

	// Load input weight matrix (fits completely into shared memory)
	// Each thread can load 8 fp16 elements (16 bytes) at once; we have N_BLOCKS warps
	const uint32_t n_elems_per_load = N_BLOCKS * 32 * 8;
	const uint32_t thread_elem_idx = (li + wi * 32) * 8;

	const uint32_t n_elems_b = WIDTH * in_width;

	TCNN_PRAGMA_UNROLL
	for (uint32_t idx = thread_elem_idx; idx < n_elems_b; idx += n_elems_per_load) {
		const uint32_t idx_skewed = idx + idx / in_width * INPUT_SKEW;
		*(int4*)&weights_shmem[idx_skewed] = *(int4*)&weights_this_layer[idx];
	}

	const uint32_t n_tensor_ops = in_width / 16;

	if (std::is_same<INPUT_LAYOUT, wmma::col_major>::value) {
		__syncthreads();
	}

	TCNN_PRAGMA_UNROLL
	for (uint32_t l = 0; l < N_ITERS; ++l) {
		if (std::is_same<INPUT_LAYOUT, wmma::row_major>::value) {
			// Load chunk of inputs into shmem.
			// This is faster than loading it from gmem directly, even though it is only used once.
			// (Possibly due to latency hiding through staging.)
			const uint32_t n_elems_a = 16 * in_width;

			TCNN_PRAGMA_UNROLL
			for (uint32_t idx = thread_elem_idx; idx < n_elems_a; idx += n_elems_per_load) {
				const uint32_t idx_skewed = idx + idx / in_width * INPUT_SKEW;
				*(int4*)&act_shmem[idx_skewed] = *(int4*)&input_threadblock[l * n_elems_a + idx];
			}

			__syncthreads();
		}

		wmma::fill_fragment(result_frag[l], 0.0f);
		TCNN_PRAGMA_UNROLL
		for (uint32_t i = 0; i < n_tensor_ops; ++i) {
			// Load chunk of inputs and weights from shared memory and multiply them
			if (std::is_same<INPUT_LAYOUT, wmma::row_major>::value) {
				wmma::load_matrix_sync(act_frag, act_shmem + 16 * i, in_width + INPUT_SKEW);
			} else {
				wmma::load_matrix_sync(act_frag, input_threadblock + 16 * i * batch_size + 16 * l, batch_size);
			}
			wmma::load_matrix_sync(weights_frag, weights_shmem + 16 * i + weights_col * (in_width + INPUT_SKEW), in_width + INPUT_SKEW);
			wmma::mma_sync(result_frag[l], act_frag, weights_frag, result_frag[l]);
		}

		if (std::is_same<INPUT_LAYOUT, wmma::row_major>::value) {
			__syncthreads();
		}

		warp_activation<__half>(activation, result_frag[l], result_frag[l]);
	}

	if (std::is_same<INPUT_LAYOUT, wmma::col_major>::value) {
		__syncthreads();
	}

	TCNN_PRAGMA_UNROLL
	for (uint32_t l = 0; l < N_ITERS; ++l) {
		wmma::store_matrix_sync(act_shmem + weights_col + (16 * l) * (WIDTH + SKEW), result_frag[l], WIDTH + SKEW, wmma::mem_row_major);
	}

	if (out_intermediate_threadblock_this_layer != nullptr) {
		__syncthreads();

		TCNN_PRAGMA_UNROLL
		for (uint32_t i = 0; i < N_ITERS; ++i) {
			*(int4*)&out_intermediate_threadblock_this_layer[lane_offset + (row + 16 * i) * WIDTH] = *(int4*)&act_shmem[lane_offset + (row + 16 * i) * (WIDTH + SKEW)];
		}
	}
}

template <uint32_t WIDTH, uint32_t N_ITERS, typename OUT_T>
__device__ void threadblock_last_layer_forward(Activation activation, __half* __restrict__ act_shmem, const __half* __restrict__ weights_this_layer, OUT_T* __restrict__ out, const uint32_t output_stride, const nvcuda::wmma::layout_t output_layout) {
	// act_shmem contains the intermediate activations (shared memory) of the thread block's chunk of the batch
	// weights_this_layer points to the weight matrix of the current layer
	// out points to the location where the result produced by the thread block should be written to.
	//   Can be nullptr if nothing should be written.

	constexpr uint32_t SKEW = WIDTH % 16 == 0 ? 8 : 0;
	constexpr uint32_t N_BLOCKS = WIDTH / 16;

	using namespace nvcuda;

	// Fragments
	wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> act_frag;
	wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::col_major> weights_frag[N_BLOCKS];
	wmma::fragment<wmma::accumulator, 16, 16, 16, OUT_T> result_frag;

	// Indices
	const uint32_t li = threadIdx.x; // index in warp ("lane index")
	const uint32_t wi = threadIdx.y; // index in block ("warp index")

	__half* __restrict__ weights_shmem = act_shmem + N_ITERS * 16 * (WIDTH + SKEW);

	const uint32_t weights_row = (8 * li) % WIDTH;
	const uint32_t weights_col = (8 * li + 8 * 32 * wi) / WIDTH;

	// Load weight matrix into shared memory for the last multiplication.
	// Loading into shared memory as opposed to directly into registers is faster
	// because unlike in the previous layers, each warp uses the same entries of the weight matrix.
	*(int4*)&weights_shmem[weights_row + weights_col * (WIDTH + SKEW)] = *(int4*)&weights_this_layer[weights_row + weights_col * WIDTH];

	__syncthreads();

	TCNN_PRAGMA_UNROLL
	for (uint32_t i = 0; i < N_BLOCKS; ++i)
		wmma::load_matrix_sync(weights_frag[i], weights_shmem + 16 * i, WIDTH + SKEW);

	// Perform last layer by parallelizing over iters
	for (uint32_t idx = wi; idx < N_ITERS; idx += N_BLOCKS) {
		wmma::fill_fragment(result_frag, 0.0f);
		TCNN_PRAGMA_UNROLL
		for (uint32_t i = 0; i < N_BLOCKS; ++i) {
			// Load a chunk of intermediate activations from shared memory and multiply with chunk of the weight matrix
			wmma::load_matrix_sync(act_frag, act_shmem + 16 * i + (16 * idx) * (WIDTH + SKEW), WIDTH + SKEW);
			wmma::mma_sync(result_frag, act_frag, weights_frag[i], result_frag);
		}

		warp_activation<__half>(activation, result_frag, result_frag);

		if (output_layout == wmma::mem_row_major) {
			wmma::store_matrix_sync(out + idx * 16 * output_stride, result_frag, output_stride, output_layout);
		} else {
			wmma::store_matrix_sync(out + idx * 16, result_frag, output_stride, output_layout);
		}
	}
}

template <uint32_t WIDTH, uint32_t N_ITERS>
__device__ void threadblock_write_output_static(const __half* __restrict__ act_shmem, __half* __restrict__ output_threadblock) {
	// output_threadblock will be filled by the thread block's act_shmem

	constexpr uint32_t SKEW = WIDTH % 16 == 0 ? 8 : 0;

	// Indices
	const uint32_t li = threadIdx.x; // index in warp ("lane index")
	const uint32_t wi = threadIdx.y; // index in block ("warp index")

	const uint32_t lane_offset = (8 * li) % WIDTH;
	const uint32_t row = (8 * li + wi * 8 * 32) / WIDTH;

	__syncthreads();

	TCNN_PRAGMA_UNROLL
	for (uint32_t i = 0; i < N_ITERS; ++i) {
		*(int4*)&output_threadblock[lane_offset + (row + 16 * i) * WIDTH] = *(int4*)&act_shmem[lane_offset + (row + 16 * i) * (WIDTH + SKEW)];
	}
}

template <uint32_t WIDTH, uint32_t N_ITERS, typename OUT_T, Activation ACTIVATION, bool INFERENCE>
__global__ void kernel_mlp_fused(const Activation output_activation, const __half* __restrict__ input, const __half* __restrict__ weights, OUT_T* __restrict__ out_intermediate, OUT_T* __restrict__ out, const uint32_t output_stride, const uint32_t batch_size, const uint32_t in_width, const uint32_t out_width, const uint32_t n_hidden_matmuls, const nvcuda::wmma::layout_t input_layout, const nvcuda::wmma::layout_t output_layout) {
	// `input` points to the input matrix. Can be any width.
	// `weights` points to the weight matrices (contiguous in memory).
	// `out_intermediate` points to the memory where intermediate activations should be written. When performing inference, a value of nullptr is expected (intermediate results are not written).
	// `out` points to the memory where the network output should be written. (Output width is assumed to be 16 neurons.)

	// Commented out due to isolated strange side-effects on Windows
	// if (INFERENCE) {
	// 	assert(out_intermediate == nullptr);
	// } else {
	// 	assert(out_intermediate);
	// }

	// Shared memory contains the intermediate activations of blockDim.y*16 elements.
	// In some cases, it also contains the weight matrix for the first and last layer.
	extern __shared__ __half shmem[];
	__half* act_shmem = shmem;

	// Each block computes exactly one 16-element chunk of the batch.
	const uint32_t elem_idx = 16 * blockIdx.x * N_ITERS;

	// First layer
	if (input_layout == nvcuda::wmma::mem_col_major || in_width != WIDTH) {
		if (input_layout == nvcuda::wmma::mem_row_major) {
			threadblock_input_layer_forward_dynamic<WIDTH, N_ITERS, OUT_T, nvcuda::wmma::row_major>(ACTIVATION, act_shmem, input + elem_idx * in_width, weights, !INFERENCE ? (out_intermediate + elem_idx * WIDTH) : nullptr, in_width, batch_size);
		} else {
			threadblock_input_layer_forward_dynamic<WIDTH, N_ITERS, OUT_T, nvcuda::wmma::col_major>(ACTIVATION, act_shmem, input + elem_idx, weights, !INFERENCE ? (out_intermediate + elem_idx * WIDTH) : nullptr, in_width, batch_size);
		}
	} else {
		// If the input has the same width & layout as the hidden layers, we can simply use the network's regular layer routine (with static size)
		// instead of using the slower dynamic input layer routine.
		threadblock_load_input_static<WIDTH, N_ITERS>(act_shmem, input + elem_idx * WIDTH);
		threadblock_layer<WIDTH, N_ITERS, OUT_T>(ACTIVATION, act_shmem, weights, !INFERENCE ? (out_intermediate + elem_idx * WIDTH) : nullptr);
	}

	const uint32_t first_weights_stride = WIDTH * in_width;
	const uint32_t weights_stride = WIDTH * WIDTH;
	const uint32_t layer_stride = WIDTH * batch_size;

	// Hidden layers
	for (uint32_t k = 0; k < n_hidden_matmuls; ++k) {
		threadblock_layer<WIDTH, N_ITERS, OUT_T>(ACTIVATION, act_shmem, weights + first_weights_stride + weights_stride * k, !INFERENCE ? (out_intermediate + layer_stride * (k + 1) + elem_idx * WIDTH) : nullptr);
	}

	if (out_width > 16) {
		// In the forward pass, intermediate activations are already written out.
		if (INFERENCE) {
			threadblock_write_output_static<WIDTH, N_ITERS>(act_shmem, out_intermediate + elem_idx * WIDTH);
		}
	} else if (out) {
		// Last layer
		if (output_layout == nvcuda::wmma::mem_row_major) {
			threadblock_last_layer_forward<WIDTH, N_ITERS, OUT_T>(output_activation, act_shmem, weights + first_weights_stride + weights_stride * n_hidden_matmuls, out + elem_idx * output_stride, output_stride, output_layout);
		} else {
			threadblock_last_layer_forward<WIDTH, N_ITERS, OUT_T>(output_activation, act_shmem, weights + first_weights_stride + weights_stride * n_hidden_matmuls, out + elem_idx, output_stride, output_layout);
		}
	}
}

template <uint32_t WIDTH, typename T, Activation ACTIVATION, bool INFERENCE>
std::enable_if_t<!std::is_same<__half, T>::value> mlp_fused_forward(
	cudaStream_t stream,
	Activation output_activation,
	const GPUMatrix<T, RM>& weights,
	const GPUMatrixDynamic<T>& input,
	GPUMatrix<T>& output_intermediate,
	GPUMatrixDynamic<T>* output,
	const uint32_t n_hidden_layers
) {
	throw std::runtime_error{"The fully fused forward pass only supports __half precision."};
}

template <uint32_t WIDTH, typename T, Activation ACTIVATION, bool INFERENCE>
std::enable_if_t<std::is_same<__half, T>::value> mlp_fused_forward(
	cudaStream_t stream,
	Activation output_activation,
	const GPUMatrix<T, RM>& weights,
	const GPUMatrixDynamic<T>& input,
	GPUMatrix<T>& output_intermediate,
	GPUMatrixDynamic<T>* output,
	const uint32_t n_hidden_layers
) {
	const uint32_t batch_size = input.cols();
	const uint32_t in_width = input.rows();

	constexpr uint32_t SKEW = WIDTH % 16 == 0 ? 8 : 0; // <- always going to be 8 as we only support multiple-of-16 widths
	constexpr uint32_t INPUT_SKEW = 8; // <- likewise with inputs
	constexpr uint32_t N_BLOCK_ROWS = WIDTH / 16;

	static_assert(WIDTH % 16 == 0, "Width must be a multiply of 16.");

	CHECK_THROW(in_width % 16 == 0);
	CHECK_THROW(weights.rows() == WIDTH);
	CHECK_THROW(weights.cols() % 16 == 0);
	CHECK_THROW(output_intermediate.cols() == batch_size);
	CHECK_THROW(!output || output->cols() == batch_size);
	CHECK_THROW(input.layout() == RM || input.stride() == input.m());

	const uint32_t N_ITERS = WIDTH >= 256 ? 2 : 8;

	if (batch_size % (16 * N_ITERS) != 0) {
		throw std::runtime_error{fmt::format("Batch size must be a multiple of {}.", 16 * N_ITERS)};
	}

	const dim3 threads = { 32u, N_BLOCK_ROWS, 1 }; // 32 threads = 1 warp, N_BLOCK_ROWS warps per block for 16 rows, up to 2x 8 warps can share input (does not help vs. 1)

	uint32_t n_elems_per_block = 16 * N_ITERS;
	uint32_t n_blocks = div_round_up(batch_size, n_elems_per_block);

	size_t shmem_size = sizeof(__half) * (16 + 16 * N_ITERS) * (WIDTH + SKEW); // 16*WIDTH rows of weights (for the last layer; others are in registers only) + 16*WIDTH*N_ITERS rows of intermediate activations
	if (in_width != WIDTH || input.layout() == RM) {
		// If the input width is dynamic, the input weight matrix as well as part of the input will live in extra shared memory
		shmem_size = std::max(shmem_size, sizeof(__half) * (WIDTH + 16) * (in_width + INPUT_SKEW));
	}

	const dim3 blocks = { n_blocks, 1u, 1u };

	check_shmem_error(cudaFuncSetAttribute(kernel_mlp_fused<WIDTH, N_ITERS, __half, ACTIVATION, INFERENCE>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)shmem_size));
	kernel_mlp_fused<WIDTH, N_ITERS, __half, ACTIVATION, INFERENCE><<<blocks, threads, shmem_size, stream>>>(
		output_activation,
		input.data(),
		weights.data(),
		output_intermediate.data(),
		output ? output->data() : nullptr,
		output ? output->stride() : 0,
		batch_size,
		in_width,
		output ? output->rows() : 0,
		n_hidden_layers,
		// The kernels operate with transposed layouts compared with the MLP code
		input.layout() == RM ? nvcuda::wmma::mem_col_major : nvcuda::wmma::mem_row_major,
		output && output->layout() == RM ? nvcuda::wmma::mem_col_major : nvcuda::wmma::mem_row_major
	);
}

template <typename T, uint32_t WIDTH>
FullyFusedMLP<T, WIDTH>::FullyFusedMLP(
	uint32_t input_width,
	uint32_t output_width,
	uint32_t n_hidden_layers,
	Activation activation,
	Activation output_activation
) :
m_input_width{input_width},
m_network_width{WIDTH},
m_output_width{output_width},
m_n_hidden_layers{n_hidden_layers},
m_activation{activation},
m_output_activation{output_activation}
{
	if (m_n_hidden_layers <= 0) {
		throw std::runtime_error("FullyFusedMLP requires at least 1 hidden layer (3 layers in total).");
	}

	m_n_hidden_matmuls = n_hidden_layers-1;

	m_padded_output_width = next_multiple(m_output_width, REQUIRED_ALIGNMENT());

	// Create matrices related to weights
	m_weight_matrices.emplace_back(nullptr, m_network_width, m_input_width);
	m_weight_matrices_inference.emplace_back(nullptr, m_network_width, m_input_width);
	m_gradient_matrices.emplace_back(nullptr, m_network_width, m_input_width);

	for (uint32_t i = 0; i < m_n_hidden_matmuls; ++i) {
		m_weight_matrices.emplace_back(nullptr, m_network_width, m_network_width);
		m_weight_matrices_inference.emplace_back(nullptr, m_network_width, m_network_width);
		m_gradient_matrices.emplace_back(nullptr, m_network_width, m_network_width);
	}

	m_weight_matrices.emplace_back(nullptr, m_padded_output_width, m_network_width);
	m_weight_matrices_inference.emplace_back(nullptr, m_padded_output_width, m_network_width);
	m_gradient_matrices.emplace_back(nullptr, m_padded_output_width, m_network_width);

	// Determine total number of memory entries and set it
	m_total_n_params = 0;
	for (const auto& m : m_weight_matrices) {
		m_total_n_params += m.n_elements();
	}
}

#if !defined(TCNN_NO_FWD_BWD)
template <typename T, uint32_t WIDTH>
void FullyFusedMLP<T, WIDTH>::inference_mixed_precision_impl(cudaStream_t stream, const GPUMatrixDynamic<T>& input, GPUMatrixDynamic<T>& output, bool use_inference_params) {
	// Make sure our temporary buffers have the correct size for the given batch size
	uint32_t batch_size = input.n();

	GPUMatrix<T> inference_tmp = m_output_width > 16 ? GPUMatrix<T>{m_network_width, batch_size, stream} : GPUMatrix<T>{nullptr, m_network_width, batch_size};

	// ASSUMPTION: weight matrices are contiguous in memory
	switch (m_activation) {
		case Activation::None:        mlp_fused_forward<WIDTH, T, Activation::None, true>(       stream, m_output_activation, input_weight_matrix(use_inference_params), input, inference_tmp, &output, m_n_hidden_matmuls); break;
		case Activation::Exponential: mlp_fused_forward<WIDTH, T, Activation::Exponential, true>(stream, m_output_activation, input_weight_matrix(use_inference_params), input, inference_tmp, &output, m_n_hidden_matmuls); break;
		case Activation::Sigmoid:     mlp_fused_forward<WIDTH, T, Activation::Sigmoid, true>(    stream, m_output_activation, input_weight_matrix(use_inference_params), input, inference_tmp, &output, m_n_hidden_matmuls); break;
		case Activation::ReLU:        mlp_fused_forward<WIDTH, T, Activation::ReLU, true>(       stream, m_output_activation, input_weight_matrix(use_inference_params), input, inference_tmp, &output, m_n_hidden_matmuls); break;
		case Activation::LeakyReLU:   mlp_fused_forward<WIDTH, T, Activation::LeakyReLU, true>(  stream, m_output_activation, input_weight_matrix(use_inference_params), input, inference_tmp, &output, m_n_hidden_matmuls); break;
		case Activation::Squareplus:  mlp_fused_forward<WIDTH, T, Activation::Squareplus, true>( stream, m_output_activation, input_weight_matrix(use_inference_params), input, inference_tmp, &output, m_n_hidden_matmuls); break;
		case Activation::Softplus:    mlp_fused_forward<WIDTH, T, Activation::Softplus, true>(   stream, m_output_activation, input_weight_matrix(use_inference_params), input, inference_tmp, &output, m_n_hidden_matmuls); break;
		case Activation::Tanh:        mlp_fused_forward<WIDTH, T, Activation::Tanh, true>(       stream, m_output_activation, input_weight_matrix(use_inference_params), input, inference_tmp, &output, m_n_hidden_matmuls); break;
		default: throw std::runtime_error{"Unsupported activation."};
	}

	// If we have more than 16 output dimensions, these will be taken care of by CUTLASS rather than
	// the fully fused kernel (which will have written out the second-to-last layer activations).
	if (m_output_width > 16) {
		fc_multiply<LastLayer>(stream, output_weight_matrix(use_inference_params), inference_tmp, output, m_output_activation);
	}
}

template <typename T, uint32_t WIDTH>
std::unique_ptr<Context> FullyFusedMLP<T, WIDTH>::forward_impl(cudaStream_t stream, const GPUMatrixDynamic<T>& input, GPUMatrixDynamic<T>* output, bool use_inference_params, bool prepare_input_gradients) {
	// Make sure our temporary buffers have the correct size for the given batch size
	uint32_t batch_size = input.n();
	auto forward = allocate_forward_buffers(stream, batch_size);

	// ASSUMPTION: weight matrices & forward_tmp matrices are contiguous in memory
	switch (m_activation) {
		case Activation::None:        mlp_fused_forward<WIDTH, T, Activation::None, false>(       stream, m_output_activation, input_weight_matrix(use_inference_params), input, forward->hidden.at(0), output, m_n_hidden_matmuls); break;
		case Activation::Exponential: mlp_fused_forward<WIDTH, T, Activation::Exponential, false>(stream, m_output_activation, input_weight_matrix(use_inference_params), input, forward->hidden.at(0), output, m_n_hidden_matmuls); break;
		case Activation::Sigmoid:     mlp_fused_forward<WIDTH, T, Activation::Sigmoid, false>(    stream, m_output_activation, input_weight_matrix(use_inference_params), input, forward->hidden.at(0), output, m_n_hidden_matmuls); break;
		case Activation::ReLU:        mlp_fused_forward<WIDTH, T, Activation::ReLU, false>(       stream, m_output_activation, input_weight_matrix(use_inference_params), input, forward->hidden.at(0), output, m_n_hidden_matmuls); break;
		case Activation::LeakyReLU:   mlp_fused_forward<WIDTH, T, Activation::LeakyReLU, false>(  stream, m_output_activation, input_weight_matrix(use_inference_params), input, forward->hidden.at(0), output, m_n_hidden_matmuls); break;
		case Activation::Squareplus:  mlp_fused_forward<WIDTH, T, Activation::Squareplus, false>( stream, m_output_activation, input_weight_matrix(use_inference_params), input, forward->hidden.at(0), output, m_n_hidden_matmuls); break;
		case Activation::Softplus:    mlp_fused_forward<WIDTH, T, Activation::Softplus, false>(   stream, m_output_activation, input_weight_matrix(use_inference_params), input, forward->hidden.at(0), output, m_n_hidden_matmuls); break;
		case Activation::Tanh:        mlp_fused_forward<WIDTH, T, Activation::Tanh, false>(       stream, m_output_activation, input_weight_matrix(use_inference_params), input, forward->hidden.at(0), output, m_n_hidden_matmuls); break;
		default: throw std::runtime_error{"Unsupported activation."};
	}

	// If we have more than 16 output dimensions, these will be taken care of by CUTLASS rather than
	// the fully fused kernel (which will have written out the second-to-last layer activations).
	if (output && m_output_width > 16) {
		fc_multiply<LastLayer>(stream, output_weight_matrix(use_inference_params), forward->hidden.back(), *output, m_output_activation);
	}

	return forward;
}

template <typename T, uint32_t WIDTH>
void FullyFusedMLP<T, WIDTH>::backward_impl(
	cudaStream_t stream,
	const Context& ctx,
	const GPUMatrixDynamic<T>& input,
	const GPUMatrixDynamic<T>& output,
	const GPUMatrixDynamic<T>& dL_doutput,
	GPUMatrixDynamic<T>* dL_dinput,
	bool use_inference_params,
	GradientMode param_gradients_mode
) {
	// Make sure our temporary buffers have the correct size for the given batch size
	uint32_t batch_size = dL_doutput.n();

	const auto& forward = dynamic_cast<const ForwardContext&>(ctx);

	// Fast single-pass path for 2-hidden-layer 64-wide MLPs: avoids allocating/writing backward_tmp.
	if (WIDTH == 64 && m_n_hidden_matmuls == 1 && m_output_width <= 16 && m_output_activation == Activation::None) {
		if (try_mlp64_2h_fused_bwd_wgrad<T>(
			stream,
			m_activation,
			dL_doutput,
			forward.hidden.at(0),
			forward.hidden.at(1),
			input,
			input_weight_matrix(use_inference_params),
			weight_matrix_at(use_inference_params, 0),
			output_weight_matrix(use_inference_params),
			dL_dinput,
			input_gradient_matrix(),
			gradient_matrix_at(0),
			output_gradient_matrix(),
			param_gradients_mode
		)) {
			return;
		}
	}

	// Use GPUMatrixBase::allocate_shared_memory to ensure the matrices occupy contiguous memory.
	// (Needed in the fully-fused kernels.)
	std::vector<GPUMatrix<T>> backward_tmp(num_forward_activations());
	for (uint32_t i = 0; i < num_forward_activations(); ++i) {
		backward_tmp[i].set_size_unsafe(m_network_width, batch_size);
	}
	auto backward_tmp_alloc = GPUMatrixBase::allocate_shared_memory(stream, backward_tmp);

	// Compute transfer of output activation in-place... it's treated specially for performance reasons
	GPUMatrixDynamic<T> backward_output_tmp;
	if (m_output_activation != Activation::None) {
		backward_output_tmp = {m_padded_output_width, batch_size, stream, dL_doutput.layout()};
		activation_backward_output_gpu(stream, dL_doutput.n_elements(), m_output_activation, output.data(), dL_doutput.data(), backward_output_tmp.data());
	}

	// Backprop
	// - weight_gradient.T = activation * output_gradient.T
	// - input_gradient = weights.T * output_gradient
	// - RELU: pre_activation_gradinet = post_activation_gradient if val > 0 else 0

	const float param_gradient_beta = param_gradients_mode == GradientMode::Accumulate ? 1.0f : 0.0f;

	std::vector<SyncedMultiStream> multi_streams;

	uint32_t split_k_factor = batch_size / std::min(1u << 12u, batch_size);

	const GPUMatrixDynamic<T>& tmp_dL_doutput = m_output_activation == Activation::None ? dL_doutput : backward_output_tmp;

	uint32_t tmp_idx = m_n_hidden_matmuls;
	uint32_t backward_tmp_idx = 0;

	GPUMemoryArena::Allocation wgrad_accum_alloc;
	float* wgrad_accum = nullptr;
	if (param_gradients_mode != GradientMode::Ignore && std::is_same<T, __half>::value && WIDTH == 64) {
		wgrad_accum_alloc = allocate_workspace(stream, 64 * 64 * sizeof(float));
		wgrad_accum = (float*)wgrad_accum_alloc.data();
	}

	// Output layer
	if (param_gradients_mode != GradientMode::Ignore) {
		if (!wgrad_accum || !try_wgrad_wmma<T>(stream, tmp_dL_doutput, forward.hidden.at(tmp_idx), output_gradient_matrix(), wgrad_accum, param_gradient_beta)) {
			multi_streams.emplace_back(stream, 2);
			fc_multiply_split_k<LastLayerK>(multi_streams.back().get(1), tmp_dL_doutput, forward.hidden.at(tmp_idx).transposed(), output_gradient_matrix(), split_k_factor, param_gradient_beta);
		}
	}

	// If the output width is larger than 16 dims, we use cutlass to backpropagate through the last layer
	// rather than fusing it with our kernel.
	if (m_output_width > 16) {
		fc_multiply<FullLayer>(stream, output_weight_matrix(use_inference_params).transposed(), tmp_dL_doutput, forward.hidden.at(tmp_idx), backward_tmp.at(backward_tmp_idx), m_activation, true);
	}

	// Fuse dL_dinput into kernel_mlp_fused_backward whenever in_width <= WIDTH (multiple of 16) and aligned,
	// supporting both RM and CM output layouts without re-reading backward_tmp from global memory.
	constexpr uint32_t FUSED_N_ITERS = WIDTH >= 256 ? 2 : 8;
	constexpr uint32_t FUSED_SKEW = WIDTH % 16 == 0 ? 8 : 0;
	const bool can_fuse_dL_dinput = dL_dinput && std::is_same<T, __half>::value &&
		dL_dinput->m() <= WIDTH && (dL_dinput->m() % 16u == 0u) &&
		(dL_dinput->stride() % 8u == 0u) && (((uintptr_t)dL_dinput->data() & 15u) == 0u) &&
		(dL_dinput->layout() == CM || (dL_dinput->m() * (16u * FUSED_N_ITERS + 8u) <= (16u * FUSED_N_ITERS) * (WIDTH + FUSED_SKEW)));
	auto dL_dinput_fused = can_fuse_dL_dinput ? dL_dinput : nullptr;

	// ASSUMPTION: weight matrices & forward_tmp matrices are contiguous in memory
	switch (m_activation) {
		case Activation::None:        mlp_fused_backward<WIDTH, T, Activation::None>(       stream, input_weight_matrix(use_inference_params), weight_matrix_at(use_inference_params, 0), tmp_dL_doutput, backward_tmp.at(backward_tmp_idx), forward.hidden.at(0), dL_dinput_fused, m_n_hidden_matmuls); break;
		case Activation::Exponential: mlp_fused_backward<WIDTH, T, Activation::Exponential>(stream, input_weight_matrix(use_inference_params), weight_matrix_at(use_inference_params, 0), tmp_dL_doutput, backward_tmp.at(backward_tmp_idx), forward.hidden.at(0), dL_dinput_fused, m_n_hidden_matmuls); break;
		case Activation::Sigmoid:     mlp_fused_backward<WIDTH, T, Activation::Sigmoid>(    stream, input_weight_matrix(use_inference_params), weight_matrix_at(use_inference_params, 0), tmp_dL_doutput, backward_tmp.at(backward_tmp_idx), forward.hidden.at(0), dL_dinput_fused, m_n_hidden_matmuls); break;
		case Activation::ReLU:        mlp_fused_backward<WIDTH, T, Activation::ReLU>(       stream, input_weight_matrix(use_inference_params), weight_matrix_at(use_inference_params, 0), tmp_dL_doutput, backward_tmp.at(backward_tmp_idx), forward.hidden.at(0), dL_dinput_fused, m_n_hidden_matmuls); break;
		case Activation::LeakyReLU:   mlp_fused_backward<WIDTH, T, Activation::LeakyReLU>(  stream, input_weight_matrix(use_inference_params), weight_matrix_at(use_inference_params, 0), tmp_dL_doutput, backward_tmp.at(backward_tmp_idx), forward.hidden.at(0), dL_dinput_fused, m_n_hidden_matmuls); break;
		case Activation::Squareplus:  mlp_fused_backward<WIDTH, T, Activation::Squareplus>( stream, input_weight_matrix(use_inference_params), weight_matrix_at(use_inference_params, 0), tmp_dL_doutput, backward_tmp.at(backward_tmp_idx), forward.hidden.at(0), dL_dinput_fused, m_n_hidden_matmuls); break;
		case Activation::Softplus:    mlp_fused_backward<WIDTH, T, Activation::Softplus>(   stream, input_weight_matrix(use_inference_params), weight_matrix_at(use_inference_params, 0), tmp_dL_doutput, backward_tmp.at(backward_tmp_idx), forward.hidden.at(0), dL_dinput_fused, m_n_hidden_matmuls); break;
		case Activation::Tanh:        mlp_fused_backward<WIDTH, T, Activation::Tanh>(       stream, input_weight_matrix(use_inference_params), weight_matrix_at(use_inference_params, 0), tmp_dL_doutput, backward_tmp.at(backward_tmp_idx), forward.hidden.at(0), dL_dinput_fused, m_n_hidden_matmuls); break;
		default: throw std::runtime_error{"Unsupported activation."};
	}

	tmp_idx -= 1;
	++backward_tmp_idx;

	// layers
	for (uint32_t i = 0; i < m_n_hidden_matmuls; ++i) {
		uint32_t matrix_idx = m_n_hidden_matmuls - i - 1;

		if (param_gradients_mode != GradientMode::Ignore) {
			if (!wgrad_accum || !try_wgrad_wmma<T>(stream, backward_tmp.at(backward_tmp_idx-1), forward.hidden.at(tmp_idx), gradient_matrix_at(matrix_idx), wgrad_accum, param_gradient_beta)) {
				multi_streams.emplace_back(stream, 2);
				fc_multiply_split_k<FullLayerK>(multi_streams.back().get(1), backward_tmp.at(backward_tmp_idx-1), forward.hidden.at(tmp_idx).transposed(), gradient_matrix_at(matrix_idx), split_k_factor, param_gradient_beta);
			}
		}

		tmp_idx -= 1;
		++backward_tmp_idx;
	}

	if (param_gradients_mode != GradientMode::Ignore) {
		if (!wgrad_accum || !try_wgrad_wmma<T>(stream, backward_tmp.at(backward_tmp_idx-1), input, input_gradient_matrix(), wgrad_accum, param_gradient_beta)) {
			multi_streams.emplace_back(stream, 2);
			fc_multiply_split_k<FullLayerK>(multi_streams.back().get(1), backward_tmp.at(backward_tmp_idx-1), input.transposed(), input_gradient_matrix(), split_k_factor, param_gradient_beta);
		}
	}

	// If requested and if the fully fused kernel didn't already take care of it, compute sensitivity of loss w.r.t. inputs
	if (dL_dinput && !dL_dinput_fused) {
		// TODO: optimization opportunity to only compute sensitivity w.r.t selected SUBSET of inputs. Useful for NFs, where conditional dims stay the same.
		fc_multiply<FullLayer>(stream, input_weight_matrix(use_inference_params).transposed(), backward_tmp.at(backward_tmp_idx-1), *dL_dinput);
	}
}
#endif // !defined(TCNN_NO_FWD_BWD)

template <typename T, uint32_t WIDTH>
std::unique_ptr<typename FullyFusedMLP<T, WIDTH>::ForwardContext> FullyFusedMLP<T, WIDTH>::allocate_forward_buffers(cudaStream_t stream, uint32_t batch_size) {
	auto forward = std::make_unique<ForwardContext>();

	// Use GPUMatrixBase::allocate_shared_memory to ensure the matrices occupy contiguous memory.
	// (Needed in the fully-fused kernels.)
	forward->hidden.resize(num_forward_activations());
	for (uint32_t i = 0; i < num_forward_activations(); ++i) {
		forward->hidden[i].set_size_unsafe(m_network_width, batch_size);
	}

	forward->alloc = GPUMatrixBase::allocate_shared_memory(stream, forward->hidden);

	return forward;
}

template <typename T, uint32_t WIDTH>
void FullyFusedMLP<T, WIDTH>::set_params_impl(T* params, T* inference_params, T* gradients) {
	size_t current_pos = 0;
	for (size_t i = 0; i < m_weight_matrices.size(); ++i) {
		m_weight_matrices[i].set_data_unsafe(params + current_pos);
		m_weight_matrices_inference[i].set_data_unsafe(inference_params + current_pos);
		m_gradient_matrices[i].set_data_unsafe(gradients + current_pos);
		current_pos += m_weight_matrices[i].n_elements();
	}
}

template <typename T, uint32_t WIDTH>
void FullyFusedMLP<T, WIDTH>::initialize_params(pcg32& rnd, float* params_full_precision, float scale) {
	// Construct weight matrices
	std::vector<GPUMatrix<float, RM>> weight_matrices_full_precision;
	weight_matrices_full_precision.emplace_back(params_full_precision, m_network_width, m_input_width);
	params_full_precision += weight_matrices_full_precision.back().n_elements();

	for (uint32_t i = 0; i < m_n_hidden_matmuls; ++i) {
		weight_matrices_full_precision.emplace_back(params_full_precision, m_network_width, m_network_width);
		params_full_precision += weight_matrices_full_precision.back().n_elements();
	}

	weight_matrices_full_precision.emplace_back(params_full_precision, m_padded_output_width, m_network_width);

	// Initialize matrices
	for (size_t i = 0; i < weight_matrices_full_precision.size(); ++i) {
		if (m_activation == Activation::Sine) {
			if (i == 0) {
				weight_matrices_full_precision[i].initialize_siren_uniform_first(rnd, scale);
			} else {
				weight_matrices_full_precision[i].initialize_siren_uniform(rnd, scale);
			}
		} else {
			weight_matrices_full_precision[i].initialize_xavier_uniform(rnd, scale);
		}
	}
}

template class FullyFusedMLP<network_precision_t, 128>;
template class FullyFusedMLP<network_precision_t, 64>;
template class FullyFusedMLP<network_precision_t, 32>;
template class FullyFusedMLP<network_precision_t, 16>;

}
