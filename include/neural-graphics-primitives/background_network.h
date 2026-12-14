/** @file   background_network.h
 *  @brief  NeRF++ background: a density NeRF over the 4D inverted-sphere
 *          parameterization, separate from the foreground SDF network.
 */

#pragma once

#include <neural-graphics-primitives/nerf_network.h>

namespace ngp {

static constexpr uint32_t BACKGROUND_POSITION_DIMS = 4;
static constexpr uint32_t BACKGROUND_DIRECTION_DIMS = 3;
static constexpr uint32_t BACKGROUND_INPUT_DIMS = BACKGROUND_POSITION_DIMS + BACKGROUND_DIRECTION_DIMS;

// Runs after the color network, which writes over the same output rows.
template <typename T>
__global__ void write_bg_density(
	const uint32_t batch_size,
	const T* __restrict__ density_out,
	const MatrixStrides density_stride,
	T* __restrict__ output,
	const MatrixStrides output_stride
) {
	const uint32_t i = threadIdx.x + blockIdx.x * blockDim.x;
	if (i >= batch_size) return;

	output[i * output_stride.col + 3 * output_stride.row] = density_out[i * density_stride.col];
}

// The color network already deposited dL/d(feature); row 3 adds the direct dL/d(density).
template <typename T>
__global__ void add_bg_density_gradient(
	const uint32_t batch_size,
	const T* __restrict__ dL_doutput,
	const MatrixStrides dL_doutput_stride,
	T* __restrict__ dL_ddensity_out,
	const MatrixStrides dL_ddensity_out_stride
) {
	const uint32_t i = threadIdx.x + blockIdx.x * blockDim.x;
	if (i >= batch_size) return;

	T* dst = dL_ddensity_out + i * dL_ddensity_out_stride.col;
	dst[0] = (T)((float)dst[0] + (float)dL_doutput[i * dL_doutput_stride.col + 3 * dL_doutput_stride.row]);
}

template <typename T>
class BackgroundNetwork : public Network<float, T> {
public:
	using json = nlohmann::json;

	// With n_latent_dims > 0, the input ends with the sample's image index; its latent from the
	// network's own table follows the dir encoding's output in the color network's input.
	BackgroundNetwork(uint32_t n_pos_dims, uint32_t n_dir_dims, uint32_t n_latent_dims, uint32_t n_images, const json& pos_encoding, const json& dir_encoding, const json& density_network, const json& rgb_network) : m_n_pos_dims{n_pos_dims}, m_n_dir_dims{n_dir_dims}, m_n_latent_dims{n_latent_dims}, m_n_images{n_images} {
		m_pos_encoding.reset(create_encoding<T>(n_pos_dims, pos_encoding, density_network.contains("otype") && (equals_case_insensitive(density_network["otype"], "FullyFusedMLP") || equals_case_insensitive(density_network["otype"], "MegakernelMLP")) ? 16u : 8u));

		uint32_t rgb_alignment = minimum_alignment(rgb_network);
		m_dir_encoding.reset(create_encoding<T>(n_dir_dims, dir_encoding, rgb_alignment));
		// The encoding's padding goes before the latent, so the color input stays aligned.
		m_dir_encoding->set_padded_output_width(next_multiple(m_dir_encoding->padded_output_width() + n_latent_dims, rgb_alignment) - n_latent_dims);

		json local_density_network_config = density_network;
		local_density_network_config["n_input_dims"] = m_pos_encoding->padded_output_width();
		if (!density_network.contains("n_output_dims")) {
			local_density_network_config["n_output_dims"] = 16;
		}
		m_density_network.reset(create_network<T>(local_density_network_config));

		m_rgb_network_input_width = next_multiple(m_density_network->padded_output_width() + m_dir_encoding->padded_output_width() + n_latent_dims, rgb_alignment);

		json local_rgb_network_config = rgb_network;
		local_rgb_network_config["n_input_dims"] = m_rgb_network_input_width;
		local_rgb_network_config["n_output_dims"] = 3;
		m_rgb_network.reset(create_network<T>(local_rgb_network_config));
	}

	virtual ~BackgroundNetwork() { }

	void inference_mixed_precision_impl(cudaStream_t stream, const GPUMatrixDynamic<float>& input, GPUMatrixDynamic<T>& output, bool use_inference_params = true) override {
		uint32_t batch_size = input.n();
		constexpr uint32_t MAX_INFERENCE_CHUNK = 1u << 19;
		if (batch_size > MAX_INFERENCE_CHUNK && input.layout() == tcnn::CM && output.layout() == tcnn::CM) {
			for (uint32_t offset = 0; offset < batch_size; offset += MAX_INFERENCE_CHUNK) {
				uint32_t chunk = std::min(MAX_INFERENCE_CHUNK, batch_size - offset);
				auto in_slice = input.slice_cols(offset, chunk);
				auto out_slice = output.slice_cols(offset, chunk);
				inference_mixed_precision_impl(stream, in_slice, out_slice, use_inference_params);
			}
			return;
		}

		GPUMatrixDynamic<T> density_network_input{m_pos_encoding->padded_output_width(), batch_size, stream, m_pos_encoding->preferred_output_layout()};
		GPUMatrixDynamic<T> rgb_network_input{m_rgb_network_input_width, batch_size, stream, m_dir_encoding->preferred_output_layout()};
		auto density_network_output = rgb_network_input.slice_rows(0, m_density_network->padded_output_width());
		auto dir_out = rgb_network_input.slice_rows(m_density_network->padded_output_width(), m_dir_encoding->padded_output_width());

		auto pos = input.slice_rows(0, m_pos_encoding->input_width());
		auto dir = input.slice_rows(m_n_pos_dims, m_n_dir_dims);

		m_pos_encoding->inference_mixed_precision(stream, pos, density_network_input, use_inference_params);
		m_density_network->inference_mixed_precision(stream, density_network_input, density_network_output, use_inference_params);
		m_dir_encoding->inference_mixed_precision(stream, dir, dir_out, use_inference_params);
		gather_latents(stream, input, rgb_network_input, use_inference_params);

		GPUMatrixDynamic<T> rgb_network_output{output.data(), m_rgb_network->padded_output_width(), batch_size, output.layout()};
		m_rgb_network->inference_mixed_precision(stream, rgb_network_input, rgb_network_output, use_inference_params);

		linear_kernel(write_bg_density<T>, 0, stream,
			batch_size,
			density_network_output.data(), strides_of(density_network_output),
			output.data(), strides_of(output)
		);
	}

	std::unique_ptr<Context> forward_impl(cudaStream_t stream, const GPUMatrixDynamic<float>& input, GPUMatrixDynamic<T>* output = nullptr, bool use_inference_params = false, bool prepare_input_gradients = false) override {
		uint32_t batch_size = input.n();

		auto forward = std::make_unique<ForwardContext>();

		forward->density_network_input = GPUMatrixDynamic<T>{m_pos_encoding->padded_output_width(), batch_size, stream, m_pos_encoding->preferred_output_layout()};
		forward->rgb_network_input = GPUMatrixDynamic<T>{m_rgb_network_input_width, batch_size, stream, m_dir_encoding->preferred_output_layout()};
		forward->density_network_output = forward->rgb_network_input.slice_rows(0, m_density_network->padded_output_width());
		auto dir_out = forward->rgb_network_input.slice_rows(m_density_network->padded_output_width(), m_dir_encoding->padded_output_width());

		auto pos = input.slice_rows(0, m_pos_encoding->input_width());
		auto dir = input.slice_rows(m_n_pos_dims, m_n_dir_dims);

		forward->pos_encoding_ctx = m_pos_encoding->forward(stream, pos, &forward->density_network_input, use_inference_params, prepare_input_gradients);
		forward->density_network_ctx = m_density_network->forward(stream, forward->density_network_input, &forward->density_network_output, use_inference_params, prepare_input_gradients);
		forward->dir_encoding_ctx = m_dir_encoding->forward(stream, dir, &dir_out, use_inference_params, prepare_input_gradients);
		gather_latents(stream, input, forward->rgb_network_input, use_inference_params);

		if (output) {
			forward->rgb_network_output = GPUMatrixDynamic<T>{output->data(), m_rgb_network->padded_output_width(), batch_size, output->layout()};
		}

		forward->rgb_network_ctx = m_rgb_network->forward(stream, forward->rgb_network_input, output ? &forward->rgb_network_output : nullptr, use_inference_params, prepare_input_gradients);

		if (output) {
			linear_kernel(write_bg_density<T>, 0, stream,
				batch_size,
				forward->density_network_output.data(), strides_of(forward->density_network_output),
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
		if (dL_dinput) {
			throw std::runtime_error{"BackgroundNetwork does not produce input gradients."};
		}

		const auto& forward = dynamic_cast<const ForwardContext&>(ctx);

		uint32_t batch_size = input.n();
		const uint32_t density_width = m_density_network->padded_output_width();
		const uint32_t dir_width = m_dir_encoding->padded_output_width();

		GPUMatrix<T> dL_drgb{m_rgb_network->padded_output_width(), batch_size, stream};
		CUDA_CHECK_THROW(cudaMemsetAsync(dL_drgb.data(), 0, dL_drgb.n_bytes(), stream));
		linear_kernel(extract_rgb<T>, 0, stream,
			batch_size*3, dL_drgb.m(), dL_doutput.m(), dL_doutput.data(), dL_drgb.data()
		);

		const GPUMatrixDynamic<T> rgb_network_output{(T*)output.data(), m_rgb_network->padded_output_width(), batch_size, output.layout()};
		GPUMatrixDynamic<T> dL_drgb_network_input{m_rgb_network_input_width, batch_size, stream, m_dir_encoding->preferred_output_layout()};
		m_rgb_network->backward(stream, *forward.rgb_network_ctx, forward.rgb_network_input, rgb_network_output, dL_drgb, &dL_drgb_network_input, use_inference_params, param_gradients_mode);

		auto dir = input.slice_rows(m_n_pos_dims, m_n_dir_dims);
		auto dir_out = forward.rgb_network_input.slice_rows(density_width, dir_width);
		auto dL_ddir_encoding_output = dL_drgb_network_input.slice_rows(density_width, dir_width);
		m_dir_encoding->backward(stream, *forward.dir_encoding_ctx, dir, dir_out, dL_ddir_encoding_output, nullptr, use_inference_params, param_gradients_mode);
		if (m_n_latent_dims) {
			backward_latents(stream, m_n_latent_dims, m_n_images, input, m_n_pos_dims + m_n_dir_dims, dL_drgb_network_input, density_width + dir_width, param_gradients_mode, m_latent_gradients);
		}

		auto dL_ddensity_network_output = dL_drgb_network_input.slice_rows(0, density_width);
		linear_kernel(add_bg_density_gradient<T>, 0, stream,
			batch_size,
			dL_doutput.data(), strides_of(dL_doutput),
			dL_ddensity_network_output.data(), strides_of(dL_ddensity_network_output)
		);

		GPUMatrixDynamic<T> dL_ddensity_network_input{m_pos_encoding->padded_output_width(), batch_size, stream, m_pos_encoding->preferred_output_layout()};
		m_density_network->backward(stream, *forward.density_network_ctx, forward.density_network_input, forward.density_network_output, dL_ddensity_network_output, &dL_ddensity_network_input, use_inference_params, param_gradients_mode);

		auto pos = input.slice_rows(0, m_pos_encoding->input_width());
		m_pos_encoding->backward(stream, *forward.pos_encoding_ctx, pos, forward.density_network_input, dL_ddensity_network_input, nullptr, use_inference_params, param_gradients_mode);
	}

	void set_params_impl(T* params, T* inference_params, T* gradients) override {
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
		return std::max(m_rgb_network->padded_output_width(), (uint32_t)4);
	}

	uint32_t input_width() const override {
		return m_n_pos_dims + m_n_dir_dims + (m_n_latent_dims ? 1 : 0);
	}

	uint32_t output_width() const override {
		return 4;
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

	json hyperparams() const override {
		json density_network_hyperparams = m_density_network->hyperparams();
		density_network_hyperparams["n_output_dims"] = m_density_network->padded_output_width();
		return {
			{"otype", "BackgroundNetwork"},
			{"pos_encoding", m_pos_encoding->hyperparams()},
			{"dir_encoding", m_dir_encoding->hyperparams()},
			{"density_network", density_network_hyperparams},
			{"rgb_network", m_rgb_network->hyperparams()},
		};
	}

private:
	void gather_latents(cudaStream_t stream, const GPUMatrixDynamic<float>& input, GPUMatrixDynamic<T>& rgb_network_input, bool use_inference_params) const {
		if (!m_n_latent_dims) return;
		const uint32_t latent_row = m_density_network->padded_output_width() + m_dir_encoding->padded_output_width();
		linear_kernel(ngp::gather_latents<T, T>, 0, stream,
			input.n(), m_n_latent_dims, m_n_images, use_inference_params ? m_latents_inference : m_latents,
			input.data() + (m_n_pos_dims + m_n_dir_dims) * strides_of(input).row, strides_of(input),
			rgb_network_input.data() + latent_row * strides_of(rgb_network_input).row, strides_of(rgb_network_input)
		);
	}

	std::shared_ptr<Encoding<T>> m_pos_encoding;
	std::shared_ptr<Network<T>> m_density_network;
	std::shared_ptr<Encoding<T>> m_dir_encoding;
	std::shared_ptr<Network<T>> m_rgb_network;

	uint32_t m_rgb_network_input_width;
	uint32_t m_n_pos_dims;
	uint32_t m_n_dir_dims;
	uint32_t m_n_latent_dims;
	uint32_t m_n_images;
	T* m_latents = nullptr;
	T* m_latents_inference = nullptr;
	T* m_latent_gradients = nullptr;

	struct ForwardContext : public Context {
		GPUMatrixDynamic<T> density_network_input;
		GPUMatrixDynamic<T> density_network_output;
		GPUMatrixDynamic<T> rgb_network_input;
		GPUMatrixDynamic<T> rgb_network_output;

		std::unique_ptr<Context> pos_encoding_ctx;
		std::unique_ptr<Context> density_network_ctx;
		std::unique_ptr<Context> dir_encoding_ctx;
		std::unique_ptr<Context> rgb_network_ctx;
	};
};

}
