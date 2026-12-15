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

/** @file   adam.h
 *  @author Thomas Müller, NVIDIA
 *  @brief  Implementation of the adam optimizer with support for
 *          the AdaBound paper: https://openreview.net/pdf?id=Bkg3g2R9FX
 */

#pragma once

#include <tiny-cuda-nn/common.h>
#include <tiny-cuda-nn/gpu_memory.h>
#include <tiny-cuda-nn/common_device.h>
#include <tiny-cuda-nn/optimizer.h>
#include <tiny-cuda-nn/gpu_memory_json.h>
#include <json/json.hpp>

#include <stdexcept>
#include <stdint.h>
#include <string>
#include <vector>

namespace tcnn {

static constexpr uint32_t N_MAX_TRAINABLE_PARAM_RANGES = 4;

// Passed by value: no cached device state for `update_hyperparams` to leave stale.
struct TrainableParamRanges {
	uint32_t n = 0; // 0 means unrestricted
	uint32_t begin[N_MAX_TRAINABLE_PARAM_RANGES];
	uint32_t end[N_MAX_TRAINABLE_PARAM_RANGES];
};

template <typename T>
__global__ void adam_step(
	const uint32_t n_elements,
	const uint32_t n_matrix_weights,
	const TrainableParamRanges trainable_ranges,
	const float relative_weight_decay,
	const float absolute_weight_decay,
	const float weight_clipping_magnitude,
	const float gradient_clipping_magnitude,
	const float loss_scale,
	float learning_rate,
	const float non_matrix_learning_rate_factor,
	const bool optimize_matrix_params,
	const bool optimize_non_matrix_params,
	const bool skip_zero_grad_non_matrix_params,
	const float beta1,
	const float beta2,
	const float log2_beta1,
	const float log2_beta2,
	const float epsilon,
	const float lower_lr_bound,
	const float upper_lr_bound,
	const float l2_reg,
	const float non_matrix_l2_reg,
	const uint32_t n_density_params,
	const float density_beta2,
	const float density_grad_zclip,
	float* __restrict__ weights_full_precision,
	T* __restrict__ weights,
	const T* __restrict__ gradients,
	float* __restrict__ first_moments,
	float* __restrict__ second_moments,
	uint32_t* __restrict__ param_steps
) {
	const uint32_t i = threadIdx.x + blockIdx.x * blockDim.x;
	if (i >= n_elements) return;

	if (trainable_ranges.n > 0) {
		bool trainable = false;
		for (uint32_t r = 0; r < trainable_ranges.n; ++r) {
			if (i >= trainable_ranges.begin[r] && i < trainable_ranges.end[r]) {
				trainable = true;
				break;
			}
		}
		if (!trainable) return;
	}

	float gradient = (float)gradients[i] / loss_scale;
	// Non-finite gradient: skip this param's step (weight, moments and step count unchanged).
	if (!isfinite(gradient)) {
		return;
	}

	if (i >= n_matrix_weights) {
		if (!optimize_non_matrix_params || (gradient == 0 && skip_zero_grad_non_matrix_params)) {
			return;
		}
	} else {
		if (!optimize_matrix_params) {
			return;
		}
	}

	const float weight_fp = weights_full_precision[i];

	if (i < n_matrix_weights) {
		gradient += l2_reg * weight_fp;
	} else {
		gradient += non_matrix_l2_reg * weight_fp;
	}

	if (gradient_clipping_magnitude != 0.0f) {
		gradient = copysign(min(abs(gradient), gradient_clipping_magnitude), gradient);
	}

	const float gradient_sq = gradient * gradient;

	const bool is_density = i < n_density_params;
	const float param_beta2 = (is_density && density_beta2 > 0.0f) ? density_beta2 : beta2;
	const float second_moment = second_moments[i] = param_beta2 * second_moments[i] + (1.0f - param_beta2) * gradient_sq;

	if (i >= n_matrix_weights) {
		// Potentially different learning rate for non-matrix params
		learning_rate *= non_matrix_learning_rate_factor;
	}

	// Debiasing. Since some parameters might see fewer steps than others, they each need their own step counter.
	const uint32_t current_step = ++param_steps[i];
	const float b1_pow = beta1 > 0.0f ? exp2f(log2_beta1 * (float)current_step) : 0.0f;
	float sqrt_one_minus_b2_pow;
	if (is_density && density_beta2 > 0.0f && density_beta2 != beta2) {
		sqrt_one_minus_b2_pow = sqrtf(fmaxf(0.0f, (float)(1.0 - pow((double)param_beta2, (double)current_step))));
	} else {
		const float b2_pow = param_beta2 > 0.0f ? exp2f(log2_beta2 * (float)current_step) : 0.0f;
		sqrt_one_minus_b2_pow = sqrtf(1.0f - b2_pow);
	}

	float g_for_m = gradient;
	if (is_density && density_grad_zclip > 0.0f) {
		const float sigma = sqrtf(second_moment) / fmaxf(sqrt_one_minus_b2_pow, 1e-12f);
		const float limit = density_grad_zclip * fmaxf(sigma, epsilon);
		g_for_m = fmaxf(-limit, fminf(limit, gradient));
	}

	const float first_moment = first_moments[i] = beta1 * first_moments[i] + (1.0f - beta1) * g_for_m;

	learning_rate *= sqrt_one_minus_b2_pow / (1.0f - b1_pow);

	// Follow AdaBound paradigm
	const float effective_learning_rate = fminf(fmaxf(learning_rate / (sqrtf(second_moment) + epsilon), lower_lr_bound), upper_lr_bound);

	const float decayed_weight = weight_decay(relative_weight_decay * learning_rate, absolute_weight_decay * learning_rate, weight_fp);
	float new_weight = decayed_weight - effective_learning_rate * first_moment;

	if (weight_clipping_magnitude != 0.0f) {
		new_weight = clamp(new_weight, -weight_clipping_magnitude, weight_clipping_magnitude);
	}

	weights_full_precision[i] = new_weight;
	weights[i] = (T)new_weight;
}

template <typename T>
class AdamOptimizer : public Optimizer<T> {
public:
	AdamOptimizer(const json& params) {
		update_hyperparams(params);
	}

	void allocate(uint32_t n_weights, const std::vector<std::pair<uint32_t, uint32_t>>& layer_sizes) override {
		m_n_weights = n_weights;
		if (m_n_weights <= m_first_moments.size()) {
			return;
		}

		m_first_moments.resize(m_n_weights);
		m_first_moments.memset(0);

		m_second_moments.resize(m_n_weights);
		m_second_moments.memset(0);

		m_param_steps.resize(m_n_weights);
		m_param_steps.memset(0);

		m_n_weights_covered_by_matrices = 0;

		for (size_t i = 0; i < layer_sizes.size(); ++i) {
			m_n_weights_covered_by_matrices += layer_sizes[i].first * layer_sizes[i].second;
		}
	}

	void step(cudaStream_t stream, float loss_scale, float* weights_full_precision, T* weights, const T* gradients) override {
		++m_current_step;

		float lower_lr_bound = 0;
		float upper_lr_bound = std::numeric_limits<float>::max();

		// AdaBound paper: https://openreview.net/pdf?id=Bkg3g2R9FX
		if (m_adabound) {
			lower_lr_bound = 0.1f - 0.1f / ((1 - m_beta2) * (float)step() + 1);
			upper_lr_bound = 0.1f + 0.1f / ((1 - m_beta2) * (float)step());
		}

		uint32_t n_weights_to_optimize = n_weights();
		const float log2_beta1 = m_beta1 > 0.0f ? std::log2(m_beta1) : 0.0f;
		const float log2_beta2 = m_beta2 > 0.0f ? std::log2(m_beta2) : 0.0f;

		linear_kernel(adam_step<T>, 0, stream,
			n_weights_to_optimize,
			m_n_weights_covered_by_matrices,
			m_trainable_ranges,
			m_relative_weight_decay,
			m_absolute_weight_decay,
			m_weight_clipping_magnitude,
			m_gradient_clipping_magnitude,
			loss_scale,
			m_base_learning_rate,
			m_non_matrix_learning_rate_factor,
			m_optimize_matrix_params,
			m_optimize_non_matrix_params,
			m_skip_zero_grad_non_matrix_params,
			m_beta1,
			m_beta2,
			log2_beta1,
			log2_beta2,
			m_epsilon,
			lower_lr_bound,
			upper_lr_bound,
			m_l2_reg,
			m_non_matrix_l2_reg,
			m_density_n_params,
			m_density_beta2,
			m_density_grad_zclip,
			weights_full_precision,
			weights,
			gradients,
			m_first_moments.data(),
			m_second_moments.data(),
			m_param_steps.data()
		);
	}

	float learning_rate() const override {
		return m_base_learning_rate;
	}

	void set_learning_rate(float val) override {
		m_base_learning_rate = val;
	}

	uint32_t step() const override {
		return m_current_step;
	}

	uint32_t n_weights() const override {
		return m_n_weights;
	}

	T* custom_weights() const override {
		return nullptr;
	}

	void update_hyperparams(const json& params) override {
		if (params.contains("beta1")) {
			m_beta1 = params["beta1"];
		}

		if (params.contains("beta2")) {
			m_beta2 = params["beta2"];
		}

		if (params.contains("epsilon")) {
			m_epsilon = params["epsilon"];
		}

		if (params.contains("learning_rate")) {
			m_base_learning_rate = params["learning_rate"];
		}

		if (params.contains("l2_reg")) {
			m_l2_reg = params["l2_reg"];
		}

		if (params.contains("adabound")) {
			m_adabound = params["adabound"];
		}

		if (params.contains("relative_decay")) {
			m_relative_weight_decay = params["relative_decay"];
		}

		if (params.contains("absolute_decay")) {
			m_absolute_weight_decay = params["absolute_decay"];
		}

		if (params.contains("clipping_magnitude")) {
			m_weight_clipping_magnitude = params["clipping_magnitude"];
		}

		if (params.contains("gradient_clipping_magnitude")) {
			m_gradient_clipping_magnitude = params["gradient_clipping_magnitude"];
		}

		if (params.contains("non_matrix_learning_rate_factor")) {
			m_non_matrix_learning_rate_factor = params["non_matrix_learning_rate_factor"];
		}

		if (params.contains("non_matrix_l2_reg")) {
			m_non_matrix_l2_reg = params["non_matrix_l2_reg"];
		}

		if (params.contains("optimize_matrix_params")) {
			m_optimize_matrix_params = params["optimize_matrix_params"];
		}

		if (params.contains("optimize_non_matrix_params")) {
			m_optimize_non_matrix_params = params["optimize_non_matrix_params"];
		}

		if (params.contains("skip_zero_grad_non_matrix_params")) {
			m_skip_zero_grad_non_matrix_params = params["skip_zero_grad_non_matrix_params"];
		}

		if (params.contains("density_beta2")) {
			m_density_beta2 = params["density_beta2"];
		}

		if (params.contains("density_grad_zclip")) {
			m_density_grad_zclip = params["density_grad_zclip"];
		}

		if (params.contains("density_n_params")) {
			m_density_n_params = params["density_n_params"];
		}

		// Empty array restores unrestricted training; an absent key changes nothing.
		if (params.contains("trainable_ranges")) {
			m_trainable_ranges.n = 0;
			for (const auto& range : params["trainable_ranges"]) {
				if (m_trainable_ranges.n >= N_MAX_TRAINABLE_PARAM_RANGES) {
					throw std::runtime_error{"AdamOptimizer: at most 4 trainable param ranges."};
				}
				m_trainable_ranges.begin[m_trainable_ranges.n] = range[0];
				m_trainable_ranges.end[m_trainable_ranges.n] = range[1];
				++m_trainable_ranges.n;
			}
		}
	}

	json hyperparams() const override {
		json ranges = json::array();
		for (uint32_t r = 0; r < m_trainable_ranges.n; ++r) {
			ranges.push_back({m_trainable_ranges.begin[r], m_trainable_ranges.end[r]});
		}

		return {
			{"otype", "Adam"},
			{"trainable_ranges", ranges},
			{"beta1", m_beta1},
			{"beta2", m_beta2},
			{"epsilon", m_epsilon},
			{"learning_rate", m_base_learning_rate},
			{"l2_reg", m_l2_reg},
			{"adabound", m_adabound},
			{"relative_decay", m_relative_weight_decay},
			{"absolute_decay", m_absolute_weight_decay},
			{"clipping_magnitude", m_weight_clipping_magnitude},
			{"gradient_clipping_magnitude", m_gradient_clipping_magnitude},
			{"non_matrix_learning_rate_factor", m_non_matrix_learning_rate_factor},
			{"non_matrix_l2_reg", m_non_matrix_l2_reg},
			{"optimize_matrix_params", m_optimize_matrix_params},
			{"optimize_non_matrix_params", m_optimize_non_matrix_params},
			{"skip_zero_grad_non_matrix_params", m_skip_zero_grad_non_matrix_params},
			{"density_beta2", m_density_beta2},
			{"density_grad_zclip", m_density_grad_zclip},
			{"density_n_params", m_density_n_params},
		};
	}

	json serialize() const override {
		json data;
		data["current_step"] = m_current_step;
		data["base_learning_rate"] = m_base_learning_rate;
		data["first_moments_binary"] = m_first_moments;
		data["second_moments_binary"] = m_second_moments;
		data["param_steps_binary"] = m_param_steps;
		return data;
	}

	void deserialize(const json& data) override {
		m_first_moments = data["first_moments_binary"];
		m_second_moments = data["second_moments_binary"];
		if (data.contains("param_steps_binary")) {
			m_param_steps = data["param_steps_binary"];
		} else {
			m_param_steps.resize(m_second_moments.size());
			m_param_steps.memset(0);
		}
		m_current_step = data["current_step"];
		m_base_learning_rate = data["base_learning_rate"];
	}

private:
	uint32_t m_n_weights;
	uint32_t m_n_weights_covered_by_matrices;

	GPUMemory<float> m_first_moments;
	GPUMemory<float> m_second_moments;
	GPUMemory<uint32_t> m_param_steps;

	uint32_t m_current_step = 0;

	// Hyperparameters
	float m_base_learning_rate = 1e-3f;
	float m_beta1 = 0.9f;
	float m_beta2 = 0.999f;
	float m_epsilon = 1e-8f;
	float m_l2_reg = 1e-8f;
	float m_non_matrix_learning_rate_factor = 1.0f;
	float m_non_matrix_l2_reg = 0.0f;

	float m_relative_weight_decay = 0.0f;
	float m_absolute_weight_decay = 0.0f;
	float m_weight_clipping_magnitude = 0.0f;
	float m_gradient_clipping_magnitude = 0.0f;

	bool m_adabound = false;

	bool m_optimize_matrix_params = true;
	bool m_optimize_non_matrix_params = true;
	bool m_skip_zero_grad_non_matrix_params = true;

	float m_density_beta2 = -1.0f;
	float m_density_grad_zclip = 0.0f;
	uint32_t m_density_n_params = 0;

	TrainableParamRanges m_trainable_ranges;
};

}
