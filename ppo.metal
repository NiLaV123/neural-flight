#include <metal_stdlib>
using namespace metal;

#ifndef NACT
#define NACT 9
#endif

// Gather a shuffled minibatch and normalize each row in the same pass.
kernel void gather_normalized(device const float *obs, device const long *indices, device const float *mean,
                              device const float *scale, device float *x, constant long &width,
                              uint k [[thread_position_in_grid]]) {
    int col = k % width;
    x[k] = clamp((obs[indices[k / width] * width + col] - mean[col]) / scale[col], -8.f, 8.f);
}

// Normalize a contiguous observation batch in one pass (no index gather).
kernel void normalize_rows(device const float *obs, device const float *mean, device const float *scale,
                           device float *x, constant long &width, uint k [[thread_position_in_grid]]) {
    int col = k % width;
    x[k] = clamp((obs[k] - mean[col]) / scale[col], -8.f, 8.f);
}

inline void objective(thread const float *mu, float v, device const float *log_std, device const float *act,
                      float old_lp, float advantage, float target, float prev, float clip,
                      float entropy_weight, uint n, thread float *dmu, thread float &dv, thread float *dstd,
                      thread float2 &return_metric) {
    float lp = 0, entropy = 0;
    float z[NACT], inv[NACT];
    for (int j = 0; j < NACT; ++j) {
        inv[j] = exp(-log_std[j]);
        z[j] = (act[j] - mu[j]) * inv[j];
        lp -= .5f * z[j] * z[j] + log_std[j] + .9189385332f;
        entropy += log_std[j] + 1.4189385332f;
    }
    float diff = lp - old_lp, ratio = exp(diff);
    float constrained = clamp(ratio, 1.f - clip, 1.f + clip);
    float policy = -min(advantage * ratio, advantage * constrained);
    bool capped = (advantage > 0 && ratio > 1.f + clip) || (advantage < 0 && ratio < 1.f - clip);
    float slope = capped ? 0.f : -ratio * advantage;
    for (int j = 0; j < NACT; ++j) {
        dmu[j] = slope * z[j] * inv[j] / n;
        dstd[j] = (slope * (z[j] * z[j] - 1.f) - entropy_weight) / n;
    }
    float delta = v - prev;
    float error = v - target;
    float limited = prev + clamp(delta, -clip, clip) - target;
    float grad = error;
    if (abs(delta) > clip && abs(error) <= abs(limited))
        grad = abs(error) == abs(limited) ? .5f * error : 0.f;
    dv = grad / n;
    return_metric = float2(ratio - 1.f - diff,
                           policy + .5f * max(error * error, limited * limited) - entropy_weight * entropy);
}

// Compute the clipped Gaussian PPO objective and its derivatives at the network
// outputs. Autograd handles the network itself. One thread per transition.
kernel void ppo(device const long *indices, device const float *mu, device const float *value,
                device const float *log_std, device const float *actions, device const float *old_logp,
                device const float *adv, device const float *returns, device const float *old_value,
                device float *dmu, device float *dv, device float *dstd, device float2 *metrics,
                constant float &clip, constant float &entropy_weight, uint i [[thread_position_in_grid]],
                uint n [[threads_per_grid]]) {
    long row = indices[i];
    float mean[NACT], grad[NACT], sigma[NACT], g;
    float2 stats;
    for (int j = 0; j < NACT; j++)
        mean[j] = mu[NACT * i + j];
    objective(mean, value[i], log_std, actions + row * NACT, old_logp[row], adv[row], returns[row],
              old_value[row], clip, entropy_weight, n, grad, g, sigma, stats);
    for (int j = 0; j < NACT; j++) {
        dmu[NACT * i + j] = grad[j];
        dstd[NACT * i + j] = sigma[j];
    }
    dv[i] = g;
    metrics[i] = stats;
}

// Shallow network: one SIMD group per transition, one lane per hidden unit.
// Combine ELUs, both output layers, the objective and backpropagation to the
// hidden layer.
kernel void shallow(device const long *indices, device float *hidden, device const float *w,
                    device const float *bias, device const float *log_std, device const float *actions,
                    device const float *old_logp, device const float *adv, device const float *returns,
                    device const float *old_value, device float *dh, device float *dout, device float *dstd,
                    device float2 *metrics, constant float &clip, constant float &ent,
                    uint k [[thread_position_in_grid]], uint count [[threads_per_grid]],
                    ushort lane [[thread_index_in_simdgroup]]) {
    uint i = k / 32;
    uint h = i * 64 + lane;
    float x = hidden[h], y = hidden[h + 32];
    x = x < 0 ? exp(x) - 1 : x;
    y = y < 0 ? exp(y) - 1 : y;
    hidden[h] = x;
    hidden[h + 32] = y;
    float mu[NACT], grad[NACT], sigma[NACT], g;
    float2 stats;
    for (int j = 0; j < NACT; j++)
        mu[j] = simd_sum(x * w[j * 32 + lane]) + bias[j];
    float v = simd_sum(y * w[NACT * 32 + lane]) + bias[NACT];
    long row = indices[i];
    objective(mu, v, log_std, actions + row * NACT, old_logp[row], adv[row], returns[row], old_value[row], clip,
              ent, count / 32, grad, g, sigma, stats);
    float dx = 0;
    for (int j = 0; j < NACT; j++)
        dx += w[j * 32 + lane] * grad[j];
    dh[h] = dx * min(x + 1.f, 1.f);
    dh[h + 32] = g * w[NACT * 32 + lane] * min(y + 1.f, 1.f);
    if (lane == 0) {
        metrics[i] = stats;
        for (int j = 0; j < NACT; j++) {
            dout[i * (NACT + 1) + j] = grad[j];
            dstd[i * NACT + j] = sigma[j];
        }
        dout[i * (NACT + 1) + NACT] = g;
    }
}

// Shallow rollout forward + sampling: one SIMD group per bird.
// Given pre-activation hidden [N, 64] (actor 32 + critic 32), apply ELU, compute
// actor mean + critic value, sample Gaussian actions, and write actions, logp, val.
kernel void shallow_sample(device const float *hidden, device const float *w, device const float *bias,
                           device const float *log_std, device const float *noise, device float *actions,
                           device float *logp, device float *val, uint k [[thread_position_in_grid]],
                           ushort lane [[thread_index_in_simdgroup]]) {
    uint i = k / 32;
    uint h = i * 64 + lane;
    float x = hidden[h], y = hidden[h + 32];
    x = x < 0 ? exp(x) - 1 : x;
    y = y < 0 ? exp(y) - 1 : y;
    float mu[NACT];
    for (int j = 0; j < NACT; j++)
        mu[j] = simd_sum(x * w[j * 32 + lane]) + bias[j];
    float v = simd_sum(y * w[NACT * 32 + lane]) + bias[NACT];
    if (lane == 0) {
        float lp = 0;
        for (int j = 0; j < NACT; j++) {
            uint idx = i * NACT + j;
            float z = noise[idx];
            actions[idx] = mu[j] + exp(log_std[j]) * z;
            lp -= .5f * z * z + log_std[j] + .9189385332f;
        }
        logp[i] = lp;
        val[i] = v;
    }
}

// Sample from the diagonal Gaussian and save its log probability without
// materializing per-action probability and variance tensors.
kernel void sample_actions(device const float *mu, device const float *log_std, device const float *noise,
                           device float *actions, device float *logp, uint i [[thread_position_in_grid]]) {
    float lp = 0;
    for (int j = 0; j < NACT; j++) {
        uint k = i * NACT + j;
        float z = noise[k];
        actions[k] = mu[k] + exp(log_std[j]) * z;
        lp -= .5f * z * z + log_std[j] + .9189385332f;
    }
    logp[i] = lp;
}

// Fused gradient-clipped Adam update for a single parameter tensor.
// Reads the precomputed global grad_norm_sq from GPU memory (zero host sync!).
kernel void adam_step(device float *param, device const float *grad, device float *exp_avg,
                      device float *exp_avg_sq, device const float *grad_norm_sq, constant float &lr,
                      constant float &beta1, constant float &beta2, constant float &eps,
                      constant float &bc1, constant float &bc2, constant float &max_norm,
                      uint i [[thread_position_in_grid]]) {
    float total_norm = sqrt(grad_norm_sq[0]);
    float scale = total_norm > max_norm ? (max_norm / (total_norm + 1e-6f)) : 1.f;
    float g = grad[i] * scale;
    float m = beta1 * exp_avg[i] + (1.f - beta1) * g;
    float v = beta2 * exp_avg_sq[i] + (1.f - beta2) * g * g;
    exp_avg[i] = m;
    exp_avg_sq[i] = v;
    float m_hat = m / bc1;
    float v_hat = v / bc2;
    param[i] -= lr * m_hat / (sqrt(v_hat) + eps);
}
