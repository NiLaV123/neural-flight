#include <metal_stdlib>
using namespace metal;

// Gather a shuffled minibatch and normalize each row in the same pass.
kernel void gather_normalized(device const float *obs, device const long *indices, device const float *mean,
                              device const float *scale, device float *x, constant long &width,
                              uint k [[thread_position_in_grid]]) {
    int col = k % width;
    x[k] = clamp((obs[indices[k / width] * width + col] - mean[col]) / scale[col], -8.f, 8.f);
}

inline void objective(thread const float *mu, float v, device const float *log_std, device const float *act,
                      float old_lp, float advantage, float target, float prev, float clip,
                      float entropy_weight, uint n, thread float *dmu, thread float &dv, thread float *dstd,
                      thread float2 &return_metric) {
    float lp = 0, entropy = 0;
    float z[9], inv[9];
    for (int j = 0; j < 9; ++j) {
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
    for (int j = 0; j < 9; ++j) {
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
    float mean[9], grad[9], sigma[9], g;
    float2 stats;
    for (int j = 0; j < 9; j++)
        mean[j] = mu[9 * i + j];
    objective(mean, value[i], log_std, actions + row * 9, old_logp[row], adv[row], returns[row],
              old_value[row], clip, entropy_weight, n, grad, g, sigma, stats);
    for (int j = 0; j < 9; j++) {
        dmu[9 * i + j] = grad[j];
        dstd[9 * i + j] = sigma[j];
    }
    dv[i] = g;
    metrics[i] = stats;
}

// Shallow network: one SIMD group per transition, one lane per hidden unit.
// Combine ELUs, both output layers, the objective and backpropagation to the
// hidden layer. The two large matrix products stay in PyTorch.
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
    float mu[9], grad[9], sigma[9], g;
    float2 stats;
    for (int j = 0; j < 9; j++)
        mu[j] = simd_sum(x * w[j * 32 + lane]) + bias[j];
    float v = simd_sum(y * w[9 * 32 + lane]) + bias[9];
    long row = indices[i];
    objective(mu, v, log_std, actions + row * 9, old_logp[row], adv[row], returns[row], old_value[row], clip,
              ent, count / 32, grad, g, sigma, stats);
    float dx = 0;
    for (int j = 0; j < 9; j++)
        dx += w[j * 32 + lane] * grad[j];
    dh[h] = dx * min(x + 1.f, 1.f);
    dh[h + 32] = g * w[9 * 32 + lane] * min(y + 1.f, 1.f);
    if (lane == 0) {
        metrics[i] = stats;
        for (int j = 0; j < 9; j++) {
            dout[i * 10 + j] = grad[j];
            dstd[i * 9 + j] = sigma[j];
        }
        dout[i * 10 + 9] = g;
    }
}

// Sample from the diagonal Gaussian and save its log probability without
// materializing per-action probability and variance tensors.
kernel void sample_actions(device const float *mu, device const float *log_std, device const float *noise,
                           device float *actions, device float *logp, uint i [[thread_position_in_grid]]) {
    float lp = 0;
    for (int j = 0; j < 9; j++) {
        uint k = i * 9 + j;
        float z = noise[k];
        actions[k] = mu[k] + exp(log_std[j]) * z;
        lp -= .5f * z * z + log_std[j] + .9189385332f;
    }
    logp[i] = lp;
}
