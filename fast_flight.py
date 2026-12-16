"""Optional shared C++ / Metal / CUDA backend. Torch owns every simulation buffer."""

import ctypes as ct
import functools
import hashlib
import math
import os
import platform
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import torch

SOURCE = Path(__file__).with_name("flight_kernel.h")


@functools.lru_cache(None)
def cpu_library():
    compiler = shutil.which("clang++")
    if not compiler or sys.platform not in ("darwin", "linux"):
        raise RuntimeError("native CPU backend requires clang++ on macOS or Linux")
    cache = SOURCE.parent / "__pycache__"
    cache.mkdir(exist_ok=True)
    tag = hashlib.sha256(SOURCE.read_bytes()).hexdigest()[:16]
    path = cache / f"flight-{platform.machine()}-{tag}.so"
    if not path.exists():
        with tempfile.TemporaryDirectory(dir=cache) as tmp:
            output = Path(tmp) / "kernel.so"
            flags = ["-fblocks", "-framework", "Accelerate"] if sys.platform == "darwin" else []
            subprocess.run(
                [
                    compiler,
                    "-std=c++17",
                    "-O3",
                    "-ffp-contract=off",
                    "-shared",
                    "-fPIC",
                    *flags,
                    "-x",
                    "c++",
                    str(SOURCE),
                    "-o",
                    str(output),
                ],
                check=True,
                capture_output=True,
            )
            os.replace(output, path)
    lib = ct.CDLL(str(path))
    lib.simulate.argtypes = [ct.c_void_p] * 6 + [
        ct.c_float,
        ct.c_long,
        ct.c_long,
        ct.c_int,
        ct.c_bool,
        ct.c_bool,
        ct.c_long,
    ]
    lib.observations.argtypes = [ct.c_void_p] * 3 + [ct.c_int, ct.c_bool, ct.c_bool, ct.c_long]
    lib.simulate.restype = lib.observations.restype = None
    return lib


@functools.lru_cache(None)
def metal_library(full, fold, per_bird):
    defs = (
        f"#define FULL {str(bool(full)).lower()}\n"
        f"#define FOLD {str(bool(fold)).lower()}\n"
        f"#define PER_BIRD {str(bool(per_bird)).lower()}\n"
    )
    return torch.mps.compile_shader(defs + SOURCE.read_text())


@functools.lru_cache(None)
def cuda_library():
    if not torch.cuda.is_available() or not shutil.which("nvcc"):
        raise RuntimeError("native CUDA backend requires an NVIDIA GPU and nvcc")
    from torch.utils.cpp_extension import load_inline

    cache = SOURCE.parent / "__pycache__" / "cuda_flight"
    cache.mkdir(parents=True, exist_ok=True)
    cuda_src = SOURCE.read_text() + """
#include <torch/extension.h>
void launch_simulate(torch::Tensor state, torch::Tensor params, torch::Tensor actions, torch::Tensor counts,
                     torch::Tensor results, torch::Tensor flags, float radius, int64_t timeout,
                     int64_t duration, torch::Tensor randoms, int64_t p_stride, bool full, bool fold) {
    int n = state.size(0);
    int threads = 128, blocks = (n + threads - 1) / threads;
    auto *s = reinterpret_cast<State *>(state.data_ptr<float>());
    auto *p = reinterpret_cast<const Params *>(params.data_ptr<float>());
    auto *a = actions.data_ptr<float>();
    auto *c = reinterpret_cast<long *>(counts.data_ptr<int64_t>());
    auto *r = results.data_ptr<float>();
    auto *fl = flags.data_ptr<bool>();
    auto *rnd = randoms.data_ptr<float>();
    if (full && fold)
        simulate_cuda_kernel<true, true><<<blocks, threads>>>(s, p, a, c, r, fl, radius, timeout, duration, rnd, p_stride, n);
    else if (full)
        simulate_cuda_kernel<true, false><<<blocks, threads>>>(s, p, a, c, r, fl, radius, timeout, duration, rnd, p_stride, n);
    else
        simulate_cuda_kernel<false, false><<<blocks, threads>>>(s, p, a, c, r, fl, radius, timeout, duration, rnd, p_stride, n);
}
void launch_observations(torch::Tensor state, torch::Tensor params, torch::Tensor out, int64_t p_stride,
                         bool full, bool fold) {
    int n = state.size(0);
    int threads = 128, blocks = (n + threads - 1) / threads;
    observations_cuda_kernel<<<blocks, threads>>>(
        reinterpret_cast<const State *>(state.data_ptr<float>()),
        reinterpret_cast<const Params *>(params.data_ptr<float>()),
        out.data_ptr<float>(), p_stride, n, full, fold);
}
void launch_reset(torch::Tensor state, torch::Tensor params, torch::Tensor counts, torch::Tensor mask,
                  torch::Tensor randoms, int64_t p_stride, bool fold) {
    int n = state.size(0);
    int threads = 128, blocks = (n + threads - 1) / threads;
    reset_birds_cuda_kernel<<<blocks, threads>>>(
        reinterpret_cast<State *>(state.data_ptr<float>()),
        reinterpret_cast<const Params *>(params.data_ptr<float>()),
        reinterpret_cast<long *>(counts.data_ptr<int64_t>()),
        mask.data_ptr<bool>(), randoms.data_ptr<float>(), p_stride, n, fold);
}
"""
    cpp_src = """
void launch_simulate(torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor,
                     torch::Tensor, float, int64_t, int64_t, torch::Tensor, int64_t, bool, bool);
void launch_observations(torch::Tensor, torch::Tensor, torch::Tensor, int64_t, bool, bool);
void launch_reset(torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, int64_t, bool);
"""
    tag = hashlib.sha256(SOURCE.read_bytes()).hexdigest()[:12]
    return load_inline(
        name=f"neural_flight_cuda_{tag}",
        cpp_sources=[cpp_src],
        cuda_sources=[cuda_src],
        functions=["launch_simulate", "launch_observations", "launch_reset"],
        build_directory=str(cache),
        extra_cuda_cflags=["-O3", "--use_fast_math"],
    )


def _pad11(vals, fill=0.0):
    lst = list(vals)
    return lst + [fill] * (11 - len(lst))


def parameters(e):
    """Build packed Params tensor of shape [B, 104] (B=1 single-species, B=N generalist) without GPU syncs."""
    B = e.n if e.per_bird else 1
    f = e.f
    z1 = torch.zeros((B, 1), **f)
    z3 = torch.zeros((B, 3), **f)
    const = lambda v: torch.full((B, 1), float(v), **f)
    vec = lambda vals: torch.tensor(vals, **f).unsqueeze(0).expand(B, -1)

    mass = e._mass[:B].unsqueeze(1)
    m_body = e._M_body_b[:B].unsqueeze(1) if e.v2 else mass
    inertia = e._I_body_b[:B] if e.v2 else e._I_b[:B]
    e_max = e._e_max[:B].unsqueeze(1)
    morph = e.morph_vec[:B] if e.generalist else torch.zeros((B, 5), **f)
    basal = (e.BASAL_W_PER_KG * e.DT) * mass if e.energy_budget else z1
    cost = (e.energy_cost / mass) if e.v2 else z1
    return torch.cat(
        [
            const(e.DT / e.SUBSTEPS),
            const(e.SUBSTEPS),
            mass,
            m_body,
            0.6125 * e._body_cda[:B].unsqueeze(1),
            const(e.WING_INCIDENCE),
            e._tail_area_b[:B],
            e._shoulder_b[:B],
            e._tail_pos_b[:B],
            inertia,
            e._seg_r_b[:B],
            e._seg_area_b[:B],
            e._seg_chord_b[:B] if e.v2 else z3,
            e._seg_mass_b[:B] * 0.5,
            vec(_pad11(e.j_lo.tolist(), 0.0)),
            vec(_pad11(e.j_hi.tolist(), 1.0)),
            vec(_pad11(e.j_rate.tolist(), 0.0)),
            e._kp_b[:B, :3],
            e._kd_b[:B, :3],
            e._tau_max_b[:B, :3],
            const(e.X_AERO),
            vec(list(e.m_off) if e.v2 else [0.0, 0.0]),
            const(e.QD_MAX_V2),
            e_max,
            const(e.WEAK if e.energy_budget else 1.0),
            basal,
            e.RING_FOOD * e_max,
            cost,
            const(e.DT),
            e._start_lo[:B].unsqueeze(1),
            e._start_hi[:B].unsqueeze(1),
            e._spacing[:B].unsqueeze(1),
            const(float(e.soaring)),
            const(e.Z0),
            const(e.THERMAL_TOP),
            const(e.SINK),
            const(e.WIND_MAX),
            vec(list(e.THERMAL_W)),
            vec(list(e.THERMAL_R)),
            e._wrist_r_b[:B].unsqueeze(1),
            const(e.FOLD_AREA_DROP),
            const(float(e.domain_rand)),
            const(e.GUST_SIGMA),
            const(e.GUST_DECAY),
            const(float(e.generalist)),
            morph,
        ],
        dim=1,
    ).contiguous()


class Kernel:
    def __init__(self, e):
        dev_type = torch.device(e.dev).type
        self.metal = dev_type == "mps"
        self.cuda = dev_type == "cuda"
        self.per_bird = bool(e.per_bird)
        self.p_stride = 1 if self.per_bird else 0
        if self.metal:
            self.lib = metal_library(e.v2, e.v3, self.per_bird)
        elif self.cuda:
            self.lib = cuda_library()
        else:
            self.lib = cpu_library()
        self.params = parameters(e)
        if self.params.shape[-1] != 104 or e.N_THERMALS != 6:
            raise RuntimeError("unexpected bird parameter layout")
        self.state = torch.zeros((e.n, 89), **e.f)
        self.counts = torch.empty((e.n, 3), dtype=torch.long, device=e.dev)
        # Expose the packed arrays as normal tensor views for reset and ring spawning.
        offset = 0
        for name, width in [
            ("pos", 3),
            ("vel", 3),
            ("quat", 4),
            ("omega", 3),
            ("joints", 11),
            ("target", 11),
            ("qd", 6),
            ("work", 1),
            ("acc", 3),
            ("dom", 3),
            ("energy", 1),
            ("ring_pos", 3),
            ("ring_n", 3),
            ("prev_dist", 1),
            ("wind_ref", 1),
            ("wind_dir", 2),
            ("therm", 24),
            ("gust", 3),
            ("rho_scale", 1),
            ("muscle_scale", 2),
        ]:
            old = getattr(e, name)
            size = old.numel() // e.n
            view = self.state[:, offset : offset + size].view_as(old)
            view.copy_(old)
            setattr(e, name, view)
            offset += width
        for index, name in enumerate(("steps", "since_ring", "rings")):
            view = self.counts[:, index]
            view.copy_(getattr(e, name))
            setattr(e, name, view)

    def reset_rand_rows(self, e):
        return 8 + (26 if e.soaring else 0) + (6 if e.domain_rand else 0)

    def step_rand_rows(self, e):
        return 3 + (24 if e.soaring else 0) + (3 if e.domain_rand else 0)

    def reset(self, e, mask):
        if mask.shape != (e.n,) or mask.dtype != torch.bool or mask.device != self.state.device:
            raise ValueError("expected one boolean reset flag per bird")
        rnd = torch.rand((self.reset_rand_rows(e), e.n), **e.f)
        if self.metal:
            self.lib.reset_birds(self.state, self.params, self.counts, mask.contiguous(), rnd, threads=e.n)
        elif self.cuda:
            self.lib.launch_reset(self.state, self.params, self.counts, mask.contiguous(), rnd, self.p_stride, e.v3)

    def obs(self, e):
        output = torch.empty((e.n, e.N_OBS), **e.f)
        if self.metal:
            self.lib.observations(self.state, self.params, output, threads=e.n)
        elif self.cuda:
            self.lib.launch_observations(self.state, self.params, output, self.p_stride, e.v2, e.v3)
        else:
            self.lib.observations(
                self.state.data_ptr(),
                self.params.data_ptr(),
                output.data_ptr(),
                e.n,
                e.v2,
                e.v3,
                self.p_stride,
            )
        return output

    def simulate(self, e, action):
        if action.shape != (e.n, e.N_ACT) or action.dtype != torch.float32 or action.device != self.state.device:
            raise ValueError(f"expected float32 actions shaped (birds, {e.N_ACT}) on the simulation device")
        action = action.contiguous()
        values = torch.empty((e.n, 3), **e.f)
        flags = torch.empty((e.n, 4), dtype=torch.bool, device=e.dev)
        if self.metal:
            self.lib.simulate(
                self.state,
                self.params,
                action,
                self.counts,
                values,
                flags,
                e._ring_radius_tensor,
                e.RING_TIMEOUT,
                e.MAX_STEPS,
                torch.rand((self.step_rand_rows(e), e.n), **e.f),
                threads=e.n,
            )
        elif self.cuda:
            self.lib.launch_simulate(
                self.state,
                self.params,
                action,
                self.counts,
                values,
                flags,
                float(e.ring_radius),
                e.RING_TIMEOUT,
                e.MAX_STEPS,
                torch.rand((self.step_rand_rows(e), e.n), **e.f),
                self.p_stride,
                e.v2,
                e.v3,
            )
        else:
            if e.domain_rand:
                ou_noise = math.sqrt(1.0 - e.GUST_DECAY ** 2) * e.GUST_SIGMA
                e.gust.mul_(e.GUST_DECAY).add_(torch.randn_like(e.gust) * ou_noise)
                e.gust[:, 2].mul_(0.5)
            self.lib.simulate(
                self.state.data_ptr(),
                self.params.data_ptr(),
                action.data_ptr(),
                self.counts.data_ptr(),
                values.data_ptr(),
                flags.data_ptr(),
                e.ring_radius,
                e.RING_TIMEOUT,
                e.MAX_STEPS,
                e.n,
                e.v2,
                e.v3,
                self.p_stride,
            )
        return values, flags

    def step(self, e, action):
        values, flags = self.simulate(e, action)
        term, trunc, passed, done = flags.unbind(1)
        if not self.metal and not self.cuda and e.soaring:
            e._refresh_thermals()
        if not self.metal and not self.cuda and passed.any():
            heading = torch.atan2(e.vel[:, 1], e.vel[:, 0])
            e.spawn_ring(passed, e.ring_pos.clone(), heading)
            e.prev_dist.copy_((e.ring_pos - e.pos).norm(dim=-1))
        reward, power, energy = values.unbind(1)
        return (
            reward,
            term,
            trunc,
            {"passed": passed, "rings": e.rings.clone(), "done": done, "power": power, "energy": energy},
        )


def flight_policy(env, model):
    """Build a CPU inference callable for one immutable feedforward checkpoint."""
    if (
        sys.platform != "darwin"
        or env.n != 1
        or not env.kernel
        or env.kernel.metal
        or env.kernel.cuda
        or getattr(model, "recurrent", False)
    ):
        return model.act_deterministic
    width = env.N_OBS
    n_act = env.N_ACT
    layers = list(model.actor)
    sizes = [width, 256, 256, 128, n_act]
    if len(layers) != 7 or any(
        not isinstance(layer, torch.nn.ELU) or layer.alpha != 1 for layer in layers[1::2]
    ):
        return model.act_deterministic
    parts = [model.norm.mean, model.norm.var.sqrt() + 1e-6]
    for layer, i, j in zip(layers[::2], sizes, sizes[1:]):
        if not isinstance(layer, torch.nn.Linear) or layer.weight.shape != (j, i) or layer.bias is None:
            return model.act_deterministic
        parts.extend([layer.weight.flatten(), layer.bias])
    packed = torch.cat(parts).detach().to(device="cpu", dtype=torch.float32)
    policy = env.kernel.lib.policy
    policy.argtypes = [ct.c_void_p] * 3 + [ct.c_int, ct.c_int]
    policy.restype = None

    def infer(obs):
        if obs.shape != (1, width) or obs.device.type != "cpu" or obs.dtype != torch.float32:
            return model.act_deterministic(obs)
        obs = obs.contiguous()
        result = torch.empty((1, n_act), dtype=torch.float32, device="cpu")
        policy(obs.data_ptr(), packed.data_ptr(), result.data_ptr(), width, n_act)
        return result

    return infer
