"""Optional shared C++ / Metal backend. Torch owns every simulation buffer."""

import ctypes as ct
import functools
import hashlib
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
    lib.simulate.argtypes = [ct.c_void_p] * 6 + [ct.c_float, ct.c_long, ct.c_long, ct.c_int, ct.c_bool]
    lib.observations.argtypes = [ct.c_void_p] * 3 + [ct.c_int, ct.c_bool]
    lib.simulate.restype = lib.observations.restype = None
    return lib


@functools.lru_cache(None)
def metal_library(full):
    return torch.mps.compile_shader(f"#define FULL {str(full).lower()}\n" + SOURCE.read_text())


def parameters(e):
    inertia = e.I_body if e.v2 else e.I
    zeros = [0.0] * 3
    return [
        e.DT / e.SUBSTEPS,
        e.SUBSTEPS,
        e.MASS,
        e.M_body if e.v2 else e.MASS,
        0.6125 * e.BODY_CDA,
        e.WING_INCIDENCE,
        *e.TAIL_AREA,
        *e.SHOULDER,
        *e.TAIL_POS,
        *inertia.tolist(),
        *e.seg_r.tolist(),
        *e.seg_area.tolist(),
        *(e.seg_chord.tolist() if e.v2 else zeros),
        *(e.seg_mass / 2).tolist(),
        *e.j_lo.tolist(),
        *e.j_hi.tolist(),
        *e.j_rate.tolist(),
        *e.kp[:3].tolist(),
        *e.kd[:3].tolist(),
        *e.tau_max[:3].tolist(),
        e.X_AERO,
        *(e.m_off if e.v2 else [0, 0]),
        e.QD_MAX_V2,
        e.e_max,
        e.WEAK if e.energy_budget else 1,
        e.BASAL_W_PER_KG * e.MASS * e.DT if e.energy_budget else 0,
        e.RING_FOOD * e.e_max,
        e.energy_cost / e.MASS if e.v2 else 0,
        e.DT,
        *e.START_SPEED,
        max(1.0, sum(e.START_SPEED) / 20),
        float(e.soaring),
        e.Z0,
        e.THERMAL_TOP,
        e.SINK,
        e.WIND_MAX,
        *e.THERMAL_W,
        *e.THERMAL_R,
    ]


class Kernel:
    def __init__(self, e):
        self.metal = torch.device(e.dev).type == "mps"
        self.lib = metal_library(e.v2) if self.metal else cpu_library()
        self.params = torch.tensor(parameters(e), **e.f)
        if self.params.numel() != 87 or e.N_THERMALS != 6:
            raise RuntimeError("unexpected bird parameter layout")
        self.state = torch.zeros((e.n, 79), **e.f)
        self.counts = torch.empty((e.n, 3), dtype=torch.long, device=e.dev)
        # Expose the packed arrays as normal tensor views for reset and ring spawning.
        offset = 0
        for name, width in [
            ("pos", 3),
            ("vel", 3),
            ("quat", 4),
            ("omega", 3),
            ("joints", 9),
            ("target", 9),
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
        ]:
            old = getattr(e, name)
            # Legacy massless birds use only four of the six joint velocity slots.
            size = old.numel() // e.n
            view = self.state[:, offset : offset + size].view_as(old)
            view.copy_(old)
            setattr(e, name, view)
            offset += width
        for index, name in enumerate(("steps", "since_ring", "rings")):
            view = self.counts[:, index]
            view.copy_(getattr(e, name))
            setattr(e, name, view)

    def reset(self, e, mask):
        if mask.shape != (e.n,) or mask.dtype != torch.bool or mask.device != self.state.device:
            raise ValueError("expected one boolean reset flag per bird")
        self.lib.reset_birds(
            self.state,
            self.params,
            self.counts,
            mask.contiguous(),
            torch.rand((34 if e.soaring else 8, e.n), **e.f),
            threads=e.n,
        )

    def obs(self, e):
        output = torch.empty((e.n, e.N_OBS), **e.f)
        if self.metal:
            self.lib.observations(self.state, self.params, output, threads=e.n)
        else:
            self.lib.observations(self.state.data_ptr(), self.params.data_ptr(), output.data_ptr(), e.n, e.v2)
        return output

    def simulate(self, e, action):
        if action.shape != (e.n, 9) or action.dtype != torch.float32 or action.device != self.state.device:
            raise ValueError("expected float32 actions shaped (birds, 9) on the simulation device")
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
                torch.rand((27 if e.soaring else 3, e.n), **e.f),
                threads=e.n,
            )
        else:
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
            )
        return values, flags

    def step(self, e, action):
        values, flags = self.simulate(e, action)
        term, trunc, passed, done = flags.unbind(1)
        if not self.metal and e.soaring:
            e._refresh_thermals()
        if not self.metal and passed.any():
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
    """Build a CPU inference callable for one immutable checkpoint."""
    if sys.platform != "darwin" or env.n != 1 or not env.kernel or env.kernel.metal:
        return model.act_deterministic
    width = env.N_OBS
    layers = list(model.actor)
    sizes = [width, 256, 256, 128, 9]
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
    policy.argtypes = [ct.c_void_p] * 3 + [ct.c_int]
    policy.restype = None

    def infer(obs):
        if obs.shape != (1, width) or obs.device.type != "cpu" or obs.dtype != torch.float32:
            return model.act_deterministic(obs)
        obs = obs.contiguous()
        result = torch.empty((1, 9), dtype=torch.float32, device="cpu")
        policy(obs.data_ptr(), packed.data_ptr(), result.data_ptr(), width)
        return result

    return infer
