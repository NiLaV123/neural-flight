"""
Batched 6-DOF flapping-bird flight simulator, written in PyTorch with native CPU,
Apple Metal, and optional CUDA acceleration so thousands of birds fly in parallel.

Frames: world = (x east, y north, z up). Body = (x forward, y left, z up).

Physics:
  * rigid body: position, velocity, orientation quaternion, body angular velocity
  * gravity, Euler's rotation equations with an inertia tensor
  * blade-element aerodynamics: each wing is split into spanwise segments, the
    tail is one surface. For every surface the local airflow includes body
    velocity, rotation (w x r) AND the surface's own motion from the joints, so
    a downstroke really pushes air and produces lift/thrust.
  * lift/drag from angle of attack with a stall model, body drag
  * wing physics, four versions (checkpoints remember which one they used):
      "wings-v3": articulated folding wings. Adds a left/right wrist fold joint
        that sweeps and tucks the outer two-thirds of each wing inward on
        upstrokes and high-speed dives, dynamically reducing exposed wing area
        and moment of inertia inside the coupled 12-DOF body+shoulder solver.
      "wings-v2" (default): full wing dynamics. Each wing has mass spread along
        its span and chord. Flap, sweep and twist are driven by torque-limited
        muscles against wing inertia, aero load, gravity, and rotating-frame
        terms in a coupled 12-DOF solve.
      "wings-v1": flap and sweep have mass and momentum; twist is a servo.
      "massless": the original model; every joint is an ideal rate-limited servo.
  * energy budget (option): muscle work and resting metabolism drain a reserve;
    each ring passed is food. An exhausted bird's muscles are weak, so it must glide.
  * soaring (option): wind with a realistic boundary-layer profile (stronger
    higher up), rising thermals and gentle sink between them.
  * generalist / custom morphology: train one morphology-conditioned policy
    across all species & continuous wing shapes, or fly any custom/evolved bird.
  * domain randomization (option): turbulent Ornstein-Uhlenbeck wind gusts plus
    per-episode air density and left/right muscle perturbations.

Controls (9 per bird for massless/v1/v2, 11 for wings-v3, each in [-1, 1]):
  0..2  left wing:  flap (dihedral), sweep (fore/aft), twist (incidence)
  3..5  right wing: flap, sweep, twist
  6..8  tail:       pitch (elevator), tilt (roll -> yaw/side force), spread (area)
  9..10 wrists (wings-v3): left fold, right fold (0 = extended, +1 = tucked)
"""
import math
import os
import subprocess
import warnings

import torch
import torch.nn.functional as tnf

RHO = 1.225
G = 9.81

MORPH_KEYS = ("mass", "half_span", "chord", "flap_strength", "tail_frac")
MORPH_BOUNDS = {
    "mass": (0.03, 8.5),
    "half_span": (0.12, 1.55),
    "chord": (0.055, 0.40),
    "flap_strength": (1.2, 3.0),
    "tail_frac": (0.40, 0.95),
}


def quat_mul(a, b):
    aw, ax, ay, az = a.unbind(-1)
    bw, bx, by, bz = b.unbind(-1)
    return torch.stack([
        aw * bw - ax * bx - ay * by - az * bz,
        aw * bx + ax * bw + ay * bz - az * by,
        aw * by - ax * bz + ay * bw + az * bx,
        aw * bz + ax * by - ay * bx + az * bw,
    ], -1)


def quat_to_mat(q):
    w, x, y, z = q.unbind(-1)
    return torch.stack([
        1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y),
        2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x),
        2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y),
    ], -1).reshape(q.shape[:-1] + (3, 3))


def rot_x(a):
    c, s, o, z = torch.cos(a), torch.sin(a), torch.ones_like(a), torch.zeros_like(a)
    return torch.stack([o, z, z, z, c, -s, z, s, c], -1).reshape(a.shape + (3, 3))


def rot_y(a):
    c, s, o, z = torch.cos(a), torch.sin(a), torch.ones_like(a), torch.zeros_like(a)
    return torch.stack([c, z, s, z, o, z, -s, z, c], -1).reshape(a.shape + (3, 3))


def rot_z(a):
    c, s, o, z = torch.cos(a), torch.sin(a), torch.ones_like(a), torch.zeros_like(a)
    return torch.stack([c, -s, z, s, c, z, z, z, o], -1).reshape(a.shape + (3, 3))


def skew(r):
    """Cross-product matrix: skew(r) @ v == r x v.  r [..., 3] -> [..., 3, 3]."""
    x, y, z = r.unbind(-1)
    o = torch.zeros_like(x)
    return torch.stack([o, -z, y, z, o, -x, -y, x, o], -1).reshape(r.shape + (3,))


def spd_inverse(M):
    """Inverse of a batch of small symmetric positive-definite matrices [n, k, k] by Gauss-Jordan
    elimination without pivoting (safe for SPD). Plain tensor ops, so torch.compile fuses it on any
    GPU instead of falling back to a generic linear-algebra kernel."""
    n, k, _ = M.shape
    eye = torch.eye(k, dtype=M.dtype, device=M.device)
    A = torch.cat([M, eye.expand(n, k, k)], -1)
    for i in range(k):
        piv = A[:, i:i + 1, :] / A[:, i:i + 1, i:i + 1]
        A = A - (A[:, :, i:i + 1] - eye[:, i:i + 1]) * piv
    return A[:, :, k:]


def mv(m, v):  # batched matrix @ vector
    return (m @ v.unsqueeze(-1)).squeeze(-1)


def _species(mass, half_span, chord, speed, ring_min_r, substeps=4, wing_frac=0.07, flap_strength=2.0,
             tail_frac=0.63, colors=("#3b4a63", "#d9dde6", "#2d3a50"), energy_per_kg=2500.0):
    """Build a species from a few measurements; everything else scales from the
    original 0.8 kg / 1.2 m-span bird ("hawk")."""
    L = half_span / 0.6
    k_inertia = (mass / 0.8) * L ** 2
    return dict(
        MASS=float(mass), HALF_SPAN=float(half_span), CHORD=float(chord),
        INERTIA=tuple(float(i * k_inertia) for i in (0.030, 0.035, 0.060)),
        SHOULDER=(0.0, float(0.06 * L), float(0.02 * L)),
        TAIL_POS=(float(-0.38 * L), 0.0, 0.0),
        TAIL_AREA=tuple(float(a * (chord / 0.20) * L * tail_frac / 0.63) for a in (0.02, 0.06)),
        BODY_CDA=float(0.006 * (mass / 0.8) ** (2 / 3)),
        START_SPEED=(float(speed[0]), float(speed[1])),
        RING_MIN_R=float(ring_min_r),
        SUBSTEPS=int(substeps),
        WING_MASS=float(wing_frac * mass),
        FLAP_STRENGTH=float(flap_strength),
        TAIL_FRAC=float(tail_frac),
        SCALE=float(L),
        COLORS=tuple(colors),
        ENERGY_PER_KG=float(energy_per_kg),
    )


def build_species_params(mass, half_span, chord, flap_strength=2.0, tail_frac=0.63, substeps=None, colors=None):
    """Derive a full species parameter dict from the 5 morphology genes."""
    mass = float(max(MORPH_BOUNDS["mass"][0], min(MORPH_BOUNDS["mass"][1], mass)))
    half_span = float(max(MORPH_BOUNDS["half_span"][0], min(MORPH_BOUNDS["half_span"][1], half_span)))
    chord = float(max(MORPH_BOUNDS["chord"][0], min(MORPH_BOUNDS["chord"][1], chord)))
    flap_strength = float(max(MORPH_BOUNDS["flap_strength"][0], min(MORPH_BOUNDS["flap_strength"][1], flap_strength)))
    tail_frac = float(max(MORPH_BOUNDS["tail_frac"][0], min(MORPH_BOUNDS["tail_frac"][1], tail_frac)))
    wing_loading = mass / max(1e-4, 2.0 * half_span * chord)
    cruise = max(5.5, min(18.0, 5.4 * (wing_loading ** 0.42)))
    speed = (cruise * 0.85, cruise * 1.15)
    ring_min_r = max(1.0, min(3.2, 1.0 + 1.45 * (half_span ** 0.7)))
    if substeps is None:
        substeps = 8 if mass < 0.1 else (6 if mass < 0.5 else 4)
    if colors is None:
        # Distinctive plumage tinted by aspect ratio & size for custom/evolved birds.
        ar = (2.0 * half_span) / chord
        if ar > 10.0:
            colors = ("#dce8f0", "#2f3d4c", "#c8d9e6")
        elif mass > 2.5:
            colors = ("#5c3d28", "#a87e52", "#ede6da")
        elif mass < 0.25:
            colors = ("#8d5b34", "#d9ad7c", "#5e3c23")
        else:
            colors = ("#2c5868", "#9ee6d4", "#1f3e4d")
    return _species(mass, half_span, chord, speed, ring_min_r, substeps=substeps,
                    flap_strength=flap_strength, tail_frac=tail_frac, colors=colors)


def morph_from_spec(spec):
    return {
        "mass": float(spec["MASS"]),
        "half_span": float(spec["HALF_SPAN"]),
        "chord": float(spec["CHORD"]),
        "flap_strength": float(spec["FLAP_STRENGTH"]),
        "tail_frac": float(spec["TAIL_FRAC"]),
    }


def morph_features(spec):
    """Normalized 5-float morphology vector fed to generalist policies."""
    return [
        (math.log(spec["MASS"]) - math.log(0.8)) / 2.5,
        (math.log(spec["HALF_SPAN"]) - math.log(0.6)) / 1.2,
        (math.log(spec["CHORD"]) - math.log(0.20)) / 1.0,
        (spec["FLAP_STRENGTH"] - 2.0) / 0.6,
        (spec["TAIL_FRAC"] - 0.63) / 0.2,
    ]


# name: (mass kg, half span m, chord m, launch speed range m/s, smallest ring radius m, ...)
SPECIES = {
    "sparrow":   _species(0.03, 0.12, 0.065, (6.0, 8.0), 1.0, substeps=8, flap_strength=2.6,
                          colors=("#7a5a3a", "#c9a882", "#5a4030")),
    "pigeon":    _species(0.35, 0.33, 0.11, (8.5, 11.5), 1.5, substeps=6, colors=("#6b7280", "#c4c9d4", "#4b5563")),
    "hawk":      _species(0.8, 0.6, 0.20, (8.0, 11.0), 2.0),
    "eagle":     _species(4.5, 1.05, 0.33, (10.5, 13.5), 2.5, flap_strength=1.8, colors=("#4a3423", "#8a6a4a", "#f2efe8")),
    "albatross": _species(8.5, 1.5, 0.18, (14.0, 18.0), 3.0, flap_strength=1.4, tail_frac=0.5,
                          colors=("#f4f4f2", "#33302c", "#e8e8e6")),
}
SPECIES_INFO = {
    "sparrow": "Tiny, fast-flapping songbird (30 g, 24 cm span)",
    "pigeon": "Agile all-rounder (350 g, 66 cm span)",
    "hawk": "The original bird (800 g, 1.2 m span)",
    "eagle": "Big, broad wings, slow powerful beats (4.5 kg, 2.1 m span)",
    "albatross": "Long, thin soaring wings, needs speed (8.5 kg, 3 m span)",
    "generalist": "One policy across all 5 species & randomized wing shapes",
}


def sample_generalist_specs(n, generator=None):
    """Build a diverse fleet of N bird morphologies spanning all 5 species plus
    continuous allometric variations (mass, span, chord, strength, tail area)."""
    names = list(SPECIES)
    specs = []
    # Half exact species (stratified), half continuous allometric morphologies.
    u = torch.rand(n, 5, generator=generator).tolist()
    for i in range(n):
        if i % 2 == 0:
            base = dict(SPECIES[names[(i // 2) % len(names)]])
            base["SUBSTEPS"] = 6
            specs.append(base)
        else:
            u0, u1, u2, u3, u4 = u[i]
            mass = math.exp(math.log(0.03) + u0 * (math.log(8.5) - math.log(0.03)))
            span_nom = 0.6 * (mass / 0.8) ** 0.37
            chord_nom = 0.20 * (mass / 0.8) ** 0.30
            half_span = span_nom * (0.72 + 0.56 * u1)
            chord = chord_nom * (0.70 + 0.60 * u2)
            strength = 1.35 + 1.40 * u3
            tail_frac = 0.45 + 0.42 * u4
            specs.append(build_species_params(mass, half_span, chord, strength, tail_frac, substeps=6))
    return specs


def obs_mirror_spec(physics="wings-v2", generalist=False):
    """Return (perm, sign) index tensors for exact left-right sagittal mirror of observations."""
    n_act = BirdEnv.n_act(physics)
    n_obs = BirdEnv.n_obs(physics, generalist=generalist)
    perm = list(range(n_obs))
    sign = [1.0] * n_obs
    # v_b.y (1), omega.x (3), omega.z (5), g_b.y (7),
    # to_ring_u.y (10), to_ring_c.y (14), ring_n.y (17)
    for idx in (1, 3, 5, 7, 10, 14, 17):
        sign[idx] = -1.0

    def swap_joints(base):
        for k in range(3):
            perm[base + k], perm[base + 3 + k] = base + 3 + k, base + k
        sign[base + 7] = -1.0  # tail tilt flips sign
        if n_act == 11:
            perm[base + 9], perm[base + 10] = base + 10, base + 9

    swap_joints(20)
    swap_joints(20 + n_act)
    off = 20 + 2 * n_act
    if physics == "wings-v1":
        # qd: [L_flap, L_sweep, R_flap, R_sweep]
        perm[off + 0], perm[off + 2] = off + 2, off + 0
        perm[off + 1], perm[off + 3] = off + 3, off + 1
        off += 4
    elif physics in ("wings-v2", "wings-v3"):
        # qd: [L_flap, L_sweep, L_twist, R_flap, R_sweep, R_twist]
        for k in range(3):
            perm[off + k], perm[off + 3 + k] = off + 3 + k, off + k
        off += 6
        off += 1  # energy unchanged
        # wind_b (3): flip y; to_th (3): flip y; th_strength (1): unchanged
        sign[off + 1] = -1.0
        sign[off + 4] = -1.0
        off += 7
    # generalist morphology features (5) are symmetric -> unchanged
    return perm, sign


def act_mirror_spec(physics="wings-v2"):
    """Return (perm, sign) index lists for exact left-right sagittal mirror of actions."""
    n_act = BirdEnv.n_act(physics)
    perm = list(range(n_act))
    sign = [1.0] * n_act
    for k in range(3):
        perm[k], perm[3 + k] = 3 + k, k
    sign[7] = -1.0  # tail tilt flips sign
    if n_act == 11:
        perm[9], perm[10] = 10, 9
    return perm, sign


class BirdEnv:
    # ---- bird parameters ----
    MASS = 0.8
    INERTIA = (0.030, 0.035, 0.060)          # roll, pitch, yaw  (kg m^2)
    N_SEG = 3                                # blade elements per wing
    HALF_SPAN = 0.6
    CHORD = 0.20
    SHOULDER = (0.0, 0.06, 0.02)             # left shoulder; right is mirrored
    TAIL_POS = (-0.38, 0.0, 0.0)
    TAIL_AREA = (0.02, 0.06)                 # min/max spread
    TAIL_FRAC = 0.63
    BODY_CDA = 0.006

    # joint ranges (rad): (min, max)
    FLAP = (-0.7, 1.0)
    SWEEP = (-0.45, 0.45)
    TWIST = (-0.6, 0.6)
    TAIL_PITCH = (-0.7, 0.7)
    TAIL_TILT = (-0.8, 0.8)
    TAIL_SPREAD = (0.0, 1.0)
    FOLD = (0.0, 1.15)                       # wings-v3 wrist fold (rad), 0 = straight, 1.15 = tucked
    # max joint speeds (rad/s) - servos
    JOINT_RATE = (18.0, 8.0, 12.0, 18.0, 8.0, 12.0, 8.0, 8.0, 6.0)
    FOLD_RATE = 14.0
    FOLD_AREA_DROP = 0.38                    # outer wing feather overlap reduction at sin(fold)=1

    WING_INCIDENCE = 0.06
    START_SPEED = (8.0, 11.0)                # launch speed range (m/s)
    RING_MIN_R = 2.0
    WING_MASS = 0.056                        # per wing (kg)
    FLAP_STRENGTH = 2.0                      # max flap torque, in units of m*g*half_span
    SCALE = 1.0
    COLORS = ("#3b4a63", "#d9dde6", "#2d3a50")
    DYN = (0, 1, 3, 4)                       # joints with real dynamics: flap & sweep of each wing
    DYN_DAMP = 0.7                           # servo damping ratio
    DYN_FREQ = (55.0, 40.0)                  # servo stiffness (rad/s natural freq, unloaded) flap, sweep
    QD_MAX = 80.0                            # cap on joint speed (rad/s); wings-v2/v3 uses QD_MAX_V2
    QD_MAX_V2 = 150.0                        # wings-v2/v3: safety cap only, rarely reached
    # wings-v2/v3: chordwise layout relative to the twist axis (fractions of chord, + = forward)
    X_AERO = -0.05                           # aerodynamic centre sits just behind the twist axis
    X_MASS = -0.15                           # wing mass centroid
    TWIST_FREQ = 70.0
    TWIST_STRENGTH = 0.15                    # max twist torque, units of m*g*chord (x FLAP_STRENGTH)
    # energy budget
    ENERGY_PER_KG = 2500.0                   # reserve (J/kg)
    BASAL_W_PER_KG = 3.0                     # resting metabolism
    RING_FOOD = 0.2                          # fraction of the reserve restored per ring
    WEAK = 0.1                               # muscle strength when exhausted
    # soaring
    N_THERMALS = 6
    Z0 = 0.03                                # surface roughness (m) for the wind profile
    WIND_MAX = 7.0                           # wind speed at 10 m (m/s), random per episode
    THERMAL_W = (1.5, 4.5)                   # thermal core updraft (m/s)
    THERMAL_R = (15.0, 35.0)                 # thermal radius (m)
    THERMAL_TOP = 120.0
    SINK = 0.3                               # gentle sink between thermals (m/s)
    # domain randomization (gusts & air/muscle perturbation)
    GUST_SIGMA = 2.2                         # steady-state OU gust RMS (m/s)
    GUST_DECAY = 0.96                        # per-control-step gust autocorrelation
    PHYSICS = ("massless", "wings-v1", "wings-v2", "wings-v3")

    # ---- task parameters ----
    DT = 0.02                 # control step (50 Hz)
    SUBSTEPS = 4              # physics at 200 Hz
    MAX_STEPS = 2000          # 40 s episodes
    RING_TIMEOUT = 600        # 12 s to reach each ring
    N_OBS = 52                # wings-v2 default; see n_obs()
    N_ACT = 9                 # default for legacy callers; see n_act()

    @staticmethod
    def n_act(physics="wings-v2"):
        return 11 if physics == "wings-v3" else 9

    @staticmethod
    def n_obs(physics="wings-v2", generalist=False):
        base = {"massless": 38, "wings-v1": 42, "wings-v2": 52, "wings-v3": 56}[physics]
        return base + (5 if generalist else 0)

    def __init__(self, num_envs, device, ring_radius=None, compile=False, species="hawk", physics="wings-v2",
                 energy_cost=0.0, energy_budget=False, soaring=False, wing_dynamics=None, native=None,
                 generalist=False, morph=None, morph_batch=None, domain_rand=False):
        if wing_dynamics is not None:          # older API
            physics = "wings-v1" if wing_dynamics else "massless"
        if physics not in self.PHYSICS:
            raise ValueError(f"unknown physics {physics!r}; choose from {', '.join(self.PHYSICS)}")
        if physics not in ("wings-v2", "wings-v3") and (energy_budget or soaring):
            raise ValueError("the energy budget and soaring need physics='wings-v2' or 'wings-v3'")
        if species == "generalist":
            generalist = True
        elif species not in SPECIES and morph is None and morph_batch is None:
            raise ValueError(f"unknown species {species!r}; choose from {', '.join(SPECIES_INFO)}")

        self.species = species
        self.generalist = bool(generalist)
        self.domain_rand = bool(domain_rand)
        self.physics = physics
        self.v3 = physics == "wings-v3"
        self.v2 = physics in ("wings-v2", "wings-v3")
        self.wing_dynamics = physics != "massless"
        self.energy_cost = energy_cost
        self.energy_budget = energy_budget
        self.soaring = soaring
        self.n = num_envs
        self.dev = device
        self.static_masks = torch.device(device).type in ("cuda", "mps")
        f = dict(device=device, dtype=torch.float32)
        self.f = f

        # Determine morphology specifications (single species, custom morph, or per-bird fleet).
        self.per_bird = False
        self.morph_specs = None
        if morph_batch is not None:
            if len(morph_batch) != num_envs:
                raise ValueError("morph_batch length must match num_envs")
            specs = [
                build_species_params(**m, substeps=6) if "MASS" not in m else dict(m, SUBSTEPS=6)
                for m in morph_batch
            ]
            self.morph_specs = specs
            self.per_bird = True
            rep = specs[0]
            self.custom_morph = morph_from_spec(rep)
        elif species == "generalist" and morph is None:
            specs = sample_generalist_specs(num_envs)
            self.morph_specs = specs
            self.per_bird = True
            rep = dict(SPECIES["hawk"], SUBSTEPS=6)
            self.custom_morph = None
        elif morph is not None:
            rep = build_species_params(**morph) if "MASS" not in morph else dict(morph)
            self.custom_morph = morph_from_spec(rep)
        else:
            rep = SPECIES[species]
            self.custom_morph = None

        for k, v in rep.items():
            setattr(self, k, v)
        if self.per_bird:
            self.SUBSTEPS = 6
            self.RING_MIN_R = 2.0

        self.N_ACT = self.n_act(physics)
        self.N_OBS = self.n_obs(physics, generalist=self.generalist)
        if self.v2:
            self.DYN = (0, 1, 2, 3, 4, 5)
        if ring_radius is None:
            ring_radius = 2 * self.RING_MIN_R
        self._ring_radius = ring_radius
        self._ring_radius_tensor = torch.tensor(ring_radius, **f)
        self._eye3 = torch.eye(3, **f)
        self._env_idx = torch.arange(num_envs, device=device)
        self._soar_pad = torch.zeros(num_envs, 7, **f)

        lo = [self.FLAP[0], self.SWEEP[0], self.TWIST[0]] * 2 + [
            self.TAIL_PITCH[0], self.TAIL_TILT[0], self.TAIL_SPREAD[0]
        ]
        hi = [self.FLAP[1], self.SWEEP[1], self.TWIST[1]] * 2 + [
            self.TAIL_PITCH[1], self.TAIL_TILT[1], self.TAIL_SPREAD[1]
        ]
        rates = list(self.JOINT_RATE)
        if self.v3:
            lo += [self.FOLD[0], self.FOLD[0]]
            hi += [self.FOLD[1], self.FOLD[1]]
            rates += [self.FOLD_RATE, self.FOLD_RATE]
        self.j_lo = torch.tensor(lo, **f)
        self.j_hi = torch.tensor(hi, **f)
        self.j_rate = torch.tensor(rates, **f)

        self.ex = torch.tensor([1.0, 0, 0], **f)
        self.ey = torch.tensor([0.0, 1.0, 0], **f)
        self.ez = torch.tensor([0.0, 0, 1.0], **f)
        self.mirror = torch.tensor([1.0, -1.0, 1.0], **f)
        self.down = torch.tensor([0.0, 0, -1.0], **f)

        # Build broadcastable physical constants ([1, ...] for single bird, [N, ...] for fleet).
        specs_for_tensors = self.morph_specs if self.per_bird else [rep]
        self._build_morphology_tensors(specs_for_tensors)

        self.dyn_idx = torch.tensor(self.DYN, device=device)
        kin = torch.ones(self.N_ACT, dtype=torch.bool, device=device)
        if self.wing_dynamics:
            kin[self.dyn_idx] = False
        self.kin_mask = kin.to(torch.float32)

        z = lambda *s: torch.zeros((num_envs,) + s, **f)
        self.pos, self.vel = z(3), z(3)
        self.quat = z(4)
        self.omega = z(3)             # body frame
        self.joints = z(self.N_ACT)
        self.target = z(self.N_ACT)
        self.qd = z(len(self.DYN))    # velocities of the joints with dynamics
        self.rdot = z(2 * self.N_SEG + 1, 3)   # surface / wing-mass velocities relative to body
        self.work = z()               # muscle work done in the last control step (J)
        self.acc = z(3)               # body-frame inertial acceleration of the body (wings-v2/v3)
        self.dom = z(3)               # body angular acceleration (wings-v2/v3)
        self.e_max = float(self.ENERGY_PER_KG * self.MASS)
        self.energy = self._e_max.expand(num_envs).clone()
        self.wind_ref, self.wind_dir = z(), z(2)
        self.therm = z(self.N_THERMALS, 4)     # x, y, core updraft, radius
        self.gust = z(3)                       # OU 3D turbulent gust velocity (m/s)
        self.rho_scale = torch.ones(num_envs, **f)
        self.muscle_scale = torch.ones(num_envs, 2, **f)  # left/right muscle scaling (domain_rand)
        self.ring_pos, self.ring_n = z(3), z(3)
        self.prev_dist = z()
        self.steps = torch.zeros(num_envs, dtype=torch.long, device=device)
        self.since_ring = torch.zeros_like(self.steps)
        self.rings = torch.zeros_like(self.steps)

        impl = self._substep_v2 if self.v2 else (self._substep_dyn if self.wing_dynamics else self._substep_impl)
        self._substep = self._compiled(impl, "_substep", "Physics") if compile else impl
        self.kernel = None
        self._reset = self._reset_impl
        self.reset(torch.ones(num_envs, dtype=torch.bool, device=device))

        if native is None:
            native = os.environ.get("NEURAL_FLIGHT_NATIVE", "1") != "0"
        if native and physics != "wings-v1" and torch.device(device).type in ("cpu", "mps", "cuda"):
            try:
                from fast_flight import Kernel
                self.kernel = Kernel(self)
            except (OSError, RuntimeError, AttributeError, subprocess.SubprocessError) as exc:
                if torch.device(device).type != "cuda":
                    warnings.warn(f"Native flight kernel unavailable, using PyTorch: {exc}")
        if compile and self.static_masks and self.kernel is None:
            self._reset = self._compiled(self._reset_impl, "_reset", "Reset")
            self._transition = self._compiled(self._transition, "_transition", "Environment transition")
            self._observe = self._compiled(self._observe, "_observe", "Observations")

    def _build_morphology_tensors(self, specs):
        """Populate both single-bird compatibility attributes and batched [B, ...] tensors."""
        f, S = self.f, self.N_SEG
        B = len(specs)
        frac = (torch.arange(S, **f) + 0.5) / S
        taper = 1.15 - 0.3 * frac
        taper = taper / taper.sum() * S  # mean = 1

        masses = torch.tensor([s["MASS"] for s in specs], **f)                         # [B]
        spans = torch.tensor([s["HALF_SPAN"] for s in specs], **f)                     # [B]
        chords = torch.tensor([s["CHORD"] for s in specs], **f)                        # [B]
        inertias = torch.tensor([s["INERTIA"] for s in specs], **f)                    # [B, 3]
        shoulders = torch.tensor([s["SHOULDER"] for s in specs], **f)                  # [B, 3]
        tail_pos = torch.tensor([s["TAIL_POS"] for s in specs], **f)                   # [B, 3]
        tail_area = torch.tensor([s["TAIL_AREA"] for s in specs], **f)                 # [B, 2]
        body_cda = torch.tensor([s["BODY_CDA"] for s in specs], **f)                   # [B]
        wing_mass = torch.tensor([s["WING_MASS"] for s in specs], **f)                 # [B]
        flap_str = torch.tensor([s["FLAP_STRENGTH"] for s in specs], **f)              # [B]
        start_lo = torch.tensor([s["START_SPEED"][0] for s in specs], **f)             # [B]
        start_hi = torch.tensor([s["START_SPEED"][1] for s in specs], **f)             # [B]
        e_per_kg = torch.tensor([s["ENERGY_PER_KG"] for s in specs], **f)              # [B]

        seg_r = spans.unsqueeze(1) * frac.unsqueeze(0)                                 # [B, S]
        seg_area = taper.unsqueeze(0) * (chords * spans / S).unsqueeze(1)              # [B, S]
        seg_chord = seg_area / (spans / S).unsqueeze(1)                                # [B, S]
        seg_mass = wing_mass.unsqueeze(1) * (seg_area / seg_area.sum(1, keepdim=True)) # [B, S]
        J = (seg_mass * seg_r ** 2).sum(1) + 1e-6                                      # [B]
        mgL = masses * G * spans                                                       # [B]
        mgc = masses * G * chords                                                      # [B]

        self._mass = masses                                                            # [B]
        self._half_span = spans                                                        # [B]
        self._chord = chords                                                           # [B]
        self._body_cda = body_cda                                                      # [B]
        self._I_b = inertias                                                           # [B, 3]
        self._seg_r_b = seg_r                                                          # [B, S]
        self._seg_area_b = seg_area                                                    # [B, S]
        self._seg_chord_b = seg_chord                                                  # [B, S]
        self._seg_mass_b = seg_mass                                                    # [B, S]
        self._shoulder_b = shoulders                                                   # [B, 3]
        self._sh2_b = torch.stack([shoulders, shoulders * self.mirror], 1)             # [B, 2, 3]
        self._tail_pos_b = tail_pos                                                    # [B, 3]
        self._tail_area_b = tail_area                                                  # [B, 2]
        self._start_lo = start_lo                                                      # [B]
        self._start_hi = start_hi                                                      # [B]
        self._spacing = torch.clamp((start_lo + start_hi) / 20.0, min=1.0)             # [B]
        self._e_max = e_per_kg * masses                                                # [B]
        self._wrist_r_b = spans / float(S)                                             # [B]
        self.morph_vec = torch.tensor([morph_features(s) for s in specs], **f)         # [B, 5]
        if B == 1:
            self.morph_vec = self.morph_vec.expand(self.n, 5).contiguous()

        # Legacy 1D attributes for single-species compatibility & external consumers
        self.I = inertias[0]
        self.seg_r = seg_r[0]
        self.seg_area = seg_area[0]
        self.seg_chord = seg_chord[0]
        self.seg_mass = seg_mass[0]
        self.shoulder = shoulders[0]
        self.sh2 = self._sh2_b[0]
        self.tail_pos = tail_pos[0]
        self.J = J[0]

        wf, ws = self.DYN_FREQ
        if self.v2:
            self.m_off = (self.X_MASS + 12 ** -0.5, self.X_MASS - 12 ** -0.5)
            span_dirs = torch.stack([self.ey, -self.ey])                               # [2, 3]
            xs = torch.cat([o * seg_chord for o in self.m_off], 1)                     # [B, 2S]
            r0 = (self._sh2_b.unsqueeze(2)
                  + span_dirs.view(1, 2, 1, 3) * seg_r.repeat(1, 2).view(B, 1, 2 * S, 1)
                  + xs.view(B, 1, 2 * S, 1) * self.ex)                                 # [B, 2, 2S, 3]
            m_half = (seg_mass / 2).repeat(1, 2).view(B, 1, 2 * S)                     # [B, 1, 2S]
            Iw = torch.stack([
                (m_half * (r0[..., 1] ** 2 + r0[..., 2] ** 2)).sum((1, 2)),
                (m_half * (r0[..., 0] ** 2 + r0[..., 2] ** 2)).sum((1, 2)),
                (m_half * (r0[..., 0] ** 2 + r0[..., 1] ** 2)).sum((1, 2)),
            ], -1)                                                                     # [B, 3]
            self._I_body_b = torch.maximum(inertias - Iw, 0.3 * inertias)              # [B, 3]
            self._m_wing_b = (seg_mass / 2).repeat(1, 4)                               # [B, 4S]
            self._M_body_b = masses - self._m_wing_b.sum(1)                            # [B]
            diag = torch.cat([
                self._M_body_b.unsqueeze(1).expand(B, 3),
                self._I_body_b,
                torch.zeros(B, 6, **f),
            ], 1)
            self._Mm_body_b = torch.diag_embed(diag) + 1e-7 * torch.eye(12, **f).unsqueeze(0)
            J_tw = (seg_mass * seg_chord ** 2 * (1 / 12 + self.X_MASS ** 2)).sum(1)
            wt = self.TWIST_FREQ
            self._kp_b = torch.stack([J * wf ** 2, J * ws ** 2, J_tw * wt ** 2] * 2, 1)
            self._kd_b = torch.stack([
                2 * self.DYN_DAMP * J * wf,
                2 * self.DYN_DAMP * J * ws,
                2 * self.DYN_DAMP * J_tw * wt,
            ] * 2, 1)
            self._tau_max_b = torch.stack([
                flap_str * mgL,
                0.35 * flap_str * mgL,
                self.TWIST_STRENGTH * flap_str * mgc,
            ] * 2, 1)
            self.I_body = self._I_body_b[0]
            self.m_wing = self._m_wing_b[0]
            self.M_body = float(self._M_body_b[0].item())
            self.Mm_body = self._Mm_body_b[0]
            self.kp = self._kp_b[0]
            self.kd = self._kd_b[0]
            self.tau_max = self._tau_max_b[0]
            self.side_sign = torch.tensor([1.0, -1.0], **f).view(1, 2, 1)
        else:
            self._kp_b = torch.stack([J * wf ** 2, J * ws ** 2] * 2, 1)
            self._kd_b = torch.stack([2 * self.DYN_DAMP * J * wf, 2 * self.DYN_DAMP * J * ws] * 2, 1)
            self._tau_max_b = torch.stack([flap_str * mgL, 0.35 * flap_str * mgL] * 2, 1)
            self.kp = self._kp_b[0]
            self.kd = self._kd_b[0]
            self.tau_max = self._tau_max_b[0]

    @property
    def ring_radius(self):
        return self._ring_radius

    @ring_radius.setter
    def ring_radius(self, radius):
        self._ring_radius = radius
        self._ring_radius_tensor.fill_(radius)

    def _compiled(self, impl, attribute, label):
        """Compile a simulator operation with an eager fallback."""
        fast = None

        def run(*args):
            nonlocal fast
            try:
                if fast is None:
                    fast = torch.compile(impl, dynamic=False)
                    result = fast(*args)
                    print(f"{label} backend: torch.compile", flush=True)
                    return result
                return fast(*args)
            except Exception as e:  # noqa: BLE001
                msg = str(e).strip().splitlines()[0][:160] if str(e).strip() else type(e).__name__
                print(f"{label} backend: eager (torch.compile failed: {msg})", flush=True)
                setattr(self, attribute, impl)
                return impl(*args)
        return run

    # ------------------------------------------------------------------ geometry
    def surfaces(self, joints, axes=False):
        """Return per-surface (position r, chord dir c, normal n, span dir s, area)
        in body frame. Shape [N, S, 3] with S = 2*N_SEG + 1.
        With axes=True also return the flap and sweep hinge axes, [N, 2, 3] each (left, right)."""
        n = joints.shape[0]
        out_r, out_c, out_n, out_s, out_a = [], [], [], [], []
        ax_flap, ax_sweep = [], []
        seg_r = self._seg_r_b
        seg_area = self._seg_area_b
        wrist_r = self._wrist_r_b
        for side, sign in ((0, 1.0), (1, -1.0)):
            flap, sweep, twist = joints[:, 3 * side], joints[:, 3 * side + 1], joints[:, 3 * side + 2]
            # twist about span (y) axis: positive = leading edge up
            R = rot_x(sign * flap) @ rot_z(sign * sweep) @ rot_y(-(twist + self.WING_INCIDENCE))
            sh = self._sh2_b[:, side, :]                                       # [B, 3]
            s = R[..., :, 1] * sign                                            # [N, 3]
            c = R[..., :, 0]                                                   # [N, 3]
            nn = R[..., :, 2]                                                  # [N, 3]
            if self.v3:
                fold = joints[:, 9 + side]                                     # [N]
                cf, sf = torch.cos(fold).unsqueeze(-1), torch.sin(fold).unsqueeze(-1)
                s_out = cf * s - sf * c
                c_out = cf * c + sf * s
                r0 = sh + s * seg_r[:, 0:1]
                rw = sh + s * wrist_r.unsqueeze(-1)
                r1 = rw + s_out * (seg_r[:, 1:2] - wrist_r.unsqueeze(-1))
                r2 = rw + s_out * (seg_r[:, 2:3] - wrist_r.unsqueeze(-1))
                r = torch.stack([r0, r1, r2], 1)                               # [N, 3, 3]
                cs = torch.stack([c, c_out, c_out], 1)
                ss = torch.stack([s, s_out, s_out], 1)
                ns = nn.unsqueeze(1).expand(-1, self.N_SEG, -1)
                drop = 1.0 - self.FOLD_AREA_DROP * sf.squeeze(-1)              # [N]
                a0 = seg_area[:, 0].expand(n)
                a1 = seg_area[:, 1].expand(n) * drop
                a2 = seg_area[:, 2].expand(n) * drop
                area = torch.stack([a0, a1, a2], 1)
            else:
                r = sh.unsqueeze(1) + s.unsqueeze(1) * seg_r.unsqueeze(-1)     # [N, SEG, 3]
                cs = c.unsqueeze(1).expand(-1, self.N_SEG, -1)
                ns = nn.unsqueeze(1).expand(-1, self.N_SEG, -1)
                ss = s.unsqueeze(1).expand(-1, self.N_SEG, -1)
                area = seg_area.expand(n, -1)
            out_r.append(r)
            out_c.append(cs)
            out_n.append(ns)
            out_s.append(ss)
            out_a.append(area)
            if axes:
                ax_flap.append((self.ex * sign).expand(n, 3))
                ax_sweep.append(rot_x(sign * flap)[..., :, 2] * sign)
        tp, tt, ts = joints[:, 6], joints[:, 7], joints[:, 8]
        Rt = rot_x(tt) @ rot_y(-tp)
        c, s, nn = Rt[..., :, 0], Rt[..., :, 1], Rt[..., :, 2]
        out_r.append(self._tail_pos_b.unsqueeze(1).expand(n, 1, 3))
        out_c.append(c.unsqueeze(1)); out_n.append(nn.unsqueeze(1)); out_s.append(s.unsqueeze(1))
        ta = self._tail_area_b
        out_a.append((ta[:, 0] + (ta[:, 1] - ta[:, 0]) * ts).unsqueeze(1))
        out = (torch.cat(out_r, 1), torch.cat(out_c, 1), torch.cat(out_n, 1),
               torch.cat(out_s, 1), torch.cat(out_a, 1))
        if axes:
            out = out + (torch.stack(ax_flap, 1), torch.stack(ax_sweep, 1))
        return out

    # ------------------------------------------------------------------ aero
    @staticmethod
    def coeffs(alpha):
        a_stall = 0.26
        sig = torch.sigmoid((alpha.abs() - a_stall) / 0.04)
        cl_lin = 2 * math.pi * alpha
        cl_post = 1.0 * torch.sin(2 * alpha)
        cl = (1 - sig) * cl_lin + sig * cl_post
        cd = 0.02 + (1 - sig) * 0.06 * cl_lin ** 2 + sig * 1.8 * torch.sin(alpha) ** 2
        return cl, cd

    def aero(self, vel_b, omega, r, c, nrm, s, area, r_dot, per_surface=False, rho_scale=None):
        # velocity of each surface through the air, body frame
        u = vel_b.unsqueeze(1) + torch.cross(omega.unsqueeze(1).expand_as(r), r, dim=-1) + r_dot
        u = u - (u * s).sum(-1, keepdim=True) * s          # drop spanwise flow
        speed = u.norm(dim=-1).clamp_min(1e-4)
        uh = u / speed.unsqueeze(-1)
        alpha = torch.atan2(-(u * nrm).sum(-1), (u * c).sum(-1))
        cl, cd = self.coeffs(alpha)
        rho = RHO if rho_scale is None else (RHO * rho_scale.unsqueeze(1))
        q = 0.5 * rho * speed ** 2 * area
        lift_dir = nrm - (nrm * uh).sum(-1, keepdim=True) * uh
        lift_dir = lift_dir / lift_dir.norm(dim=-1, keepdim=True).clamp_min(1e-6)
        F = (q * cl).unsqueeze(-1) * lift_dir - (q * cd).unsqueeze(-1) * uh
        torque = torch.cross(r, F, dim=-1).sum(1)
        if per_surface:
            return F
        return F.sum(1), torque

    # ------------------------------------------------------------------ rings
    def _active_rows(self, mask):
        # Dynamic index shapes make CUDA wait for the host. Keep a fixed batch there.
        return slice(None) if self.static_masks else mask.nonzero(as_tuple=True)[0]

    def _write_rows(self, target, mask, rows, value):
        if self.static_masks:
            shape = (self.n,) + (1,) * (target.ndim - 1)
            target.copy_(torch.where(mask.view(shape), value, target))
        else:
            target[rows] = value

    def spawn_ring(self, mask, from_pos, heading):
        rows = self._active_rows(mask)
        origin = from_pos[rows]
        k = origin.shape[0]
        if k == 0:
            return
        yaw = heading[rows] + (torch.rand(k, **self.f) * 2 - 1) * math.radians(70)
        spacing = self._spacing[rows] if self.per_bird else self._spacing[0]
        dist = (18 + torch.rand(k, **self.f) * 17) * spacing
        dz = (torch.rand(k, **self.f) * 2 - 1) * 7
        p = origin + torch.stack([dist * torch.cos(yaw), dist * torch.sin(yaw), dz], -1)
        p[:, 2] = p[:, 2].clamp(15, 70)
        d = p - origin
        d[:, 2] *= 0.5
        self._write_rows(self.ring_pos, mask, rows, p)
        self._write_rows(self.ring_n, mask, rows, d / d.norm(dim=-1, keepdim=True))

    # ------------------------------------------------------------------ reset
    def reset(self, mask):
        if self.kernel and (self.kernel.metal or self.kernel.cuda):
            self.kernel.reset(self, mask)
        else:
            self._reset(mask)

    def _reset_impl(self, mask):
        rows = self._active_rows(mask)
        k = self.pos[rows].shape[0]
        if k == 0:
            return
        f = self.f
        yaw = torch.rand(k, **f) * 2 * math.pi
        pos = torch.stack([torch.zeros(k, **f), torch.zeros(k, **f), 35 + torch.rand(k, **f) * 10], -1)
        self._write_rows(self.pos, mask, rows, pos)
        pitch = (torch.rand(k, **f) * 2 - 1) * 0.15
        roll = (torch.rand(k, **f) * 2 - 1) * 0.2
        qy = torch.stack([torch.cos(yaw / 2), 0 * yaw, 0 * yaw, torch.sin(yaw / 2)], -1)
        qp = torch.stack([torch.cos(pitch / 2), 0 * yaw, torch.sin(pitch / 2), 0 * yaw], -1)
        qr = torch.stack([torch.cos(roll / 2), torch.sin(roll / 2), 0 * yaw, 0 * yaw], -1)
        q = quat_mul(quat_mul(qy, qp), qr)
        self._write_rows(self.quat, mask, rows, q)
        lo = self._start_lo[rows] if self.per_bird else self._start_lo[0]
        hi = self._start_hi[rows] if self.per_bird else self._start_hi[0]
        speed = lo + torch.rand(k, **f) * (hi - lo)
        fwd = quat_to_mat(q)[:, :, 0]
        self._write_rows(self.vel, mask, rows, fwd * speed.unsqueeze(-1))
        j = torch.zeros(k, self.N_ACT, **f)
        j[:, 8] = 0.5
        self._write_rows(self.joints, mask, rows, j)
        self._write_rows(self.target, mask, rows, j)
        for state in (self.omega, self.qd, self.rdot, self.acc, self.dom, self.steps, self.since_ring, self.rings):
            state.masked_fill_(mask.view((self.n,) + (1,) * (state.ndim - 1)), 0)
        e_reset = self._e_max[rows] if self.per_bird else torch.full((k,), self.e_max, **f)
        self._write_rows(self.energy, mask, rows, e_reset)
        if self.soaring:
            self._write_rows(self.wind_ref, mask, rows, torch.rand(k, **f) * self.WIND_MAX)
            wa = torch.rand(k, **f) * 2 * math.pi
            self._write_rows(self.wind_dir, mask, rows, torch.stack([torch.cos(wa), torch.sin(wa)], -1))
            self._write_rows(self.therm, mask, rows, self._new_thermals(pos, self.N_THERMALS, near=0.0))
        if self.domain_rand:
            self._write_rows(self.gust, mask, rows, torch.randn(k, 3, **f) * (self.GUST_SIGMA * 0.5))
            self._write_rows(self.rho_scale, mask, rows, 0.90 + 0.20 * torch.rand(k, **f))
            self._write_rows(self.muscle_scale, mask, rows, 0.92 + 0.16 * torch.rand(k, 2, **f))
        else:
            self.gust.masked_fill_(mask.unsqueeze(-1), 0.0)
            self.rho_scale.masked_fill_(mask, 1.0)
            self.muscle_scale.masked_fill_(mask.unsqueeze(-1), 1.0)
        self.spawn_ring(mask, self.pos, torch.atan2(self.vel[:, 1], self.vel[:, 0]))
        self._write_rows(self.prev_dist, mask, rows, (self.ring_pos[rows] - pos).norm(dim=-1))

    # ------------------------------------------------------------------ soaring
    def _new_thermals(self, center, k_th, near=30.0):
        """Random thermals around `center` [n, 3] -> [n, k_th, 4]."""
        n, f = center.shape[0], self.f
        ang = torch.rand(n, k_th, **f) * 2 * math.pi
        dist = near + torch.rand(n, k_th, **f) * (110.0 - near)
        w = self.THERMAL_W[0] + torch.rand(n, k_th, **f) * (self.THERMAL_W[1] - self.THERMAL_W[0])
        rad = self.THERMAL_R[0] + torch.rand(n, k_th, **f) * (self.THERMAL_R[1] - self.THERMAL_R[0])
        return torch.stack([center[:, None, 0] + dist * torch.cos(ang), center[:, None, 1] + dist * torch.sin(ang), w, rad], -1)

    def _refresh_thermals(self):
        """Thermals far behind the bird dissipate and new ones form around it."""
        d = (self.therm[..., :2] - self.pos[:, None, :2]).norm(dim=-1)
        far = d > 130.0
        if self.static_masks or far.any():
            fresh = self._new_thermals(self.pos, self.N_THERMALS, near=40.0)
            self.therm.copy_(torch.where(far.unsqueeze(-1), fresh, self.therm))

    def wind_at(self, pos, wind_ref, wind_dir, therm):
        """World-frame wind [n, 3] at each bird's position."""
        z = pos[:, 2].clamp_min(0.3)
        prof = torch.log(z / self.Z0) / math.log(10.0 / self.Z0)
        horiz = (wind_ref * prof).unsqueeze(-1) * wind_dir
        dx = pos[:, None, 0] - therm[..., 0]
        dy = pos[:, None, 1] - therm[..., 1]
        up = (therm[..., 2] * torch.exp(-(dx * dx + dy * dy) / therm[..., 3] ** 2)).sum(-1)
        up = up * torch.sigmoid((self.THERMAL_TOP - z) / 8.0) - self.SINK
        return torch.cat([horiz, up.unsqueeze(-1)], -1)

    # ------------------------------------------------------------------ obs
    def obs(self):
        return self.kernel.obs(self) if self.kernel else self._observe()

    def _observe(self):
        R = quat_to_mat(self.quat)
        Rt = R.transpose(-1, -2)
        v_b = mv(Rt, self.vel)
        g_b = -R[:, 2, :]
        to_ring = mv(Rt, self.ring_pos - self.pos)
        dist = to_ring.norm(dim=-1, keepdim=True)
        ring_n_b = mv(Rt, self.ring_n)
        jn = (self.joints - self.j_lo) / (self.j_hi - self.j_lo) * 2 - 1
        tn = (self.target - self.j_lo) / (self.j_hi - self.j_lo) * 2 - 1
        parts = [
            v_b / 10, self.omega / 5, g_b,
            to_ring / dist.clamp_min(1e-3), dist / 20, to_ring.clamp(-30, 30) / 20,
            ring_n_b, self.pos[:, 2:3] / 40,
            jn, tn,
        ]
        if self.wing_dynamics:
            parts.append(self.qd / 30)
        if self.v2:
            parts.append((self.energy / self._e_max).unsqueeze(-1))
            if self.soaring:
                w_total = self.wind_at(self.pos, self.wind_ref, self.wind_dir, self.therm)
                if self.domain_rand:
                    w_total = w_total + self.gust
                wind_b = mv(Rt, w_total)
                rel = torch.cat([self.therm[..., :2] - self.pos[:, None, :2],
                                 torch.zeros_like(self.therm[..., :1])], -1)                     # [n, K, 3]
                near = rel[..., :2].norm(dim=-1).argmin(-1)
                to_th = mv(Rt, rel[self._env_idx, near])
                parts += [wind_b / 10, (to_th / 50).clamp(-3, 3), self.therm[self._env_idx, near, 2:3] / 5]
            elif self.domain_rand:
                wind_b = mv(Rt, self.gust)
                parts += [wind_b / 10, self._soar_pad[:, :4]]
            else:
                parts.append(self._soar_pad)
        if self.generalist:
            parts.append(self.morph_vec)
        return torch.cat(parts, -1)

    # ------------------------------------------------------------------ physics
    def _substep_impl(self, pos, vel, quat, omega, joints, target, r_prev):
        h = self.DT / self.SUBSTEPS
        Iv = self._I_b
        mass = self._mass.unsqueeze(-1)
        dj = (target - joints).clamp(-self.j_rate * h, self.j_rate * h)
        joints = joints + dj
        r, c, nrm, s, area = self.surfaces(joints)
        r_dot = (r - r_prev) / h
        R = quat_to_mat(quat)
        v_air = mv(R.transpose(-1, -2), vel - self.gust if self.domain_rand else vel)
        rho_s = self.rho_scale if self.domain_rand else None
        F_b, tau = self.aero(v_air, omega, r, c, nrm, s, area, r_dot, rho_scale=rho_s)
        rho = RHO * self.rho_scale.unsqueeze(-1) if self.domain_rand else RHO
        F_b = F_b - 0.5 * rho * self._body_cda.unsqueeze(-1) * v_air.norm(dim=-1, keepdim=True) * v_air
        F_w = mv(R, F_b) + self.down * (mass * G)
        vel = vel + F_w / mass * h
        pos = pos + vel * h
        Iw = Iv * omega
        dom = (tau - torch.cross(omega, Iw, dim=-1)) / Iv
        omega = (omega + dom * h).clamp(-30, 30)
        dq = quat_mul(quat, torch.cat([torch.zeros_like(omega[:, :1]), omega], -1))
        quat = quat + 0.5 * h * dq
        quat = quat / quat.norm(dim=-1, keepdim=True)
        return pos, vel, quat, omega, joints, r

    def _substep_dyn(self, pos, vel, quat, omega, joints, target, qd, rdot_prev, work):
        """One physics substep with massive wings (wings-v1)."""
        h = self.DT / self.SUBSTEPS
        S = self.N_SEG
        R = quat_to_mat(quat)
        Rt = R.transpose(-1, -2)
        v_b = mv(Rt, vel - self.gust if self.domain_rand else vel)
        g_b = mv(Rt, self.down) * G

        # light joints (twist, tail): rate-limited servos as before
        dj = (target - joints).clamp(-self.j_rate * h, self.j_rate * h) * self.kin_mask
        joints = joints + dj

        r, c, nrm, s, area, axf, axs = self.surfaces(joints, axes=True)
        d = r[:, :2 * S].reshape(-1, 2, S, 3) - self._sh2_b.unsqueeze(2)                  # wing segments rel. shoulder
        lever_f = torch.cross(axf.unsqueeze(2).expand_as(d), d, dim=-1)                   # dr/d(flap)
        lever_s = torch.cross(axs.unsqueeze(2).expand_as(d), d, dim=-1)                   # dr/d(sweep)
        q4 = joints[:, self.dyn_idx]
        qf, qs = qd[:, 0::2], qd[:, 1::2]                                                 # [N, 2] (left, right)
        rdot_w = lever_f * qf[..., None, None] + lever_s * qs[..., None, None]           # [N, 2, S, 3]
        r_dot = torch.cat([rdot_w.reshape(-1, 2 * S, 3), torch.zeros_like(r[:, 2 * S:])], 1)

        rho_s = self.rho_scale if self.domain_rand else None
        F = self.aero(v_b, omega, r, c, nrm, s, area, r_dot, per_surface=True, rho_scale=rho_s)
        # generalised forces on flap/sweep from air and wing weight
        seg_m = self._seg_mass_b.unsqueeze(1).unsqueeze(-1)
        Fw = F[:, :2 * S].reshape(-1, 2, S, 3) + seg_m * g_b.view(-1, 1, 1, 3)
        Q = torch.stack([(lever_f * Fw).sum((-1, -2)), (lever_s * Fw).sum((-1, -2))], -1).reshape(-1, 4)
        J4 = (seg_m * torch.stack([lever_f, lever_s], 1) ** 2).sum((-1, -2))             # [N,2,2]
        J4 = J4.permute(0, 2, 1).reshape(-1, 4) + 1e-7
        tgt4 = target[:, self.dyn_idx]
        tau = (self._kp_b * (tgt4 - q4) - self._kd_b * qd).clamp(-self._tau_max_b, self._tau_max_b)
        qd = (qd + (tau + Q) / J4 * h).clamp(-self.QD_MAX, self.QD_MAX)
        q4n = q4 + qd * h
        lo, hi = self.j_lo[self.dyn_idx], self.j_hi[self.dyn_idx]
        hit = ((q4n <= lo) & (qd < 0)) | ((q4n >= hi) & (qd > 0))
        qd = torch.where(hit, torch.zeros_like(qd), qd)
        q4n = torch.minimum(torch.maximum(q4n, lo), hi)
        joints = joints.index_copy(1, self.dyn_idx, q4n)
        work = work + (tau * qd).abs().sum(-1) * h

        # body: external forces minus what went into accelerating the wing masses
        rddot = (r_dot - rdot_prev) / h
        m_s = torch.cat([self._seg_mass_b, self._seg_mass_b,
                         torch.zeros_like(self._seg_mass_b[:, :1])], 1).unsqueeze(-1)
        F_in = (m_s * rddot).sum(1)
        tau_in = torch.cross(r, m_s * rddot, dim=-1).sum(1)
        rho = RHO * self.rho_scale.unsqueeze(-1) if self.domain_rand else RHO
        F_b = F.sum(1) - F_in - 0.5 * rho * self._body_cda.unsqueeze(-1) * v_b.norm(dim=-1, keepdim=True) * v_b
        tau_b = torch.cross(r, F, dim=-1).sum(1) - tau_in
        mass = self._mass.unsqueeze(-1)
        F_w = mv(R, F_b) + self.down * (mass * G)
        vel = vel + F_w / mass * h
        pos = pos + vel * h
        Iw = self._I_b * omega
        dom = (tau_b - torch.cross(omega, Iw, dim=-1)) / self._I_b
        omega = (omega + dom * h).clamp(-30, 30)
        dq = quat_mul(quat, torch.cat([torch.zeros_like(omega[:, :1]), omega], -1))
        quat = quat + 0.5 * h * dq
        quat = quat / quat.norm(dim=-1, keepdim=True)
        return pos, vel, quat, omega, joints, qd, r_dot, work

    def _wing_kin(self, joints, qd):
        """wings-v2/v3 kinematics: surfaces, hinge axes, aero/mass points relative to shoulders,
        levers dpoint/dq for flap, sweep, twist, and the points' velocities relative to the body."""
        n, S = joints.shape[0], self.N_SEG
        r, c, nrm, s, area, axf, axs = self.surfaces(joints, axes=True)
        span = s[:, :2 * S].reshape(n, 2, S, 3)
        # Inner segment (index 0) always carries the shoulder span axis for twist!
        axt = -(span[:, :, 0] * self.side_sign)                                          # twist axis [n, 2, 3]
        chord = c[:, :2 * S].reshape(n, 2, S, 3)
        d = r[:, :2 * S].reshape(n, 2, S, 3) - self._sh2_b.unsqueeze(2)                  # rel shoulder
        cl = self._seg_chord_b.view(-1, 1, S, 1)
        p_a = d + self.X_AERO * cl * chord                                               # aero centres
        p_m = torch.cat([d + o * cl * chord for o in self.m_off], 2)                     # mass points [n, 2, 2S, 3]
        axes = torch.stack([axf, axs, axt], 2)                                           # [n, 2, 3(joint), 3]
        lev_a = torch.cross(axes.unsqueeze(3).expand(-1, -1, -1, S, -1),
                            p_a.unsqueeze(2).expand(-1, -1, 3, -1, -1), dim=-1)          # [n, 2, 3, S, 3]
        lev_m = torch.cross(axes.unsqueeze(3).expand(-1, -1, -1, 2 * S, -1),
                            p_m.unsqueeze(2).expand(-1, -1, 3, -1, -1), dim=-1)          # [n, 2, 3, 2S, 3]
        q6 = qd.view(n, 2, 3, 1, 1)
        return (r, c, nrm, s, area, axes, p_a, p_m, lev_a, lev_m, (lev_a * q6).sum(2), (lev_m * q6).sum(2))

    def _substep_v2(self, pos, vel, quat, omega, joints, target, qd, rdot_prev, work, acc_prev, dom_prev,
                    strength, wind_ref, wind_dir, therm, gust, rho_scale, muscle_scale):
        """One physics substep of the wings-v2 / wings-v3 model."""
        h = self.DT / self.SUBSTEPS
        S = self.N_SEG
        n = pos.shape[0]
        R = quat_to_mat(quat)
        Rt = R.transpose(-1, -2)
        if self.soaring:
            w_world = self.wind_at(pos, wind_ref, wind_dir, therm)
            if self.domain_rand:
                w_world = w_world + gust
            v_air = mv(Rt, vel - w_world)
        elif self.domain_rand:
            v_air = mv(Rt, vel - gust)
        else:
            v_air = mv(Rt, vel)
        g_b = mv(Rt, self.down) * G

        # kinematic servos: tail (and wrists for wings-v3)
        prev_fold = joints[:, 9:11] if self.v3 else None
        joints = joints + (target - joints).clamp(-self.j_rate * h, self.j_rate * h) * self.kin_mask
        fold_dot = (joints[:, 9:11] - prev_fold) / h if self.v3 else None

        r, c, nrm, s, area, axes, p_a, p_m, lev_a, lev_m, rdot_a, rdot_m = self._wing_kin(joints, qd)
        # velocity-product ("bias") acceleration of the wing masses from the joints' own motion
        eps = 1e-3
        j_eps = joints.index_add(1, self.dyn_idx, qd * eps)
        rdot_m_eps = self._wing_kin(j_eps, qd)[-1]
        joint_bias = ((rdot_m_eps - rdot_m) / eps).reshape(n, 4 * S, 3)

        if self.v3:
            # Add wrist-folding tangential velocity on outer segments (b = 1, 2):
            # d/d(fold)[(seg_r - wrist_r) * span_out] = -(seg_r - wrist_r) * chord_out
            chord_w = c[:, :2 * S].reshape(n, 2, S, 3)
            arm = (self._seg_r_b - self._wrist_r_b.unsqueeze(1)).clamp_min(0.0)          # [B, S]
            v_fold = -arm.view(-1, 1, S, 1) * fold_dot.view(n, 2, 1, 1) * chord_w        # [n, 2, S, 3]
            v_fold[:, :, 0, :] = 0.0
            rdot_a = rdot_a + v_fold

        r_air = torch.cat([(p_a + self._sh2_b.unsqueeze(2)).reshape(n, 2 * S, 3), r[:, 2 * S:]], 1)
        r_dot = torch.cat([rdot_a.reshape(n, 2 * S, 3), torch.zeros_like(r[:, 2 * S:])], 1)
        rho_s = rho_scale if self.domain_rand else None
        F = self.aero(v_air, omega, r_air, c, nrm, s, area, r_dot, per_surface=True, rho_scale=rho_s)

        if self.v3:
            # Mechanical work of folding/extending the outer wing against aerodynamic force
            F_w = F[:, :2 * S].reshape(n, 2, S, 3)
            fold_work = (F_w * v_fold).sum((-1, -2)).abs().sum(-1) * h
            work = work + fold_work

        # ---- coupled body + wing dynamics (12x12 mass matrix)
        P = 2 * S                                                           # aero points; mass points are 2P
        r_m = (p_m + self._sh2_b.unsqueeze(2)).reshape(n, 2 * P, 3)
        v_m = rdot_m.reshape(n, 2 * P, 3)

        def jac(rp, lev):                                                   # [n, points, 3, 12]
            k = lev.shape[3]
            Jw = torch.cat([tnf.pad(lev[:, 0].permute(0, 2, 3, 1), (0, 3)),
                            tnf.pad(lev[:, 1].permute(0, 2, 3, 1), (3, 0))], 1)
            eye = self._eye3.expand(n, 2 * k, 3, 3)
            return torch.cat([eye, -skew(rp), Jw], -1)

        Jm = jac(r_m, lev_m)
        Ja = jac(r_air[:, :P], lev_a)
        m = self._m_wing_b.unsqueeze(-1)                                    # [B, 2P, 1]
        om = omega.unsqueeze(1).expand_as(r_m)
        bias = torch.cross(om, torch.cross(om, r_m, dim=-1), dim=-1) + 2 * torch.cross(om, v_m, dim=-1) + joint_bias
        Mm = torch.einsum("npai,npaj->nij", Jm * m.unsqueeze(-1), Jm)
        Mm = Mm + self._Mm_body_b

        q = joints[:, self.dyn_idx]
        if self.domain_rand:
            m_side = torch.cat([muscle_scale[:, 0:1].expand(n, 3), muscle_scale[:, 1:2].expand(n, 3)], 1)
            tmax = self._tau_max_b * strength.unsqueeze(-1) * m_side
        else:
            tmax = self._tau_max_b * strength.unsqueeze(-1)
        tau = torch.maximum(torch.minimum(self._kp_b * (target[:, self.dyn_idx] - q) - self._kd_b * qd, tmax), -tmax)
        F_tail = F[:, P:]
        rho = RHO * rho_scale.unsqueeze(-1) if self.domain_rand else RHO
        drag = -0.5 * rho * self._body_cda.unsqueeze(-1) * v_air.norm(dim=-1, keepdim=True) * v_air
        rhs = (torch.einsum("npai,npa->ni", Jm, m * (g_b.unsqueeze(1) - bias))
               + torch.einsum("npai,npa->ni", Ja, F[:, :P]))
        body = torch.cat([F_tail.sum(1) + drag + self._M_body_b.unsqueeze(-1) * g_b,
                          torch.cross(r_air[:, P:], F_tail, dim=-1).sum(1)
                          - torch.cross(omega, self._I_body_b * omega, dim=-1)], -1)
        rhs = rhs + torch.cat([body, tau], -1)
        A = spd_inverse(Mm)                                                              # [n, 12, 12]
        u = mv(A, rhs)
        acc, dom, qdd = u[:, :3], u[:, 3:6], u[:, 6:]
        qd = (qd + qdd * h).clamp(-self.QD_MAX_V2, self.QD_MAX_V2)

        # joint stops: plastic impact conserving momentum via full mass matrix
        lo, hi = self.j_lo[self.dyn_idx], self.j_hi[self.dyn_idx]
        qn = q + qd * h
        hit = (((qn <= lo) & (qd < 0)) | ((qn >= hi) & (qd > 0))).to(qd.dtype)          # [n, 6]
        A_jj = A[:, 6:, 6:]
        A_h = A_jj * hit.unsqueeze(-1) * hit.unsqueeze(-2) + torch.diag_embed(1 - hit)
        lam = mv(spd_inverse(A_h), -qd * hit) * hit
        dnu = mv(A[:, :, 6:], lam)                                                       # [n, 12]
        qd = (qd + dnu[:, 6:]) * (1 - hit)                                               # exact zero for hit joints
        dv_body, dw_body = dnu[:, :3], dnu[:, 3:6]
        joints = joints.index_copy(1, self.dyn_idx, torch.minimum(torch.maximum(q + qd * h, lo), hi))
        work = work + (tau * qd).abs().sum(-1) * h

        vel = vel + mv(R, acc * h + dv_body)
        pos = pos + vel * h
        omega = (omega + dom * h + dw_body).clamp(-30, 30)
        dq = quat_mul(quat, torch.cat([torch.zeros_like(omega[:, :1]), omega], -1))
        quat = quat + 0.5 * h * dq
        quat = quat / quat.norm(dim=-1, keepdim=True)
        rdot_new = rdot_prev                                                             # unused by wings-v2/v3
        return pos, vel, quat, omega, joints, qd, rdot_new, work, acc, dom

    # ------------------------------------------------------------------ step
    def step(self, action):
        if self.kernel:
            return self.kernel.step(self, action)
        action = action.clamp(-1, 1)
        if self.domain_rand:
            ou_noise = math.sqrt(1.0 - self.GUST_DECAY ** 2) * self.GUST_SIGMA
            self.gust = self.gust * self.GUST_DECAY + torch.randn_like(self.gust) * ou_noise
            self.gust[:, 2] *= 0.5  # milder vertical turbulence
        self.target = self.j_lo + (action + 1) * 0.5 * (self.j_hi - self.j_lo)
        start_pos = self.pos.clone()
        if self.v2:
            work = torch.zeros_like(self.work)
            if self.energy_budget:
                strength = self.WEAK + (1 - self.WEAK) * (self.energy / (0.05 * self._e_max)).clamp(0, 1)
            else:
                strength = torch.ones_like(self.energy)
            for _ in range(self.SUBSTEPS):
                (self.pos, self.vel, self.quat, self.omega, self.joints, self.qd, self.rdot, work, self.acc,
                 self.dom) = self._substep(self.pos, self.vel, self.quat, self.omega, self.joints, self.target,
                                           self.qd, self.rdot, work, self.acc, self.dom, strength,
                                           self.wind_ref, self.wind_dir, self.therm,
                                           self.gust, self.rho_scale, self.muscle_scale)
            self.work = work
        elif self.wing_dynamics:
            work = torch.zeros_like(self.work)
            for _ in range(self.SUBSTEPS):
                (self.pos, self.vel, self.quat, self.omega, self.joints, self.qd, self.rdot, work) = self._substep(
                    self.pos, self.vel, self.quat, self.omega, self.joints, self.target, self.qd, self.rdot, work)
            self.work = work
        else:
            r_prev = self.surfaces(self.joints)[0]
            for _ in range(self.SUBSTEPS):
                (self.pos, self.vel, self.quat, self.omega, self.joints, r_prev) = self._substep(
                    self.pos, self.vel, self.quat, self.omega, self.joints, self.target, r_prev)

        return self._transition(start_pos, action)

    def _transition(self, start_pos, action):
        self.steps += 1
        self.since_ring += 1

        # ---- ring crossing: segment start->end crosses ring plane inside radius
        d0 = ((start_pos - self.ring_pos) * self.ring_n).sum(-1)
        d1 = ((self.pos - self.ring_pos) * self.ring_n).sum(-1)
        crossed = (d0 < 0) & (d1 >= 0)
        t = d0 / (d0 - d1 + 1e-8)
        hit_pt = start_pos + (self.pos - start_pos) * t.unsqueeze(-1)
        passed = crossed & ((hit_pt - self.ring_pos).norm(dim=-1) < self._ring_radius_tensor)

        dist = (self.ring_pos - self.pos).norm(dim=-1)
        reward = (self.prev_dist - dist).clamp(-1, 1)           # progress toward ring (m)
        reward = reward + 10.0 * passed.float()
        reward = reward - 0.002 * (action ** 2).sum(-1)
        if self.energy_cost and self.wing_dynamics:
            reward = reward - self.energy_cost * self.work / self._mass         # J per kg of bird

        crash = (self.pos[:, 2] < 0) | ~torch.isfinite(self.vel).all(-1) | (self.pos[:, 2] > 150) | ~torch.isfinite(self.pos).all(-1)
        lost = self.since_ring > self.RING_TIMEOUT
        reward = reward - 5.0 * crash.float()

        self.rings += passed.long()
        self.since_ring.masked_fill_(passed, 0)
        if self.energy_budget:
            basal = self.BASAL_W_PER_KG * self._mass * self.DT
            self.energy = (self.energy - self.work - basal
                           + passed.float() * self.RING_FOOD * self._e_max).clamp(min=0.0)
            self.energy = torch.minimum(self.energy, self._e_max)
        if self.soaring:
            self._refresh_thermals()
        heading = torch.atan2(self.vel[:, 1], self.vel[:, 0])
        self.spawn_ring(passed, self.ring_pos.clone(), heading)
        self.prev_dist = (self.ring_pos - self.pos).norm(dim=-1)

        terminated = crash | lost
        truncated = (self.steps >= self.MAX_STEPS) & ~terminated
        info = {"passed": passed, "rings": self.rings.clone(), "done": terminated | truncated,
                "power": self.work / self.DT if self.wing_dynamics else torch.zeros_like(reward),
                "energy": self.energy / self._e_max}
        return reward, terminated, truncated, info
