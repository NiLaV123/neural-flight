"""
Evolve custom bird morphologies (mass, wingspan, chord, muscle strength, tail
size) in parallel using either an existing generalist policy (fast zero-shot
morphology evolution) or co-evolution (alternating PPO policy learning with
body evolution).

The winning bird is saved into runs/<name>/ with morph.json, config.json, and
best.pt/latest.pt so it can be watched, replayed, or specialized immediately
inside the desktop app.

    python evolve.py --ckpt runs/generalist/best.pt --objective efficiency --out runs/evolved_soarer
    python evolve.py --physics wings-v3 --soaring --energy-budget --objective agility --out runs/evolved_bird
"""
import argparse
import json
import math
import random
import time
from pathlib import Path

import torch

from bird_env import MORPH_BOUNDS, MORPH_KEYS, SPECIES, BirdEnv, build_species_params, morph_from_spec
from train import NETWORKS, ActorCritic, advantages, env_config, pick_device, save_checkpoint

OBJECTIVES = {
    "agility": "Maximize rings passed and flight stability",
    "efficiency": "Maximize rings per unit energy (favors effortless soaring)",
    "speed": "Maximize high-speed ring traversal",
}


def clamp_morph(m):
    return {
        k: float(max(MORPH_BOUNDS[k][0], min(MORPH_BOUNDS[k][1], m[k])))
        for k in MORPH_KEYS
    }


def seed_population(pop_size, rng):
    """Initialize population from the 5 real species plus log-uniform allometric exploration."""
    pop = [morph_from_spec(SPECIES[name]) for name in SPECIES]
    while len(pop) < pop_size:
        u0, u1, u2, u3, u4 = (rng.random() for _ in range(5))
        mass = math.exp(math.log(0.03) + u0 * (math.log(8.5) - math.log(0.03)))
        span_nom = 0.6 * (mass / 0.8) ** 0.37
        chord_nom = 0.20 * (mass / 0.8) ** 0.30
        pop.append(
            clamp_morph({
                "mass": mass,
                "half_span": span_nom * (0.65 + 0.70 * u1),
                "chord": chord_nom * (0.65 + 0.70 * u2),
                "flap_strength": 1.3 + 1.5 * u3,
                "tail_frac": 0.45 + 0.45 * u4,
            })
        )
    return pop[:pop_size]


def mutate_morph(parent, sigma, rng, mate=None):
    child = {}
    for k in MORPH_KEYS:
        base = parent[k]
        if mate is not None and rng.random() < 0.5:
            # Geometric blend for positive scale parameters, linear for ratios.
            if k in ("mass", "half_span", "chord"):
                base = math.sqrt(parent[k] * mate[k])
            else:
                base = 0.5 * (parent[k] + mate[k])
        if k in ("mass", "half_span", "chord"):
            child[k] = base * math.exp(rng.gauss(0.0, sigma))
        else:
            lo, hi = MORPH_BOUNDS[k]
            child[k] = base + rng.gauss(0.0, sigma * 0.35 * (hi - lo))
    return clamp_morph(child)


@torch.no_grad()
def evaluate_population(pop, ac, cfg, dev, trials=4, seconds=18.0, objective="agility", ring_radius=2.5, seed=1):
    """Simulate all candidate morphologies in one parallel GPU/CPU batch."""
    torch.manual_seed(seed)
    n_cand = len(pop)
    morph_batch = []
    for m in pop:
        morph_batch.extend([m] * trials)
    eval_cfg = dict(cfg)
    eval_cfg["species"] = "custom"
    eval_cfg["generalist"] = True
    eval_cfg.pop("morph", None)
    env = BirdEnv(
        n_cand * trials,
        dev,
        ring_radius=ring_radius,
        morph_batch=morph_batch,
        **eval_cfg,
    )
    env.MAX_STEPS = 10 ** 9
    env.RING_TIMEOUT = 10 ** 9
    n_steps = max(1, int(seconds / env.DT))
    alive = torch.ones(env.n, dtype=torch.bool, device=dev)
    total_work = torch.zeros(env.n, device=dev)
    total_speed = torch.zeros(env.n, device=dev)
    total_steps = torch.zeros(env.n, device=dev)
    total_rings = torch.zeros(env.n, device=dev)
    ac.eval()
    ac.reset_hidden()
    for _ in range(n_steps):
        obs = env.obs()
        act = ac.act_deterministic(obs)
        _, term, _, info = env.step(act)
        active = alive.float()
        total_work += info["power"] * env.DT * active
        total_speed += env.vel.norm(dim=-1) * active
        total_steps += active
        total_rings += info["passed"].float() * active
        alive &= ~term
        if not alive.any():
            break
    ac.reset_hidden()

    # Aggregate per candidate across trials
    rings = total_rings.view(n_cand, trials).mean(1)
    surv = (total_steps * env.DT).view(n_cand, trials).mean(1)
    mean_speed = (total_speed / total_steps.clamp_min(1.0)).view(n_cand, trials).mean(1)
    work_per_kg = (total_work / env._mass).view(n_cand, trials).mean(1)
    mean_power = (total_work / (total_steps * env.DT).clamp_min(0.02)).view(n_cand, trials).mean(1)

    if objective == "efficiency":
        # Reward passing rings with minimal muscular energy per kg + gliding survival
        fitness = (rings + 0.15 * (surv / seconds)) / (1.0 + work_per_kg / 600.0) + 0.25 * rings
    elif objective == "speed":
        fitness = (rings + 0.1) * (mean_speed / 10.0) + 0.05 * surv
    else:  # agility
        fitness = rings + 0.05 * surv

    results = []
    for i, m in enumerate(pop):
        results.append({
            "morph": m,
            "fitness": float(fitness[i].item()),
            "rings": float(rings[i].item()),
            "survival_s": float(surv[i].item()),
            "speed": float(mean_speed[i].item()),
            "power_w": float(mean_power[i].item()),
            "work_j_kg": float(work_per_kg[i].item()),
        })
    results.sort(key=lambda r: r["fitness"], reverse=True)
    return results


def quick_adapt_policy(ac, opt, pop, cfg, dev, iters=20, envs_per_cand=32, steps=32, ring_radius=3.5):
    """Brief PPO adaptation over the current morphology population (used in co-evolution mode)."""
    morph_batch = [pop[i % len(pop)] for i in range(len(pop) * envs_per_cand)]
    N = len(morph_batch)
    train_cfg = dict(cfg)
    train_cfg["species"] = "custom"
    train_cfg["generalist"] = True
    train_cfg.pop("morph", None)
    env = BirdEnv(N, dev, ring_radius=ring_radius, morph_batch=morph_batch, **train_cfg)
    obs = env.obs()
    T = steps
    buf_obs = torch.zeros(T, N, env.N_OBS, device=dev)
    buf_act = torch.zeros(T, N, env.N_ACT, device=dev)
    buf_lp = torch.zeros(T, N, device=dev)
    buf_val = torch.zeros(T, N, device=dev)
    buf_rew = torch.zeros(T, N, device=dev)
    buf_done = torch.zeros(T, N, device=dev)
    ac.train()
    for _ in range(iters):
        with torch.no_grad():
            for t in range(T):
                buf_obs[t] = obs
                d, v = ac.dist(obs)
                a = d.sample()
                buf_act[t] = a
                buf_lp[t] = d.log_prob(a).sum(-1)
                buf_val[t] = v
                rew, _, _, info = env.step(a)
                done = info["done"]
                buf_rew[t] = rew
                buf_done[t] = done.float()
                env.reset(done)
                obs = env.obs()
            last_v = ac.value(obs)
            adv = advantages(buf_rew, buf_val, buf_done, last_v, 0.99, 0.95,
                             env.kernel.lib if env.kernel and env.kernel.metal else None)
            ret = adv + buf_val
        b_obs = buf_obs.reshape(T * N, -1)
        b_act = buf_act.reshape(T * N, -1)
        b_lp = buf_lp.reshape(-1)
        b_adv = adv.reshape(-1)
        b_ret = ret.reshape(-1)
        b_val = buf_val.reshape(-1)
        b_adv = (b_adv - b_adv.mean()) / (b_adv.std(unbiased=False) + 1e-8)
        for _ in range(2):
            perm = torch.randperm(T * N, device=dev)
            for idx in perm.split(4096):
                opt.zero_grad(set_to_none=True)
                d, v = ac.dist(b_obs[idx])
                lp = d.log_prob(b_act[idx]).sum(-1)
                ratio = (lp - b_lp[idx]).exp()
                A = b_adv[idx]
                pl = -torch.min(ratio * A, ratio.clamp(0.8, 1.2) * A).mean()
                vc = b_val[idx] + (v - b_val[idx]).clamp(-0.2, 0.2)
                vl = torch.max((v - b_ret[idx]) ** 2, (vc - b_ret[idx]) ** 2).mean()
                (pl + 0.5 * vl).backward()
                torch.nn.utils.clip_grad_norm_(ac.parameters(), 1.0)
                opt.step()
            with torch.no_grad():
                ac.log_std.clamp_(-3.0, 0.0)
        ac.norm.update(b_obs)


def main():
    p = argparse.ArgumentParser(description="Evolve optimal bird morphologies for Neural Flight.")
    p.add_argument("--ckpt", default="", help="trained generalist checkpoint to evaluate candidate bodies")
    p.add_argument("--objective", choices=list(OBJECTIVES), default="agility")
    p.add_argument("--generations", type=int, default=12)
    p.add_argument("--pop", type=int, default=32, help="candidate morphologies per generation")
    p.add_argument("--trials", type=int, default=4, help="parallel evaluation flights per candidate")
    p.add_argument("--seconds", type=float, default=18.0, help="flight duration per evaluation (s)")
    p.add_argument("--device", default="auto")
    p.add_argument("--physics", default="wings-v3", choices=list(BirdEnv.PHYSICS))
    p.add_argument("--network", choices=NETWORKS, default="compact")
    p.add_argument("--soaring", action="store_true")
    p.add_argument("--energy-budget", action="store_true")
    p.add_argument("--domain-rand", action="store_true")
    p.add_argument("--train-iters", type=int, default=15,
                   help="co-evolution PPO adaptation iterations per generation when no --ckpt is supplied")
    p.add_argument("--seed", type=int, default=7)
    p.add_argument("--out", default="runs/evolved")
    args = p.parse_args()

    dev = pick_device(args.device)
    rng = random.Random(args.seed)
    print(f"device: {dev} | objective: {args.objective} | pop: {args.pop} | gens: {args.generations}", flush=True)

    ck = None
    if args.ckpt:
        ck = torch.load(args.ckpt, map_location=dev)
        cfg = env_config(ck)
        if not cfg.get("generalist", False):
            raise SystemExit("Morphology evolution with --ckpt requires a generalist checkpoint "
                             "(train with --species generalist), or omit --ckpt to co-evolve from scratch.")
        network = ck.get("network", "standard")
        recurrent = ck.get("recurrent", False)
        ring_radius = float(ck.get("ring_radius", 2.5))
        n_obs = BirdEnv.n_obs(cfg["physics"], generalist=True)
        n_act = BirdEnv.n_act(cfg["physics"])
        ac = ActorCritic(n_obs, n_act, network, recurrent=recurrent).to(dev)
        ac.load_state_dict(ck["model"])
        opt = torch.optim.Adam(ac.parameters(), lr=3e-4)
        print(f"Loaded generalist policy from {args.ckpt} ({cfg['physics']}, {network})", flush=True)
    else:
        cfg = dict(
            species="generalist",
            physics=args.physics,
            energy_cost=0.0,
            energy_budget=args.energy_budget,
            soaring=args.soaring,
            generalist=True,
            domain_rand=args.domain_rand,
        )
        network = args.network
        recurrent = False
        ring_radius = 4.0
        n_obs = BirdEnv.n_obs(cfg["physics"], generalist=True)
        n_act = BirdEnv.n_act(cfg["physics"])
        ac = ActorCritic(n_obs, n_act, network, recurrent=False).to(dev)
        opt = torch.optim.Adam(ac.parameters(), lr=3e-4)
        print(f"Co-evolving morphology + {network} policy ({cfg['physics']})", flush=True)

    pop = seed_population(args.pop, rng)
    elite_k = max(2, args.pop // 4)
    history = []
    best_overall = None
    t0 = time.perf_counter()

    for gen in range(args.generations):
        if ck is None and args.train_iters > 0:
            quick_adapt_policy(ac, opt, pop, cfg, dev, iters=args.train_iters, ring_radius=ring_radius)
        scored = evaluate_population(
            pop, ac, cfg, dev, trials=args.trials, seconds=args.seconds,
            objective=args.objective, ring_radius=ring_radius, seed=args.seed + gen,
        )
        top = scored[0]
        if best_overall is None or top["fitness"] > best_overall["fitness"]:
            best_overall = top
        m = top["morph"]
        ar = (2.0 * m["half_span"]) / m["chord"]
        history.append({"gen": gen, "best": top, "mean_fitness": sum(r["fitness"] for r in scored) / len(scored)})
        print(
            f"gen {gen + 1:3d}/{args.generations} | fit {top['fitness']:6.2f} | rings {top['rings']:5.2f} | "
            f"surv {top['survival_s']:4.1f}s | spd {top['speed']:4.1f} m/s | pwr {top['power_w']:6.1f} W | "
            f"mass {m['mass']:.2f} kg | span {2 * m['half_span']:.2f} m | AR {ar:.1f} | "
            f"str {m['flap_strength']:.2f}",
            flush=True,
        )
        # Produce next generation via elitism + crossover + annealed Gaussian mutation
        sigma = max(0.06, 0.28 * (0.86 ** gen))
        elites = [r["morph"] for r in scored[:elite_k]]
        next_pop = list(elites)
        while len(next_pop) < args.pop:
            p1 = rng.choice(elites)
            p2 = rng.choice(elites) if rng.random() < 0.6 else None
            next_pop.append(mutate_morph(p1, sigma, rng, mate=p2))
        pop = next_pop

    win = best_overall["morph"]
    spec = build_species_params(**win)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    save_cfg = dict(
        cfg,
        species="custom",
        morph=win,
        generalist=True,
        network=network,
        recurrent=recurrent,
        wing_dynamics=cfg["physics"] != "massless",
        evolved_objective=args.objective,
    )
    (out / "morph.json").write_text(
        json.dumps({"winner": best_overall, "species_params": spec, "history": history}, indent=2),
        encoding="utf-8",
    )
    (out / "config.json").write_text(json.dumps(save_cfg, indent=2), encoding="utf-8")
    out_ck = dict(
        model=ac.state_dict(),
        opt=opt.state_dict(),
        iter=ck.get("iter", args.generations * args.train_iters) if ck else args.generations * args.train_iters,
        ring_radius=ring_radius,
        best_rings=best_overall["rings"],
        network=network,
        recurrent=recurrent,
        **{k: v for k, v in save_cfg.items() if k in (
            "species", "physics", "energy_cost", "energy_budget", "soaring", "generalist", "domain_rand", "morph"
        )},
    )
    save_checkpoint(out_ck, out / "latest.pt")
    save_checkpoint(out_ck, out / "best.pt")
    dt = time.perf_counter() - t0
    print(
        f"Saved evolved bird to {out} in {dt:.1f}s — mass {win['mass']:.2f} kg, "
        f"span {2 * win['half_span']:.2f} m, chord {win['chord']:.3f} m, "
        f"strength {win['flap_strength']:.2f}, tail {win['tail_frac']:.2f}",
        flush=True,
    )


if __name__ == "__main__":
    main()
