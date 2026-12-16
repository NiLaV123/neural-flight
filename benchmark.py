"""Compare identical control loops, excluding startup and compilation."""

import argparse
import statistics
import time

import torch

from bird_env import BirdEnv
from fast_flight import flight_policy
from train import ActorCritic


@torch.no_grad()
def measure(args, native, rollout):
    torch.manual_seed(7)
    env = BirdEnv(args.birds, args.device, physics=args.physics, native=native)
    if native and not env.kernel:
        raise RuntimeError("The native backend is unavailable on this device")
    actor = ActorCritic(env.N_OBS, env.N_ACT).to(args.device).eval()
    infer = flight_policy(env, actor)
    action = torch.zeros(args.birds, env.N_ACT, device=args.device)

    def advance():
        if rollout:
            _, _, _, info = env.step(infer(env.obs()))
            if args.birds > 1:
                env.reset(info["done"])
        else:
            env.step(action)

    def sync():
        if args.device == "mps":
            torch.mps.synchronize()

    for _ in range(5):
        advance()
    sync()
    durations = []
    for _ in range(args.repeats):
        start = time.perf_counter()
        for _ in range(args.steps):
            advance()
        sync()
        durations.append((time.perf_counter() - start) * 1e6 / args.steps)
    return statistics.median(durations)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=["cpu", "mps"], default="cpu")
    parser.add_argument("--physics", choices=["massless", "wings-v2", "wings-v3"], default="wings-v2")
    parser.add_argument("--birds", type=int, default=1)
    parser.add_argument("--steps", type=int, default=50)
    parser.add_argument("--repeats", type=int, default=3)
    args = parser.parse_args()
    if min(args.birds, args.steps, args.repeats) < 1:
        parser.error("birds, steps and repeats must be positive")
    torch.set_num_threads(1)
    print(args.device, args.physics, args.birds, "bird(s)")
    for rollout in [False, True]:
        old = measure(args, False, rollout)
        new = measure(args, True, rollout)
        print(
            "Policy + step" if rollout else "Step only",
            f"{old:.2f} → {new:.2f} µs, {old / new:.1f}×",
            flush=True,
        )


if __name__ == "__main__":
    main()
