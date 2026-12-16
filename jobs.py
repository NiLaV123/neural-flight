"""Local run discovery and background training, evolution, and recording jobs."""

import ast
import json
import math
import os
import re
import shutil
import signal
import subprocess
import sys
import threading
import time
from collections import deque
from contextlib import nullcontext
from pathlib import Path

ROOT = Path(__file__).resolve().parent
WINDOWS = os.name == "nt"
RUNS_DIR = ROOT / "runs"
REPLAY_DIR = ROOT / "replays"
PY = sys.executable

LOG_RE = re.compile(
    r"it\s+(\d+)\s*\|\s*sps\s+([\d.]+)\s*\|\s*ep_ret\s+(-?[\d.]+)\s*\|\s*ep_len\s+([\d.]+)\s*\|\s*"
    r"rings/ep\s+([\d.]+)\s*\|\s*max\s+([\d.]+)\s*\|\s*ring_r\s+([\d.]+)\s*\|\s*std\s+([\d.]+)\s*\|\s*lr\s+([\d.e+-]+)"
    r"(?:\s*\|\s*power\s+([\d.]+)(?:\s*W)?(?:\s*\|\s*energy\s+([\d.]+))?)?"
    r"(?:\s*\|\s*wall\s+([\d.]+)s)?"
)
NAME_RE = re.compile(r"^[A-Za-z0-9_-][A-Za-z0-9_.-]{0,63}$")  # no leading dot: ".." would escape runs/


# --------------------------------------------------------------------- runs & files
def load_species():
    """Read SPECIES_INFO from bird_env.py without importing torch (keeps the hub instant)."""
    tree = ast.parse((ROOT / "bird_env.py").read_text(encoding="utf-8"))
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(getattr(t, "id", "") == "SPECIES_INFO" for t in node.targets):
            return ast.literal_eval(node.value)
    return {"hawk": "The original bird"}


SPECIES = load_species()
NAMED_SPECIES = [s for s in SPECIES if s != "generalist"]


def run_config(d):
    """Which bird and training features a run uses."""
    try:
        cfg = json.loads((d / "config.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        cfg = {}
    physics = cfg.get("physics") or ("wings-v1" if cfg.get("wing_dynamics", False) else "massless")
    species = cfg.get("species", "hawk")
    return {
        "species": species,
        "physics": physics,
        "network": cfg.get("network", "standard"),
        "wing_dynamics": physics != "massless",
        "energy_cost": cfg.get("energy_cost", 0.0),
        "energy_budget": cfg.get("energy_budget", False),
        "soaring": cfg.get("soaring", False),
        "generalist": cfg.get("generalist", species == "generalist"),
        "domain_rand": cfg.get("domain_rand", False),
        "recurrent": cfg.get("recurrent", False),
        "symmetry": cfg.get("symmetry", False),
        "morph": cfg.get("morph"),
        "evolved_objective": cfg.get("evolved_objective"),
        "envs": cfg.get("envs", 8192),
    }


def run_dirs():
    """Every folder that holds checkpoints: `checkpoints/` plus each `runs/<name>/`."""
    out = []
    if (ROOT / "checkpoints").is_dir():
        out.append(("checkpoints", ROOT / "checkpoints"))
    if RUNS_DIR.is_dir():
        for d in sorted(RUNS_DIR.iterdir()):
            if d.is_dir():
                out.append((f"runs/{d.name}", d))
    return out


def log_path(run_dir):
    p = run_dir / "train.log"
    if not p.exists() and run_dir == ROOT / "checkpoints" and (ROOT / "train.log").exists():
        return ROOT / "train.log"  # the original run logged next to train.py
    return p


def parse_log(path, envs_hint=8192, steps_hint=32):
    pts = []
    try:
        text = path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return pts
    est_wall = 0.0
    prev_it = 0
    for line in text.splitlines():
        m = LOG_RE.search(line)
        if m:
            it, sps, ret, ln, rings, mx, rr, std, lr, power, energy, wall = m.groups()
            it_i = int(it)
            sps_f = float(sps)
            if wall is not None:
                wall_f = float(wall)
            else:
                # Estimate elapsed seconds for older logs that predate wall-clock output.
                di = max(1, it_i - prev_it) if pts else max(1, it_i + 1)
                est_wall += (di * envs_hint * steps_hint) / max(1.0, sps_f)
                wall_f = est_wall
            prev_it = it_i
            pts.append(
                {
                    "it": it_i,
                    "sps": sps_f,
                    "ret": float(ret),
                    "len": float(ln),
                    "rings": float(rings),
                    "max": float(mx),
                    "ring_r": float(rr),
                    "std": float(std),
                    "lr": float(lr),
                    "power": float(power) if power is not None else None,
                    "energy": float(energy) if energy is not None else None,
                    "wall": wall_f,
                }
            )
    return pts


def ckpt_sort_key(p):
    m = re.match(r"iter_(\d+)$", p.stem)
    return (0, int(m.group(1))) if m else (1, p.stem)


def safe_ckpt(rel):
    p = (ROOT / rel).resolve()
    if p.suffix != ".pt" or not p.is_file() or ROOT not in p.parents:
        raise ValueError(f"not a checkpoint in this project: {rel}")
    return p


# --------------------------------------------------------------------- jobs
class Job:
    _next = 1

    def __init__(self, kind, title, cmd, log_file=None, meta=None):
        self.id = Job._next
        Job._next += 1
        self.kind, self.title, self.cmd, self.meta = kind, title, cmd, meta or {}
        self.lines = deque(maxlen=400)
        self.status, self.code = "running", None
        self.started, self.ended = time.time(), None
        self.log_file = log_file
        env = dict(os.environ, PYTHONUNBUFFERED="1", PYTHONIOENCODING="utf-8")
        group = (
            {"creationflags": subprocess.CREATE_NEW_PROCESS_GROUP} if WINDOWS else {"start_new_session": True}
        )
        self.proc = subprocess.Popen(
            cmd,
            cwd=ROOT,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
            bufsize=1,
            env=env,
            **group,
        )
        threading.Thread(target=self._pump, daemon=True).start()

    def _pump(self):
        try:
            with self.log_file.open("a", encoding="utf-8") if self.log_file else nullcontext() as fh:
                for line in self.proc.stdout:
                    self.lines.append(line.rstrip("\n"))
                    if fh:
                        fh.write(line)
                        fh.flush()
        finally:
            self.proc.stdout.close()
            self.code = self.proc.wait()
            if self.status == "running":
                self.status = "done" if self.code == 0 else "failed"
            self.ended = time.time()

    def stop(self):
        if self.proc.poll() is None:
            self.status = "stopped"
            try:
                if WINDOWS:
                    self.proc.send_signal(signal.CTRL_BREAK_EVENT)
                else:
                    os.killpg(self.proc.pid, signal.SIGINT)
            except (ProcessLookupError, OSError):
                pass
            timer = threading.Timer(8, self._kill)
            timer.daemon = True
            timer.start()

    def _kill(self):
        if self.proc.poll() is None:
            try:
                if WINDOWS:
                    self.proc.kill()
                else:
                    os.killpg(self.proc.pid, signal.SIGKILL)
            except (ProcessLookupError, OSError):
                pass


JOBS = []
LOCK = threading.Lock()
ENV_INFO = {"status": "checking"}


def check_env():
    code = (
        "import json,torch;d='cuda' if torch.cuda.is_available() else "
        "('mps' if torch.backends.mps.is_available() else 'cpu');"
        "print(json.dumps(dict(torch=torch.__version__,device=d)))"
    )
    try:
        r = subprocess.run(
            [PY, "-c", code], cwd=ROOT, capture_output=True, text=True, timeout=120, check=False
        )
        if r.returncode == 0:
            ENV_INFO.update(json.loads(r.stdout.strip().splitlines()[-1]), status="ok")
        else:
            ENV_INFO.update(status="missing", error="PyTorch is not installed for " + PY)
    except Exception as e:  # noqa: BLE001
        ENV_INFO.update(status="missing", error=str(e))
    ENV_INFO["python"] = PY
    if ENV_INFO.get("status") == "ok" and ENV_INFO.get("device") != "cuda" and shutil.which("nvidia-smi"):
        try:
            name = (
                subprocess.run(
                    ["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"],
                    capture_output=True,
                    text=True,
                    timeout=30,
                    check=False,
                )
                .stdout.strip()
                .splitlines()[0]
            )
        except (OSError, subprocess.SubprocessError, IndexError):
            name = "NVIDIA GPU"
        ENV_INFO["unused_gpu"] = name


def start_training(body):
    name = body.get("run", "").strip() or time.strftime("run_%Y%m%d_%H%M%S")
    if not NAME_RE.fullmatch(name):
        raise ValueError("run name may only use letters, numbers, '-', '_' and '.' (not at the start)")
    out = RUNS_DIR / name
    resume = safe_ckpt(body["resume"]) if body.get("resume") else None
    title = f"Training runs/{name}"
    cmd = [PY, "train.py", "--out", str(out.relative_to(ROOT))]
    for key, flag, typ in [
        ("envs", "--envs", int),
        ("iters", "--iters", int),
        ("steps", "--steps", int),
        ("lr", "--lr", float),
    ]:
        if str(body.get(key, "")).strip():
            value = typ(body[key])
            if value <= 0 or (typ is float and not math.isfinite(value)):
                raise ValueError(f"{key} must be positive and finite")
            cmd += [flag, str(value)]
    dev = body.get("device", "auto")
    if dev not in ("auto", "mps", "cuda", "cpu"):
        raise ValueError("bad device")
    cmd += ["--device", dev]
    snaps = str(body.get("snapshots", "")).strip()
    if snaps:
        if not re.fullmatch(r"\d+(\s*,\s*\d+)*", snaps):
            raise ValueError("snapshots should look like 0,10,50,100")
        cmd += ["--snapshots", snaps]
    if body.get("symmetry"):
        cmd += ["--symmetry"]
    if resume:
        cmd += ["--resume", str(resume.relative_to(ROOT))]
    else:
        network = body.get("network", "standard")
        if network not in ("standard", "compact", "shallow"):
            raise ValueError("bad network")
        cmd += ["--network", network]
        if body.get("recurrent"):
            cmd += ["--recurrent"]
        species = body.get("species", "hawk")
        if species not in SPECIES:
            raise ValueError(f"unknown species {species}")
        title += f" ({species})"
        cmd += ["--species", species]
        physics = body.get("physics", "wings-v2")
        if body.get("massless_wings"):
            physics = "massless"
        if physics not in ("wings-v3", "wings-v2", "wings-v1", "massless"):
            raise ValueError("bad physics")
        cmd += ["--physics", physics]
        if physics != "massless" and str(body.get("energy_cost", "")).strip():
            energy_cost = float(body["energy_cost"])
            if not math.isfinite(energy_cost) or energy_cost < 0:
                raise ValueError("energy_cost must be nonnegative and finite")
            cmd += ["--energy-cost", str(energy_cost)]
        if physics in ("wings-v2", "wings-v3"):
            if body.get("energy_budget"):
                cmd += ["--energy-budget"]
            if body.get("soaring"):
                cmd += ["--soaring"]
        if body.get("domain_rand"):
            cmd += ["--domain-rand"]
    if body.get("no_compile"):
        cmd += ["--no-compile"]
    with LOCK:
        if any(j.kind in ("train", "evolve") and j.proc.poll() is None for j in JOBS):
            raise ValueError(
                "a training or evolution process is still active; wait for it to stop before starting another"
            )
        if any(out.glob("*.pt")) and (resume is None or resume.parent != out.resolve()):
            raise ValueError(
                f"runs/{name} already has checkpoints; pick another name, "
                f"or use Continue training on one of its checkpoints"
            )
        out.mkdir(parents=True, exist_ok=True)
        job = Job(
            "train", title, cmd, log_file=out / "train.log", meta={"run": out.relative_to(ROOT).as_posix()}
        )
        JOBS.append(job)
    return job


def start_evolution(body):
    name = body.get("run", "").strip() or time.strftime("evolved_%Y%m%d_%H%M%S")
    if not NAME_RE.fullmatch(name):
        raise ValueError("run name may only use letters, numbers, '-', '_' and '.' (not at the start)")
    out = RUNS_DIR / name
    objective = body.get("objective", "agility")
    if objective not in ("agility", "efficiency", "speed"):
        raise ValueError("bad objective")
    dev = body.get("device", "auto")
    if dev not in ("auto", "mps", "cuda", "cpu"):
        raise ValueError("bad device")
    generations = max(1, min(500, int(body.get("generations", 12))))
    pop = max(4, min(256, int(body.get("pop", 32))))
    cmd = [
        PY,
        "evolve.py",
        "--out",
        str(out.relative_to(ROOT)),
        "--objective",
        objective,
        "--generations",
        str(generations),
        "--pop",
        str(pop),
        "--device",
        dev,
    ]
    ckpt = safe_ckpt(body["ckpt"]) if body.get("ckpt") else None
    if ckpt:
        cmd += ["--ckpt", str(ckpt.relative_to(ROOT))]
    else:
        physics = body.get("physics", "wings-v3")
        if physics not in ("wings-v3", "wings-v2", "wings-v1", "massless"):
            raise ValueError("bad physics")
        network = body.get("network", "compact")
        if network not in ("standard", "compact", "shallow"):
            raise ValueError("bad network")
        cmd += ["--physics", physics, "--network", network]
        if physics in ("wings-v2", "wings-v3"):
            if body.get("soaring"):
                cmd += ["--soaring"]
            if body.get("energy_budget"):
                cmd += ["--energy-budget"]
        if body.get("domain_rand"):
            cmd += ["--domain-rand"]
    with LOCK:
        if any(j.kind in ("train", "evolve") and j.proc.poll() is None for j in JOBS):
            raise ValueError("a training or evolution process is still active")
        if any(out.glob("*.pt")):
            raise ValueError(f"runs/{name} already has checkpoints; pick another name")
        out.mkdir(parents=True, exist_ok=True)
        job = Job(
            "evolve",
            f"Evolve runs/{name} ({objective})",
            cmd,
            log_file=out / "evolve.log",
            meta={"run": out.relative_to(ROOT).as_posix()},
        )
        JOBS.append(job)
    return job


def start_replay(body):
    ck = safe_ckpt(body.get("ckpt", ""))
    birds = max(1, min(64, int(body.get("birds", 4))))
    seconds = max(1.0, min(600.0, float(body.get("seconds", 60))))
    seed = int(body.get("seed", 1))
    REPLAY_DIR.mkdir(exist_ok=True)
    rel = ck.relative_to(ROOT)
    stem = "_".join(rel.with_suffix("").parts[-2:])
    out = REPLAY_DIR / f"{stem}_b{birds}_s{seed}_{time.time_ns()}.json"
    cmd = [
        PY,
        "replay.py",
        "--ckpt",
        str(rel),
        "--birds",
        str(birds),
        "--seconds",
        str(seconds),
        "--seed",
        str(seed),
        "--out",
        str(out.relative_to(ROOT)),
    ]
    species = str(body.get("species", "")).strip()
    if species and species in NAMED_SPECIES:
        cmd += ["--species", species]
    with LOCK:
        job = Job("replay", f"Replay of {rel}", cmd, meta={"out": out.name})
        JOBS.append(job)
    return job
