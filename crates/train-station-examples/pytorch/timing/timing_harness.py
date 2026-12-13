#!/usr/bin/env python3
"""Wall-clock timing harness: Train Station release binaries vs their PyTorch twins.

Usage:
  timing_harness.py run JOB [JOB ...]      time the named jobs (alternating Rust, PyTorch)
  timing_harness.py startup                time `import torch`, `python -c pass`, a trivial Rust binary
                                           (a rustc hello world compiled to $TIMING_SCRATCH/hello)
  timing_harness.py jobs                   list the job names

Run from any directory after `cargo build --release -p train-station-examples --bins`; the
PyTorch side uses the repository `.venv`. Scratch files go to $TIMING_SCRATCH
(default /tmp/timing-scratch).

Wall-clock of the whole process, `time.perf_counter` around `subprocess.run`, stdout and stderr
to a file. Results are appended to results.jsonl (one line per run) and batches.jsonl (one line
per job with load averages before and after).

Repetition policy (per job, the first Rust/PyTorch pair is a probe):
  probe max < 10 s   : probe discarded as warm-up, then 10 measured pairs
  probe max 10..60 s : probe discarded as warm-up, then 5 measured pairs
  probe max > 60 s   : probe is measured run 1, then 2 more pairs (3 measured, no warm-up)
Alternation is R, P, R, P, ... so drift affects both equally.
"""

import json
import os
import statistics
import subprocess
import sys
import time

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..", ".."))
SCRATCH = os.environ.get("TIMING_SCRATCH", "/tmp/timing-scratch")
OUT = f"{SCRATCH}/timing-out"
RESULTS = f"{SCRATCH}/results.jsonl"
BATCHES = f"{SCRATCH}/batches.jsonl"
PY = f"{ROOT}/.venv/bin/python"
BIN = f"{ROOT}/target/release"
TWIN = f"{ROOT}/crates/train-station-examples/pytorch"

# (name, track, rust args, python args)
PROGRAMS = [
    ("tensors", "basics", [], []),
    ("iteration", "basics", [], []),
    ("gradients", "basics", [], []),
    ("from_pytorch", "basics", [], []),
    ("runtime_configuration", "basics", [], []),
    ("cargo_features", "basics", [], []),
    ("save_and_load_tensors", "basics", [], []),
    ("models", "models_and_training", [], []),
    ("losses_and_optimizers", "models_and_training", [], []),
    ("training_loop", "models_and_training", [], []),
    ("save_and_load_models", "models_and_training", [], []),
    ("threads", "runtime_and_performance", [], []),
    ("ease_vs_speed", "runtime_and_performance", [], []),
    ("speed_comparison", "runtime_and_performance", [], []),
    ("environments", "reinforcement_learning", [], []),
    ("dqn", "reinforcement_learning", [], []),
    ("td3", "reinforcement_learning", [], []),
    ("sac", "reinforcement_learning", [], []),
]
JOBS = {}
for name, track, rargs, pargs in PROGRAMS:
    JOBS[name] = dict(program=name, track=track, rust=rargs, py=pargs, pyonly=False)
for model in ("cnn", "gru", "transformer"):
    JOBS[f"training_loop-{model}"] = dict(
        program="training_loop",
        track="models_and_training",
        rust=["--model", model],
        py=["--model", model],
        pyonly=False,
    )
JOBS["ppo-discrete"] = dict(
    program="ppo", track="reinforcement_learning", rust=[], py=[], pyonly=False
)
JOBS["ppo-continuous"] = dict(
    program="ppo",
    track="reinforcement_learning",
    rust=["--actions", "continuous"],
    py=["--actions", "continuous"],
    pyonly=False,
)
# PyTorch-only thread sweeps (one run each, full budget, no twin option shortens it).
for n in (1, 4, 8, 24):
    JOBS[f"ppo-discrete-t{n}"] = dict(
        program="ppo",
        track="reinforcement_learning",
        rust=None,
        py=["--threads", str(n)],
        pyonly=True,
        reps=1,
    )
for prog in ("dqn", "td3", "sac"):
    JOBS[f"{prog}-t24"] = dict(
        program=prog,
        track="reinforcement_learning",
        rust=None,
        py=["--threads", "24"],
        pyonly=True,
        reps=1,
    )
JOBS["ppo-continuous-t24"] = dict(
    program="ppo",
    track="reinforcement_learning",
    rust=None,
    py=["--actions", "continuous", "--threads", "24"],
    pyonly=True,
    reps=1,
)
JOBS["ppo-continuous-t1"] = dict(
    program="ppo",
    track="reinforcement_learning",
    rust=None,
    py=["--actions", "continuous", "--threads", "1"],
    pyonly=True,
    reps=1,
)
JOBS["ppo-continuous-t8"] = dict(
    program="ppo",
    track="reinforcement_learning",
    rust=None,
    py=["--actions", "continuous", "--threads", "8"],
    pyonly=True,
    reps=1,
)


def loadavg():
    return [float(x) for x in open("/proc/loadavg").read().split()[:3]]


def busy_fraction(seconds=1.0):
    def read():
        fields = [int(x) for x in open("/proc/stat").readline().split()[1:]]
        idle = fields[3] + fields[4]
        return sum(fields), idle

    t0, i0 = read()
    time.sleep(seconds)
    t1, i1 = read()
    return 1.0 - (i1 - i0) / max(t1 - t0, 1)


def wait_idle(limit=240.0, threshold=0.08):
    """Wait for the instantaneous CPU busy share to drop below the threshold (about 2 of 24 cores)."""
    start = time.perf_counter()
    while True:
        busy = busy_fraction(1.0)
        if busy < threshold:
            return busy, time.perf_counter() - start
        if time.perf_counter() - start > limit:
            return busy, time.perf_counter() - start


def wait_load(limit=300.0, threshold=1.5):
    start = time.perf_counter()
    while loadavg()[0] >= threshold and time.perf_counter() - start < limit:
        time.sleep(5)
    return loadavg()


def append(path, record):
    with open(path, "a") as handle:
        handle.write(json.dumps(record) + "\n")


def command(job, lang, tag):
    out = f"{OUT}/{job['key']}-{lang}-{tag}"
    if lang == "rust":
        return [f"{BIN}/{job['program']}", *job["rust"], "--output", out], out
    script = f"{TWIN}/{job['track']}/{job['program']}.py"
    return [PY, script, *job["py"], "--output", out], out


def run_one(job, lang, kind, index):
    tag = f"{kind}{index}"
    cmd, out = command(job, lang, tag)
    busy, waited = wait_idle()
    load_before = loadavg()
    stdout_path = out + ".stdout"
    with open(stdout_path, "w") as sink:
        started = time.perf_counter()
        completed = subprocess.run(
            cmd, stdout=sink, stderr=subprocess.STDOUT, cwd=ROOT, stdin=subprocess.DEVNULL
        )
        seconds = time.perf_counter() - started
    record = dict(
        job=job["key"],
        program=job["program"],
        track=job["track"],
        lang=lang,
        kind=kind,
        index=index,
        seconds=seconds,
        exit=completed.returncode,
        stdout=stdout_path,
        cmd=" ".join(cmd),
        load_before=load_before,
        load_after=loadavg(),
        busy_before=busy,
        waited=waited,
        date=time.strftime("%Y-%m-%dT%H:%M:%S"),
    )
    append(RESULTS, record)
    print(
        f"  {job['key']} {lang} {kind}{index}: {seconds:.3f}s exit {completed.returncode} "
        f"(busy {busy:.3f}, load {load_before[0]:.2f})",
        flush=True,
    )
    return seconds


def run_job(key):
    job = dict(JOBS[key], key=key)
    os.makedirs(OUT, exist_ok=True)
    load_before = wait_load()
    print(f"== {key}: load before {load_before}", flush=True)
    langs = ["py"] if job["pyonly"] else ["rust", "py"]
    if job["pyonly"]:
        for i in range(job.get("reps", 1)):
            run_one(job, "py", "measured", i + 1)
    else:
        probe = {lang: run_one(job, lang, "probe", 0) for lang in langs}
        longest = max(probe.values())
        if longest < 10:
            pairs, discard = 10, True
        elif longest <= 60:
            pairs, discard = 5, True
        else:
            pairs, discard = 2, False
        if not discard:
            # the probe counts as measured run 1: relabel it in the log
            append(RESULTS, dict(relabel=key, probe_to_measured=True))
        for i in range(pairs):
            for lang in langs:
                run_one(job, lang, "measured", i + (1 if discard else 2))
    append(
        BATCHES,
        dict(
            job=key,
            load_before=load_before,
            load_after=loadavg(),
            date=time.strftime("%Y-%m-%dT%H:%M:%S"),
        ),
    )
    print(f"== {key}: load after {loadavg()}", flush=True)


def startup():
    os.makedirs(OUT, exist_ok=True)
    rows = []
    for label, cmd in (
        ("python -c 'import torch'", [PY, "-c", "import torch"]),
        ("python -c pass", [PY, "-c", "pass"]),
        ("trivial Rust binary (rustc hello world)", [f"{SCRATCH}/hello"]),
        ("/bin/true", ["/bin/true"]),
    ):
        times = []
        for i in range(11):
            wait_idle(30)
            started = time.perf_counter()
            subprocess.run(
                cmd,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                stdin=subprocess.DEVNULL,
                cwd=ROOT,
            )
            times.append(time.perf_counter() - started)
        times = times[1:]  # first run is a discarded warm-up
        rows.append(
            dict(
                label=label,
                median=statistics.median(times),
                min=min(times),
                max=max(times),
                runs=times,
            )
        )
        print(
            f"  {label}: median {rows[-1]['median']:.4f} min {rows[-1]['min']:.4f} "
            f"max {rows[-1]['max']:.4f}",
            flush=True,
        )
    append(f"{SCRATCH}/startup.jsonl", dict(rows=rows, date=time.strftime("%Y-%m-%dT%H:%M:%S")))


if __name__ == "__main__":
    if sys.argv[1] == "run":
        for key in sys.argv[2:]:
            run_job(key)
    elif sys.argv[1] == "startup":
        startup()
    elif sys.argv[1] == "jobs":
        print("\n".join(JOBS))
