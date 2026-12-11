#!/usr/bin/env python3
"""Read $TIMING_SCRATCH/results.jsonl; rewrite docs/timing-comparison.csv and write the full
markdown tables, the source of the summary in docs/performance.md, to $TIMING_SCRATCH/tables.md."""

import csv
import json
import os
import re
import statistics
from collections import defaultdict

S = os.environ.get("TIMING_SCRATCH", "/tmp/timing-scratch")
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..", ".."))
rows = []
relabeled = set()
for line in open(f"{S}/results.jsonl"):
    r = json.loads(line)
    if "relabel" in r:
        relabeled.add(r["relabel"])
    else:
        rows.append(r)


def quality(path):
    try:
        text = open(path, errors="replace").read().splitlines()
    except OSError:
        return ""
    learned = [line for line in text if line.startswith("learned:")]
    if learned:
        return learned[-1]
    trained = [line for line in text if line.startswith("trained ") and "ratio" in line]
    if trained:
        m = re.search(r"ratio (-?[\d.]+)", trained[-1])
        return f"learned: ratio {m.group(1)} of the optimum (from the `trained` line; this twin prints no `learned:` line)"
    acc = [line for line in text if line.startswith("test accuracy:")]
    if acc:
        return acc[-1]
    acc = [line for line in text if re.match(r"epoch \d+, accuracy", line)]
    if acc:
        return acc[-1]
    return ""


def own_elapsed(path):
    for line in open(path, errors="replace"):
        m = re.match(r"host: elapsed (\S+)", line)
        if m:
            return m.group(1)
    return ""


def counted(r):
    return r["kind"] == "measured" or (r["kind"] == "probe" and r["job"] in relabeled)


for r in rows:
    r["quality"] = quality(r["stdout"])
    r["counted"] = counted(r)

# CSV
with open(f"{ROOT}/docs/timing-comparison.csv", "w", newline="") as handle:
    w = csv.writer(handle)
    w.writerow(
        [
            "program",
            "job",
            "track",
            "language",
            "run_kind",
            "run_index",
            "seconds",
            "exit_code",
            "quality_line",
        ]
    )
    for r in rows:
        kind = "measured" if r["counted"] else "warm-up (discarded)"
        lang = "train-station" if r["lang"] == "rust" else "pytorch"
        idx = r["index"] if r["kind"] == "measured" else (1 if r["counted"] else 0)
        if r["kind"] == "probe" and r["counted"]:
            idx = 1
        w.writerow(
            [
                r["program"],
                r["job"],
                r["track"],
                lang,
                kind,
                idx,
                f"{r['seconds']:.4f}",
                r["exit"],
                r["quality"],
            ]
        )

by = defaultdict(lambda: defaultdict(list))
for r in rows:
    if r["counted"]:
        by[r["job"]][r["lang"]].append(r)


def stats(runs):
    xs = [r["seconds"] for r in runs]
    return statistics.median(xs), min(xs), max(xs), len(xs)


def fmt(x):
    if x < 0.1:
        return f"{x * 1000:.1f} ms"
    if x < 10:
        return f"{x:.2f} s"
    if x < 600:
        return f"{x:.1f} s"
    return f"{int(x // 60)} m {x % 60:.0f} s"


startup = json.loads(open(f"{S}/startup.jsonl").read().splitlines()[-1])["rows"]
import_torch = startup[0]["median"]
trivial_rust = startup[2]["median"]

TRACKS = ["basics", "models_and_training", "runtime_and_performance", "reinforcement_learning"]
order = {}
for k in by:
    order[k] = k
out = []
ratios = defaultdict(list)
detail = []
for track in TRACKS:
    out.append(f"\n### {track}\n")
    out.append(
        "| example | Train Station median (min to max) | PyTorch median (min to max) | "
        "ratio (PyTorch / TS) | faster | runs (TS/PT) | exits | quality TS / PT |"
    )
    out.append("|---|---|---|---|---|---|---|---|")
    for job in by:
        pair = by[job]
        if "rust" not in pair or "py" not in pair or pair["rust"][0]["track"] != track:
            continue
        rm, rmin, rmax, rn = stats(pair["rust"])
        pm, pmin, pmax, pn = stats(pair["py"])
        ratio = pm / rm
        faster = "Train Station" if ratio > 1 else "PyTorch"
        exits = "all 0" if all(r["exit"] == 0 for r in pair["rust"] + pair["py"]) else "NONZERO"
        qr = pair["rust"][0]["quality"]
        qp = pair["py"][0]["quality"]
        out.append(
            f"| {job} | {fmt(rm)} ({fmt(rmin)} to {fmt(rmax)}) | {fmt(pm)} ({fmt(pmin)} to "
            f"{fmt(pmax)}) | {ratio:.2f} | {faster} | {rn}/{pn} | {exits} | "
            f"{qr[:60]} / {qp[:60]} |"
        )
        ratios[track].append((job, ratio, rm, pm))
        detail.append((job, track, rm, pm, ratio))

out.append("\n### aggregate\n")
out.append(
    "| track | programs | Train Station faster | PyTorch faster | median ratio | min ratio | max ratio |"
)
out.append("|---|---|---|---|---|---|---|")
allr = []
for track in TRACKS:
    rs = [x[1] for x in ratios[track]]
    if not rs:
        continue
    allr += rs
    out.append(
        f"| {track} | {len(rs)} | {sum(r > 1 for r in rs)} | {sum(r < 1 for r in rs)} | "
        f"{statistics.median(rs):.2f} | {min(rs):.2f} | {max(rs):.2f} |"
    )
out.append(
    f"| all | {len(allr)} | {sum(r > 1 for r in allr)} | {sum(r < 1 for r in allr)} | "
    f"{statistics.median(allr):.2f} | {min(allr):.2f} | {max(allr):.2f} |"
)

out.append("\n### startup-corrected (programs where PyTorch median < 10 s)\n")
out.append(
    "| example | TS median | PyTorch median | PyTorch minus `import torch` | ratio of the remainder over TS |"
)
out.append("|---|---|---|---|---|")
for job, track, rm, pm, ratio in detail:
    if pm < 10:
        rest = pm - import_torch
        out.append(
            f"| {job} | {fmt(rm)} | {fmt(pm)} | {fmt(max(rest, 0))} | "
            f"{max(rest, 0) / max(rm - trivial_rust, 1e-6):.1f} |"
        )

out.append("\n### own elapsed figures (programs that print them)\n")
out.append("| job | language | run | printed elapsed | wall-clock |")
out.append("|---|---|---|---|---|")
for job in by:
    for lang in ("rust", "py"):
        for r in by[job].get(lang, []):
            e = own_elapsed(r["stdout"])
            if e:
                out.append(f"| {job} | {lang} | {r['index']} | {e} | {fmt(r['seconds'])} |")

out.append("\n### PyTorch-only thread sweeps\n")
out.append("| job | command | seconds | exit | quality | printed elapsed |")
out.append("|---|---|---|---|---|---|")
for job, pair in by.items():
    if "rust" not in pair and "py" in pair:
        for r in pair["py"]:
            out.append(
                f"| {job} | `{r['cmd'].split('/pytorch/')[1].split(' --output')[0]}` | "
                f"{r['seconds']:.1f} | {r['exit']} | {r['quality']} | {own_elapsed(r['stdout'])} |"
            )

out.append("\n### per-run listing for the RL and long jobs\n")
for job, pair in by.items():
    if "rust" in pair and (stats(pair["rust"])[0] > 10 or stats(pair["py"])[0] > 10):
        for lang in ("rust", "py"):
            xs = ", ".join(f"{r['seconds']:.1f}" for r in pair[lang])
            out.append(f"- {job} {lang}: {xs}")

# loads
out.append("\n### load averages (1-minute) before and after each job\n")
for line in open(f"{S}/batches.jsonl"):
    b = json.loads(line)
    out.append(f"- {b['job']}: before {b['load_before'][0]:.2f}, after {b['load_after'][0]:.2f}")
bad = [r for r in rows if r["exit"] != 0]
out.append(f"\nnon-zero exits: {len(bad)}")
for r in bad:
    out.append(f"- {r['job']} {r['lang']} {r['kind']}{r['index']}: exit {r['exit']}")
maxbusy = max(r["busy_before"] for r in rows)
out.append(
    f"max instantaneous busy share before any run: {maxbusy:.3f}; "
    f"max 1-minute load at a run start: {max(r['load_before'][0] for r in rows):.2f}"
)
open(f"{S}/tables.md", "w").write("\n".join(out) + "\n")
print("\n".join(out))
