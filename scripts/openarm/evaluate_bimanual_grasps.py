"""Evaluate a frozen left-grasp pool with a fixed right transform using preserved replay."""

import argparse
import copy
import csv
import json
import os
from pathlib import Path
import subprocess
import sys
from time import perf_counter

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
SNAPSHOT = REPO / "visualization_output/retargeting_audit_20261203"


def load(path):
    return json.loads(path.read_text())


def save(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def run(args, log, env):
    started = perf_counter()
    with log.open("w") as stream:
        subprocess.run(args, cwd=REPO, stdout=stream, stderr=subprocess.STDOUT, env=env, check=True)
    return perf_counter() - started


def compare_smoke(folder, fixture):
    for file, keys in [
        ("trajectory.npz", ("count", "objects", "targets", "closed", "joints", "ee")),
        ("links.npz", ("names", "poses")),
    ]:
        with np.load(folder / file) as a, np.load(fixture / file) as b:
            for key in keys:
                np.testing.assert_array_equal(a[key], b[key], err_msg=f"{folder.name} {key}")

    def hits(path):
        with path.open() as f:
            return [
                tuple(r[k] for k in ("count", "phase", "category", "link_a", "link_b"))
                for r in csv.DictReader(f)
            ]

    if hits(folder / "collision_pairs.csv") != hits(fixture / "collision_pairs.csv"):
        raise RuntimeError(f"Smoke collision mismatch: {folder}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path, help="new directory in this checkout")
    parser.add_argument("--pool", type=Path, default=SNAPSHOT / "search/input.json")
    parser.add_argument("--fixtures", type=Path, default=SNAPSHOT)
    parser.add_argument(
        "--dig-config",
        type=Path,
        default=REPO
        / "outputs/pringles/track_handover_10fps/replay_comparison/no_twist/dig/2026-10-30_181519/config.yml",
    )
    parser.add_argument("--coal-python", required=True, type=Path)
    args = parser.parse_args()
    root = args.output.resolve()
    root.relative_to(REPO)
    root.mkdir(parents=True, exist_ok=False)
    start = perf_counter()
    data = load(args.pool)
    save(root / "pool.json", data)
    # Keep the dataset alias: the replay locates track/keyframes.txt relative to this path.
    config = dict(
        dig_config=str(args.dig_config.absolute()),
        seed=0,
        can_xy=[0.31, 0.01],
        pool=str(args.pool.resolve()),
        fixtures=str(args.fixtures.resolve()),
        python=sys.executable,
        coal_python=str(args.coal_python.absolute()),
    )
    save(root / "config.json", config)
    right = data["hands"]["right"]["grasp_candidates"]
    if len(right) != 1:
        raise ValueError("Expected a fixed right-hand transform")
    ids = []
    for grasp in data["hands"]["left"]["grasp_candidates"]:
        cid = grasp["source_candidate"]
        if type(cid) is not int or cid < 0 or cid in ids:
            raise ValueError(f"Expected a unique non-negative integer source ID, got {cid!r}")
        folder = root / str(cid)
        folder.mkdir()
        pair = copy.deepcopy(data)
        pair["hands"]["left"].update(grasp_candidates=[grasp], selected_grasp=0)
        pair["hands"]["right"]["selected_grasp"] = 0
        save(folder / "handoff.json", pair)
        ids.append(cid)

    sim_env = dict(os.environ, OMNI_KIT_ACCEPT_EULA="YES", PYTHONNOUSERSITE="1", OPENBLAS_NUM_THREADS="1")
    coal_env = dict(os.environ)
    coal_env.pop("PYTHONPATH", None)
    # Wheels built with cmeel place native dependencies alongside the package.
    libs = list(
        args.coal_python.absolute().parent.parent.glob("lib/python*/site-packages/cmeel.prefix/lib")
    )
    if libs:
        coal_env["LD_LIBRARY_PATH"] = str(libs[0]) + ":" + coal_env.get("LD_LIBRARY_PATH", "")

    def worker(stage, selected, log):
        return run(
            [
                sys.executable,
                str(HERE / "grasp_evaluation_worker.py"),
                stage,
                str(root),
                *map(str, selected),
            ],
            log,
            sim_env,
        )

    def replay(cid):
        folder = root / str(cid)
        duration = worker("replay", [cid], folder / "isaac.log")
        if not (folder / "replay.json").exists():
            raise RuntimeError(f"Missing replay data; see {folder}/isaac.log")
        audit_s = run(
            [str(args.coal_python), str(HERE / "grasp_link_audit.py"), str(folder)],
            folder / "audit.log",
            coal_env,
        )
        save(folder / "cost.json", dict(replay_worker_s=duration, audit_worker_s=audit_s))

    smoke = {0: "baseline", 52: "candidate52"}
    for cid, fixture in smoke.items():
        replay(cid)
        compare_smoke(root / str(cid), args.fixtures / fixture)
    save(
        root / "smoke.json", dict(ids=list(smoke), exact_trajectory=True, exact_links=True, exact_hits=True)
    )
    remaining = [cid for cid in ids if cid not in smoke]
    screen_s = worker("screen", remaining, root / "screen.log") if remaining else 0
    if remaining and not (root / "screen.complete").exists():
        raise RuntimeError("Incomplete gate sweep; see screen.log")
    for cid in remaining:
        gate = load(root / str(cid) / "gate.json")
        if gate["normalized_error"] <= 1:
            replay(cid)
    from grasp_evaluation_metrics import summarize

    summarize(root, ids, screen_s, perf_counter() - start)


if __name__ == "__main__":
    main()
