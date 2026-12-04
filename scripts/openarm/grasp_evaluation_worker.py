"""Isolated Isaac worker. The parent evaluates fixed pairs with the native replay."""

import json
from pathlib import Path
import sys
from time import perf_counter

import numpy as np

from run_openarm_pringles import _run_simulation


def main():
    stage, output, *ids = sys.argv[1:]
    root = Path(output)
    ids = [int(value) for value in ids]
    config = json.loads((root / "config.json").read_text())
    pool = json.loads((root / "pool.json").read_text())
    candidates = pool["hands"]["left"]["grasp_candidates"]
    indices = {g["source_candidate"]: i for i, g in enumerate(candidates)}
    folder = root / str(ids[0])
    metadata = root / "pool.json" if stage == "screen" else folder / "handoff.json"
    sys.argv = [
        sys.argv[0],
        "--task",
        "bimanual-track",
        "--grasp-source",
        "preserved",
        "--bimanual-data",
        str(metadata),
        "--dig-config",
        config["dig_config"],
        "--output-dir",
        str(folder),
        "--num-envs",
        "1",
        "--seed",
        str(config["seed"]),
        "--can-xy",
        *map(str, config["can_xy"]),
        "--max-episodes",
        "1",
        "--auto-start",
        "--no-save",
        "--headless",
    ]

    def instrument(base):
        class MeasuredReplay(base):
            def _screen_video_grasps(self):
                valid = self.valid_grasp_indices["left"]
                for candidate_id in ids:
                    started = perf_counter()
                    index = indices[candidate_id] if stage == "screen" else 0
                    if index not in valid:
                        raise ValueError(f"Candidate {candidate_id} failed input geometry validation")
                    self.valid_grasp_indices["left"] = [index]
                    samples = []

                    def observe(frame, side, ep, er):
                        samples.append(
                            dict(
                                track_step=int(frame),
                                side=side,
                                position_m=float(ep[0]),
                                rotation_rad=float(er[0]),
                            )
                        )

                    result = super()._screen_video_grasps(observe)
                    seconds = perf_counter() - started
                    gate = dict(normalized_error=float(result[1][0]), samples=samples, seconds=seconds)
                    path = root / str(candidate_id) / "gate.json"
                    if stage == "screen" or not path.exists():
                        path.write_text(json.dumps(gate, indent=2))
                    else:
                        previous = json.loads(path.read_text())
                        if (
                            previous["samples"] != samples
                            or previous["normalized_error"] != gate["normalized_error"]
                        ):
                            raise RuntimeError(f"Screen and replay disagree for {candidate_id}")
                if stage == "screen":
                    (root / "screen.complete").touch()
                    raise SystemExit(0)
                self.replay_started = perf_counter()
                self.link_trace = []
                return result

            def _handle_manipulation(self, count):
                super()._handle_manipulation(count)
                poses = self.robot.data.body_state_w[0, :, :7].clone()
                poses[:, :3] -= self.scene.env_origins[0]
                self.link_trace.append(poses.cpu().numpy())

            def _finish_episode(self):
                if getattr(self, "link_trace", None):
                    arrays = {
                        k: np.asarray(v) if k in ("count", "closed") else np.asarray(v)[:, 0]
                        for k, v in self.audit.items()
                    }
                    np.savez_compressed(folder / "trajectory.npz", **arrays)
                    np.savez_compressed(
                        folder / "links.npz", poses=self.link_trace, names=self.robot.body_names
                    )
                    result = dict(
                        names=[self.robot.joint_names[i] for i in self.log_joint_ids],
                        replay_pass=bool(self.success_envs[0]),
                        seconds=perf_counter() - self.replay_started,
                    )
                    (folder / "replay.json").write_text(json.dumps(result))
                return super()._finish_episode()

        return MeasuredReplay

    _run_simulation(instrument)


if __name__ == "__main__":
    main()
