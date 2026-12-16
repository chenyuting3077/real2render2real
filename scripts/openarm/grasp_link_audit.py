"""Offline OpenArm scene audit from recorded Isaac link poses (one sample per step)."""

import csv
import itertools
from pathlib import Path
import sys
from xml.etree import ElementTree

import coal
import numpy as np
from scipy.spatial.transform import Rotation

REPO = Path(__file__).resolve().parents[2]


def link_models(urdf):
    tree = ElementTree.parse(urdf)
    loader = coal.MeshLoader()
    models, offsets = {}, {}
    for link in tree.findall("link"):
        for collision in link.findall("collision"):
            name = link.get("name")
            if name in models:
                raise ValueError(f"Multiple collision shapes on {name}")
            mesh = collision.find("geometry/mesh")
            models[name] = loader.load(
                str(urdf.parent / mesh.get("filename")), np.fromstring(mesh.get("scale"), sep=" ")
            )
            origin = collision.find("origin")
            offset = np.eye(4)
            offset[:3, :3] = Rotation.from_euler(
                "xyz", np.fromstring(origin.get("rpy", "0 0 0"), sep=" ")
            ).as_matrix()
            offset[:3, 3] = np.fromstring(origin.get("xyz", "0 0 0"), sep=" ")
            offsets[name] = offset
    adjacent = {
        frozenset(j.find(k).get("link") for k in ("parent", "child")) for j in tree.findall("joint")
    }
    pairs = [
        (a, b, "robot") for a, b in itertools.combinations(models, 2) if frozenset((a, b)) not in adjacent
    ]
    for name in models:
        if not name.endswith("link0"):
            pairs.extend(
                [
                    (name, "pad", "pad"),
                    (name, "ground", "ground"),
                    (name, "can", "finger_can" if "finger" in name else "arm_can"),
                ]
            )
    mesh = next((REPO / "outputs/pringles/state_rigid_20261104_193955").glob("*fixed_normals_centered.obj"))
    hull = loader.load(str(mesh))
    hull.buildConvexHull(True, "Qt")
    models.update(
        can=hull.convex,
        pad=coal.Box(0.48, 0.57, 0.28),
        ground=coal.Halfspace(np.array([0.0, 0.0, 1.0]), 0.0),
    )
    return models, offsets, pairs


def phases(closed):
    seen = False
    for left, right in closed:
        if left and right:
            yield "handover"
        elif left:
            yield "left_transport_right_retreat"
        elif right:
            yield "right_transport"
        else:
            yield "retreat" if seen else "approach"
        seen |= bool(left or right)


def main(folder):
    models, offsets, pairs = link_models(REPO / "data/openarm_description/openarm_bimanual.urdf")
    request = coal.CollisionRequest()
    poses = {"pad": coal.Transform3s(np.eye(3), np.array([0.27, 0.0, 0.14])), "ground": coal.Transform3s()}
    with np.load(folder / "links.npz") as links, np.load(folder / "trajectory.npz") as traj:
        indices = [links["names"].tolist().index(n) for n in offsets]
        bodies = links["poses"][:, indices]
        with (folder / "collision_pairs.csv").open("w") as stream:
            writer = csv.writer(stream)
            writer.writerow(("count", "phase", "category", "link_a", "link_b"))
            for count, phase, frame, obj in zip(
                traj["count"], phases(traj["closed"]), bodies, traj["objects"], strict=True
            ):
                for (name, offset), pose in zip(offsets.items(), frame):
                    world = np.eye(4)
                    world[:3, :3] = Rotation.from_quat(pose[[4, 5, 6, 3]]).as_matrix()
                    world[:3, 3] = pose[:3]
                    m = world @ offset
                    poses[name] = coal.Transform3s(m[:3, :3], m[:3, 3])
                poses["can"] = coal.Transform3s(Rotation.from_quat(obj[[4, 5, 6, 3]]).as_matrix(), obj[:3])
                for a, b, category in pairs:
                    if coal.collide(
                        models[a], poses[a], models[b], poses[b], request, coal.CollisionResult()
                    ):
                        writer.writerow((count, phase, category, a, b))


if __name__ == "__main__":
    main(Path(sys.argv[1]))
