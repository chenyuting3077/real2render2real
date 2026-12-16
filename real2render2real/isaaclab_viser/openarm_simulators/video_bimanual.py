"""Video-derived hand assignments and grasp candidates for R2R2R rigid objects.

RSRD stores MANO keypoints in the registered first-object frame, in dataset
units. Object deltas move each part in that frame. Never treat hand presence
as grasp contact, nor replace the recorded object motion with a motion primitive.
"""

import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation


SIDES = ("left", "right")


def pose_matrix(wxyz_xyz):
    pose = np.asarray(wxyz_xyz, dtype=float)
    matrix = np.eye(4)
    matrix[:3, :3] = Rotation.from_quat(pose[[1, 2, 3, 0]]).as_matrix()
    matrix[:3, 3] = pose[4:]
    return matrix


def source_digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def contact_intervals(mask):
    mask = np.r_[False, np.asarray(mask, dtype=bool), False].astype(int)
    edges = np.flatnonzero(np.diff(mask))
    return [[int(a), int(b-1)] for a, b in zip(edges[::2], edges[1::2])]


def infer_contact(distances, enter=0.04, leave=0.055, min_frames=3):
    """Hysteresis on finger-to-surface distance; absent detections stay unknown/off."""
    if not 0 < enter < leave:
        raise ValueError("Expected 0 < contact enter distance < leave distance")
    active = False
    mask = np.zeros(len(distances), dtype=bool)
    for frame, distance in enumerate(distances):
        if not np.isfinite(distance):
            active = False
        elif active:
            active = distance <= leave
        else:
            active = distance <= enter
        mask[frame] = active
    for start, end in contact_intervals(mask):
        if end-start+1 < min_frames:
            mask[start:end+1] = False
    return mask


def hand_observations(track, mesh_vertices, scale, object_index=0):
    """Return per-hand keypoints in the moving object's local, metric frame."""
    if scale <= 0:
        raise ValueError("Dataset scale must be positive")
    if not track.get("hands"):
        raise ValueError("Track contains no hand reconstruction; rerun tracking with --save-hand")
    deltas = np.asarray(track["part_deltas"], dtype=float)
    if deltas.ndim != 3 or deltas.shape[-1] != 7:
        raise ValueError("Expected part_deltas with shape (frames, parts, 7)")
    initial = [pose_matrix(a) @ pose_matrix(b) for a, b in zip(track["T_world_objinit"], track["T_objreg_objinit"])]
    part_in_base = np.linalg.inv(initial[0]) @ initial[object_index]
    tree = cKDTree(mesh_vertices)
    points = {side: np.full((len(deltas), 21, 3), np.nan) for side in SIDES}
    distances = {side: np.full(len(deltas), np.inf) for side in SIDES}
    for frame, delta in enumerate(deltas[:, object_index]):
        hands = track["hands"].get(str(frame), track["hands"].get(frame))
        if hands is None:
            continue
        inverse = np.linalg.inv(part_in_base @ pose_matrix(delta))
        for side, hand in zip(SIDES, hands):
            if hand is None:
                continue
            keypoints = np.asarray(hand["keypoints_3d"], dtype=float).reshape(-1, 21, 3)
            local = (keypoints @ inverse[:3, :3].T + inverse[:3, 3]) / scale
            scores = tree.query(local[:, [4, 8]].reshape(-1, 3))[0].reshape(-1, 2).mean(axis=1)
            best = int(np.argmin(scores))
            points[side][frame] = local[best]
            distances[side][frame] = scores[best]
    return points, distances


def grasp_candidates(mesh, points, contact, *, max_width=0.088, candidates=12, samples=1000):
    """Use the official antipodal sampler, ranked by observed thumb/index proximity.

    Store the sampler TCP frame for each signed closing axis. Record the
    wrist-derived frame alongside it for controlled replay comparisons.
    These are estimates: robot reachability/collision checks are still required.
    """
    from jaxmp.extras.grasp_antipodal import AntipodalGrasps

    observed = points[contact & np.isfinite(points).all(axis=(1, 2))]
    if len(observed) == 0:
        raise ValueError("No observed contact frames for grasp ranking")
    fingers = observed[:, [4, 8]].mean(axis=1)
    wrist = np.median(observed[:, 0], axis=0)
    grasps = AntipodalGrasps.from_sample_mesh(mesh, max_samples=samples, max_width=max_width)
    centers, axes = np.asarray(grasps.centers), np.asarray(grasps.axes)
    if len(centers) == 0:
        raise ValueError("No antipodal grasps within the robot gripper's width")
    sampler_frames = [np.asarray(grasps.to_se3(along_axis="y", flip_axis=flip).rotation().wxyz)
                      for flip in (False, True)]
    scores = np.median(np.linalg.norm(centers[:, None] - fingers[None], axis=-1), axis=1)
    result = []
    for index in np.argsort(scores):
        center, y = centers[index].astype(float), axes[index].astype(float)
        if not np.isfinite(y).all() or np.linalg.norm(y) < 1e-6:
            continue
        y /= np.linalg.norm(y)
        z = center - wrist
        z -= np.dot(z, y) * y
        wrist_rotation = None
        if np.linalg.norm(z) >= 1e-6:
            z /= np.linalg.norm(z)
            wrist_rotation = np.stack([np.cross(y, z), y, z], axis=1)
        positive = mesh.ray.intersects_location(center[None], y[None], multiple_hits=False)[0]
        negative = mesh.ray.intersects_location(center[None], -y[None], multiple_hits=False)[0]
        if not len(positive) or not len(negative):
            continue
        span = float(np.linalg.norm(positive[0] - negative[0]))
        if not 1e-5 < span <= max_width:
            continue
        for frames, symmetry in zip(sampler_frames, (np.eye(3), np.diag([-1., -1., 1.]))):
            proposal = dict(position=center.tolist(), orientation=frames[index].tolist(), width=span/2,
                            grasp_frame="sampler", sampler_index=int(index), video_distance_score_m=float(scores[index]))
            if wrist_rotation is not None:
                quat = Rotation.from_matrix(wrist_rotation @ symmetry).as_quat()[[3, 0, 1, 2]]
                proposal["wrist_orientation"] = quat.tolist()
            result.append(proposal)
        if len(result) >= candidates:
            break
    if not result:
        raise ValueError("Could not construct a finite, width-valid grasp from observed hands")
    return result


def prepare_bimanual_data(track_path, scale, mesh_path, *, object_index=0,
                          enter=0.04, leave=0.055, max_width=0.088, seed=0, source_fps=None):
    import trimesh

    track_path, mesh_path = Path(track_path).resolve(), Path(mesh_path).resolve()
    track = json.loads(track_path.read_text())
    mesh = trimesh.load(mesh_path, force="mesh")
    points, distances = hand_observations(track, mesh.vertices, scale, object_index)
    hands = {}
    for side in SIDES:
        contact = infer_contact(distances[side], enter, leave)
        if not contact.any():
            raise ValueError(f"No supported {side}-hand contact interval; cannot produce a bimanual replay")
        # Save reproducible geometric proposals; no object-specific coordinates.
        np.random.seed(seed)
        proposals = grasp_candidates(mesh, points[side], contact, max_width=max_width)
        hands[side] = dict(contact=contact.tolist(), intervals=contact_intervals(contact),
                           observed=np.isfinite(distances[side]).tolist(),
                           distance_m=[float(x) if np.isfinite(x) else None for x in distances[side]],
                           grasp_candidates=proposals, selected_grasp=0)
    return dict(schema_version=1, source=dict(track_path=str(track_path), track_sha256=source_digest(track_path),
                mesh_path=str(mesh_path), frame_count=len(track["part_deltas"]), scale=float(scale),
                object_index=object_index, hand_frame="registered_first_object", units="metres", fps=source_fps),
                estimation=dict(enter_distance_m=enter, leave_distance_m=leave, seed=seed,
                                robot_feasibility="not-yet-validated"), hands=hands)


def replay_grasps(candidates, source, saved=None):
    """Return object-local TCP frames; legacy video metadata stores wrist frames."""
    if source == "saved":
        if saved is None:
            raise ValueError("A saved grasp requires a file and index for each hand")
        path, index = saved
        index = int(index)
        poses = json.loads(Path(path).read_text())
        if not isinstance(poses, list) or not 0 <= index < len(poses):
            raise ValueError(f"Invalid grasp index {index} in {path}")
        candidates = [poses[index]]
    result = []
    for i, candidate in enumerate(candidates):
        q = np.asarray(candidate["orientation"], dtype=float)
        xyz = np.asarray(candidate["position"], dtype=float)
        if (q.shape != (4,) or not np.isclose(np.linalg.norm(q), 1, atol=1e-4)
                or xyz.shape != (3,) or not np.isfinite(xyz).all()
                or not 0 <= candidate["width"] <= 0.044):
            raise ValueError(f"Invalid OpenArm grasp pose or width at candidate {i}")
        grasp = dict(candidate, source_candidate=index if source == "saved" else i)
        if source == "sampler" and candidate.get("grasp_frame") != "sampler":
            # Historical files retain the signed closing axis in column Y.
            import jax.numpy as jnp
            from jaxmp.extras.grasp_antipodal import AntipodalGrasps

            axis = Rotation.from_quat(q[[1, 2, 3, 0]]).as_matrix()[:, 1]
            pair = AntipodalGrasps(centers=jnp.asarray(xyz[None]), axes=jnp.asarray(axis[None]))
            grasp["orientation"] = np.asarray(pair.to_se3(along_axis="y").rotation().wxyz[0]).tolist()
        elif source == "wrist":
            if candidate.get("grasp_frame") == "sampler" and "wrist_orientation" not in candidate:
                continue
            grasp["orientation"] = candidate.get("wrist_orientation", candidate["orientation"])
        elif source == "saved":
            grasp["source_file"] = str(Path(path).resolve())
        result.append(grasp)
    if not result:
        raise ValueError(f"No valid {source} grasp frames for this hand")
    return result


def load_bimanual_data(path, track_path, scale, max_finger=0.044):
    data = json.loads(Path(path).read_text())
    source = data["source"]
    if data.get("schema_version") != 1 or source_digest(track_path) != source["track_sha256"]:
        raise ValueError("Bimanual metadata does not match this video track; regenerate it")
    if not np.isclose(source["scale"], scale):
        raise ValueError("Bimanual metadata uses a different dataset scale")
    for side in SIDES:
        hand = data["hands"][side]
        if len(hand["contact"]) != source["frame_count"] or not any(hand["contact"]):
            raise ValueError(f"Invalid {side}-hand contact timeline")
        grasp = hand["grasp_candidates"][hand["selected_grasp"]]
        if not 0 <= grasp["width"] <= max_finger:
            raise ValueError(f"{side}-hand grasp exceeds finger range")
        pose_matrix(grasp["orientation"] + grasp["position"])
    return data


class VideoContactTimeline:
    """Map source-video contact frames to the existing replay clock, without frame windows."""

    def __init__(self, data, config, raw_start=4, upsample=3):
        self.config = config
        self.contacts = np.stack([data["hands"][s]["contact"] for s in SIDES], axis=1)
        self.raw_start, self.upsample = raw_start, upsample
        self.intervals = {s: contact_intervals(self.contacts[raw_start:, i]) for i, s in enumerate(SIDES)}
        self.l_gripper_closed = self.r_gripper_closed = self.gripper_closed = False

    def _randomize_ee_pose_offset(self):
        pass  # Initial object/grasp/view augmentations remain in the original simulator.

    def update(self, count):
        step = count-self.config.grasp_phase_steps
        raw_frame = self.raw_start + int(np.floor(max(step, 0)/self.upsample))
        active = self.contacts[raw_frame] if step >= 0 and raw_frame < len(self.contacts) else [False, False]
        self.l_gripper_closed, self.r_gripper_closed = map(bool, active)
        self.gripper_closed = self.l_gripper_closed or self.r_gripper_closed

    def phase(self, side, count):
        """Return stage, interpolation fraction and source clip anchor for the hand."""
        duration = self.config.grasp_phase_steps-self.config.setup_phase_steps
        windows = []
        for start, end in self.intervals[side]:
            grasp = self.config.grasp_phase_steps + start*self.upsample
            release = self.config.grasp_phase_steps + (end+1)*self.upsample
            approach = max(self.config.setup_phase_steps+1, grasp-duration)
            windows.append((start, end, approach, grasp, release))
            if grasp <= count < release:
                return "grasp", 1., None
        for start, end, approach, grasp, release in windows:
            if approach <= count < grasp:
                return "approach", (count-approach)/max(grasp-approach, 1), start*self.upsample
        past = [window for window in windows if count >= window[-1]]
        if past:
            start, end, approach, grasp, release = past[-1]
            if count < release+duration:
                return "retreat", (count-release)/duration, end*self.upsample
        return "idle", 0., None


class ObservedApproach:
    """A hand entering the clip later approaches from its measured home TCP.

    Hand midpoints are in the registered first-object frame, in metres. At
    contact the robot grasp offset replaces the human fingertip offset.
    """
    def __init__(self, track, data, vertices, raw_start, scale):
        local, _ = hand_observations(track, vertices, scale)
        self.paths = {}
        for side in SIDES:
            observed = np.isfinite(local[side]).all(axis=(1, 2))
            contact = np.asarray(data["hands"][side]["contact"], dtype=bool)
            contact_ids = np.flatnonzero(contact[raw_start:])
            if not len(contact_ids) or observed[raw_start]:
                continue
            end = raw_start + int(contact_ids[0])
            if not observed[end]:
                raise ValueError(f"Missing {side} hand observation at first contact")
            # Use the contiguous observed reach leading into contact. A gap
            # before the reach is unknown, so keep the arm parked across it.
            start = end
            while start > raw_start and observed[start-1]:
                start -= 1
            if start == end:
                raise ValueError(f"No observed approach before first {side} contact")
            points = []
            for frame in range(start, end+1):
                delta = pose_matrix(track["part_deltas"][frame][0])
                midpoint = local[side][frame, [4, 8]].mean(axis=0)
                points.append(delta[:3, :3] @ midpoint + delta[:3, 3]/scale)
            self.paths[side] = (start-raw_start, end-raw_start, np.asarray(points))

    def target(self, side, frame, home, initial_tf, contact_target):
        from scipy.spatial.transform import Slerp

        start, end, points = self.paths[side]
        if frame <= start:
            return home.copy()
        pos = np.clip(frame-start, 0, len(points)-1)
        k = int(pos)
        hand = points[k] + (pos-k)*(points[min(k+1, len(points)-1)]-points[k])
        fraction = pos/(end-start)
        weight = fraction*fraction*(3-2*fraction)
        aligned = contact_target[:3] + initial_tf[:3, :3] @ (hand-points[-1])
        rotations = Rotation.from_quat(np.stack([home[3:], contact_target[3:]])[:, [1, 2, 3, 0]])
        quat = Slerp([0., 1.], rotations)(weight).as_quat()[[3, 0, 1, 2]]
        return np.r_[(1-weight)*home[:3]+weight*aligned, quat]
