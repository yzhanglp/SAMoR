"""Procedurally built stick-figure skeletons for the examples (no external asset): a 21-joint humanoid and a 26-joint quadruped.

Axes: Z up, +Y forward, character right = +X. Units: skeleton-normalised, max |joint - root| = 0.94 (the convention of both
families). ``rest_pose()`` is root-centred (rest anchor); ``first_frame()`` stands on the floor z = 0 (first-frame anchor).
``kind='quadruped'`` selects the four-legged figure. These toy rigs only demonstrate that the code runs; they say nothing about
output quality on real characters. Replace them with your own skeleton: joint names, parent indices (root = -1) and joint
positions in the same convention.
"""
import json

import numpy as np

_JOINTS = [  # name, parent, position (metres before normalisation)
    ('Hips', -1, (0.00, 0.00, 1.00)),
    ('Spine', 0, (0.00, 0.00, 1.12)),
    ('Spine1', 1, (0.00, 0.00, 1.28)),
    ('Neck', 2, (0.00, 0.00, 1.48)),
    ('Head', 3, (0.00, 0.00, 1.60)),
    ('LeftShoulder', 2, (-0.08, 0.00, 1.44)),
    ('LeftArm', 5, (-0.18, 0.00, 1.44)),
    ('LeftForeArm', 6, (-0.45, 0.00, 1.44)),
    ('LeftHand', 7, (-0.70, 0.00, 1.44)),
    ('RightShoulder', 2, (0.08, 0.00, 1.44)),
    ('RightArm', 9, (0.18, 0.00, 1.44)),
    ('RightForeArm', 10, (0.45, 0.00, 1.44)),
    ('RightHand', 11, (0.70, 0.00, 1.44)),
    ('LeftUpLeg', 0, (-0.10, 0.00, 0.95)),
    ('LeftLeg', 13, (-0.10, 0.00, 0.52)),
    ('LeftFoot', 14, (-0.10, 0.00, 0.08)),
    ('LeftToeBase', 15, (-0.10, 0.12, 0.02)),
    ('RightUpLeg', 0, (0.10, 0.00, 0.95)),
    ('RightLeg', 17, (0.10, 0.00, 0.52)),
    ('RightFoot', 18, (0.10, 0.00, 0.08)),
    ('RightToeBase', 19, (0.10, 0.12, 0.02)),
]

_QUADRUPED = [  # a dog-like figure facing +Y (metres before normalisation)
    ('Hips', -1, (0.00, 0.00, 0.55)),
    ('Spine', 0, (0.00, 0.15, 0.57)),
    ('Spine1', 1, (0.00, 0.30, 0.58)),
    ('Chest', 2, (0.00, 0.42, 0.58)),
    ('Neck', 3, (0.00, 0.55, 0.68)),
    ('Head', 4, (0.00, 0.66, 0.76)),
    ('Nose', 5, (0.00, 0.82, 0.72)),
    ('Tail1', 0, (0.00, -0.12, 0.56)),
    ('Tail2', 7, (0.00, -0.25, 0.52)),
    ('Tail3', 8, (0.00, -0.37, 0.46)),
    ('LeftFrontUpperLeg', 3, (-0.10, 0.44, 0.50)),
    ('LeftFrontLeg', 10, (-0.10, 0.42, 0.29)),
    ('LeftFrontFoot', 11, (-0.10, 0.44, 0.06)),
    ('LeftFrontToe', 12, (-0.10, 0.50, 0.01)),
    ('RightFrontUpperLeg', 3, (0.10, 0.44, 0.50)),
    ('RightFrontLeg', 14, (0.10, 0.42, 0.29)),
    ('RightFrontFoot', 15, (0.10, 0.44, 0.06)),
    ('RightFrontToe', 16, (0.10, 0.50, 0.01)),
    ('LeftHindUpperLeg', 0, (-0.10, -0.02, 0.50)),
    ('LeftHindLeg', 18, (-0.10, 0.06, 0.30)),
    ('LeftHindFoot', 19, (-0.10, -0.04, 0.08)),
    ('LeftHindToe', 20, (-0.10, 0.03, 0.01)),
    ('RightHindUpperLeg', 0, (0.10, -0.02, 0.50)),
    ('RightHindLeg', 22, (0.10, 0.06, 0.30)),
    ('RightHindFoot', 23, (0.10, -0.04, 0.08)),
    ('RightHindToe', 24, (0.10, 0.03, 0.01)),
]
_KINDS = {'humanoid': _JOINTS, 'quadruped': _QUADRUPED}


def _base(kind='humanoid'):
    J = _KINDS[kind]
    names = [j[0] for j in J]
    parents = [j[1] for j in J]
    p = np.array([j[2] for j in J], np.float32)
    p = p - p[0:1]
    p = p * (0.94 / np.linalg.norm(p, axis=1).max())
    return names, parents, p


def rest_pose(kind='humanoid'):
    """-> names, parents, (J, 3) root-centred bind/rest pose."""
    return _base(kind)


def first_frame(kind='humanoid'):
    """-> names, parents, (J, 3) absolute positions standing on the floor (min z = 0)."""
    names, parents, p = _base(kind)
    p = p.copy(); p[:, 2] -= p[:, 2].min()
    return names, parents, p


def save_json(path, family, kind='humanoid'):
    """Write a rig JSON for ``samor generate --rig-json``: family 'rest' -> rest pose, otherwise the first frame."""
    names, parents, p = rest_pose(kind) if family == 'rest' else first_frame(kind)
    with open(path, 'w') as f:
        json.dump({'joint_names': names, 'parents': parents, 'joints': p.tolist()}, f, indent=1)
