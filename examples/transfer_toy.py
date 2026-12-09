"""Motion transfer example (``samor.transfer``), runnable without any asset: an execution test, not a quality demonstration.

    export SAMOR_WEIGHTS_DIR=/path/to/weights      # samor_firstframe_s1_ep115_rvq4_transfer.pth (the transfer S1; no generator file needed)
    python examples/transfer_toy.py --out results/toy_transfer.npz --preview results/toy_transfer.mp4

Source: the procedural humanoid stick figure of examples/toy_rig.py, animated here by a simple procedural leg / arm swing (48 frames at
30 fps, root frozen, floor z = 0). Target: the procedural quadruped stick figure standing on the floor. Both are made by this repository,
so no third-party data is involved; neither is a real character, and the result says nothing about quality on real characters.

The script also writes the two inputs as JSON next to --out (toy_source_motion.json, toy_target_pose.json), so the same run can be
repeated from the command line:

    samor transfer --source results/toy_source_motion.json --target results/toy_target_pose.json --out results/toy_transfer_cli.npz

For your own data: the source is a 16-64-frame clip as joint positions (Z up, root frozen at its frame-0 position, floor z = 0, about
unit size; ``samor.transfer.prepare_motion`` or ``--prepare`` freezes the root and sets the floor), the target is one pose of the target
character in the same convention. See the README section "Motion transfer".
"""
import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import samor.transfer as T  # noqa: E402
import toy_rig  # noqa: E402


def _rx(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[1, 0, 0], [0, c, -s], [0, s, c]])


def _ry(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])


def toy_walk(n_frames=48, fps=30.0):
    """Procedural walk in place of the toy humanoid: arms lowered, then hip / knee / shoulder / elbow pitch about X (one stride per second).
    -> names, parents, positions (T, J, 3) in the first-frame convention (root frozen, floor z = 0)."""
    names, parents, P0 = toy_rig.first_frame('humanoid')
    J = len(names)
    off = np.array([P0[j] - P0[p] if p >= 0 else P0[j] for j, p in enumerate(parents)], np.float64)
    idx = {n: i for i, n in enumerate(names)}
    out = np.zeros((n_frames, J, 3))
    for t in range(n_frames):
        ph = 2 * np.pi * t / fps                       # 1 Hz stride
        loc = {j: np.eye(3) for j in range(J)}
        for side, sgn in (('Left', 1.0), ('Right', -1.0)):
            hip = 0.45 * np.sin(ph) * sgn
            loc[idx[side + 'UpLeg']] = _rx(hip)
            loc[idx[side + 'Leg']] = _rx(-0.6 * max(0.0, np.sin(ph + np.pi / 2) * sgn))
            loc[idx[side + 'Arm']] = _rx(-0.35 * np.sin(ph) * sgn) @ _ry(-1.2 * sgn)      # arms lowered from the T-pose, then swung
            loc[idx[side + 'ForeArm']] = _rx(0.25)
        G = [None] * J
        for j in range(J):
            p = parents[j]
            if p < 0:
                G[j] = loc[j]; out[t, j] = off[j]
            else:
                G[j] = G[p] @ loc[j]; out[t, j] = out[t, p] + G[p] @ off[j]
    return names, parents, T.prepare_motion(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--frames', type=int, default=48, help='16..64 (one S1 window)')
    ap.add_argument('--device', default='cuda')
    ap.add_argument('--out', default='toy_transfer.npz')
    ap.add_argument('--preview', default=None, help='also write source | target pose | result (.mp4 or .gif; needs samor[preview])')
    a = ap.parse_args()

    s_names, s_par, S = toy_walk(a.frames)
    t_names, t_par, A = toy_rig.first_frame('quadruped')
    d = os.path.dirname(os.path.abspath(a.out))
    os.makedirs(d, exist_ok=True)
    with open(os.path.join(d, 'toy_source_motion.json'), 'w') as f:
        json.dump(dict(joint_names=s_names, parents=s_par, positions=np.round(S, 6).tolist(), fps=30), f)
    with open(os.path.join(d, 'toy_target_pose.json'), 'w') as f:
        json.dump(dict(joint_names=t_names, parents=t_par, joints=np.round(A, 6).tolist()), f, indent=1)
    S = np.asarray(json.load(open(os.path.join(d, 'toy_source_motion.json')))['positions'], np.float32)   # exactly what the CLI reads
    A = np.asarray(json.load(open(os.path.join(d, 'toy_target_pose.json')))['joints'], np.float32)

    tr = T.Transfer.load(device=a.device)
    out = tr.transfer(S, s_par, s_names, A, t_par, t_names)
    print(f"transfer: {out['n_frames']} frames, {len(s_names)} -> {len(t_names)} joints, positions {out['positions'].shape}, "
          f"checkpoint {out['checkpoint']['file']}")
    T.save(a.out, out, fps=30, extra=dict(source='examples/transfer_toy.py toy_walk (procedural)', target="examples/toy_rig.py first_frame('quadruped')"))
    print('wrote', a.out)
    if a.preview:
        from samor.preview import render_transfer
        print('preview', render_transfer(a.out, a.preview, fps=30))


if __name__ == '__main__':
    main()
