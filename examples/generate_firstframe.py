"""First-frame generator example (config ``firstframe``: ep83 + EXPO + updated first-frame ResT).

    export SAMOR_WEIGHTS_DIR=/path/to/weights      # samor_firstframe_s1_ep83.pth, samor_firstframe_r33_expo_maskT_s42_step6000.pth,
                                                   # samor_firstframe_updated_v2_resT_s42_step8000.pth
    python examples/generate_firstframe.py --text "A person walks forward." --frames 64 --out results/ff_walk.npz --preview results/ff_walk.mp4

The condition is the joint positions of the motion's first frame: Z up, facing +Y, root at x = y = 0, ground at z = 0 (the pose
may be off the ground), scaled so that the character's rest pose has max |joint - root| = 0.94 (README "Preparing a skeleton").
Without --rig-json a procedurally built stick figure standing on the floor (examples/toy_rig.py) is used. The output is
root-free: joint positions over 16-64 frames at 30 fps, with no generated global trajectory.
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import samor  # noqa: E402
import samor.results  # noqa: E402
import toy_rig  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--text', default='An object walks forward.')
    ap.add_argument('--frames', type=int, default=64, help='16..64')
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--rig-json', default=None, help='{"joint_names", "parents", "joints"}: first-frame absolute positions')
    ap.add_argument('--toy', default='humanoid', choices=['humanoid', 'quadruped'], help='procedural rig when no --rig-json is given')
    ap.add_argument('--device', default='cuda')
    ap.add_argument('--out', default='firstframe_example.npz')
    ap.add_argument('--preview', default=None, help='also write a stick-figure preview (.mp4 or .gif; needs samor[preview])')
    a = ap.parse_args()

    gen = samor.load_generator('firstframe', device=a.device)
    if a.rig_json:
        rig = gen.rig_from_json(a.rig_json); src = os.path.basename(a.rig_json)
    else:
        names, parents, joints = toy_rig.first_frame(a.toy)
        rig = gen.rig_from_arrays(joints, parents, names); src = f'examples/toy_rig.py first_frame({a.toy!r})'
    out = gen.generate(rig, a.text, n_frames=a.frames, seed=a.seed)
    print(f"{out['config']}: {out['n_frames']} frames at {out['fps']} fps; positions {out['positions'].shape} (root-free)")
    samor.results.save(a.out, out, rig, gen, extra=dict(input=src))
    print('wrote', a.out)
    if a.preview:
        from samor.preview import render
        print('preview', render(a.out, a.preview))


if __name__ == '__main__':
    main()
