"""Rest-pose generator example (config ``rest``).

    export SAMOR_WEIGHTS_DIR=/path/to/weights      # samor_rest_s1_tokenizer.pth, samor_rest_resT_B1_step8000.pth,
                                                   # samor_rest_maskT_NEW_s42_step25000.pth
    python examples/generate_rest.py --text "A person walks forward." --seconds 2 --out results/rest_walk.npz --preview results/rest_walk.mp4

The condition is the skeleton's bind/rest pose: Z up, facing +Y, max |joint - root| = 0.94 (the code only moves the root, joint 0,
to the origin; axes and scale are yours to set, README "Preparing a skeleton"). Without --rig-json
a procedurally built stick figure (examples/toy_rig.py) is used. Output: body motion relative to the root, the generated root
path, and world positions = body + root path, at 30 fps (``samor.results`` describes the files).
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
    ap.add_argument('--seconds', type=float, default=2.0)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--rig-json', default=None, help='{"joint_names", "parents", "joints"}: bind/rest pose')
    ap.add_argument('--toy', default='humanoid', choices=['humanoid', 'quadruped'], help='procedural rig when no --rig-json is given')
    ap.add_argument('--device', default='cuda')
    ap.add_argument('--out', default='rest_example.npz')
    ap.add_argument('--preview', default=None, help='also write a stick-figure preview (.mp4 or .gif; needs samor[preview])')
    a = ap.parse_args()

    gen = samor.load_generator('rest', device=a.device)
    if a.rig_json:
        rig = gen.rig_from_json(a.rig_json); src = os.path.basename(a.rig_json)
    else:
        names, parents, joints = toy_rig.rest_pose(a.toy)
        rig = gen.rig_from_arrays(joints, parents, names); src = f'examples/toy_rig.py rest_pose({a.toy!r})'
    out = gen.generate(rig, a.text, seconds=a.seconds, seed=a.seed)
    print(f"{out['config']}: {out['n_frames']} frames at {out['fps']} fps; world {out['world'].shape}, root path {out['root_path'].shape}")
    samor.results.save(a.out, out, rig, gen, extra=dict(input=src))
    print('wrote', a.out)
    if a.preview:
        from samor.preview import render
        print('preview', render(a.out, a.preview))


if __name__ == '__main__':
    main()
