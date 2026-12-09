"""Extract a rig/animation with Blender and write SAMoR inference inputs.

blender --background --python tools/prepare_asset.py -- --input character.glb --out inputs/character --forward=-Y
Tested with Blender 4.0. Axes refer to the imported Blender world, not the source file.
"""
import argparse
import math
from pathlib import Path
import sys

import bpy
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from samor.data.prepare import prepare, write_inputs


def main(argv):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--input', required=True)
    p.add_argument('--out', required=True)
    p.add_argument('--armature', help='armature name when the asset contains several')
    p.add_argument('--root', help='root bone of the body subtree; use to omit an extra scene/control root')
    p.add_argument('--action', help='animation action name when the asset contains several')
    p.add_argument('--rest-only', action='store_true', help='extract bind pose only')
    p.add_argument('--start', type=float, help='first source frame (default action start)')
    p.add_argument('--end', type=float, help='last source frame (default action end)')
    p.add_argument('--source-fps', type=float, help='override imported frame rate (use 30 for BVH without frame time)')
    p.add_argument('--up', default='Z')
    p.add_argument('--forward', default='Y', help='facing in Blender world; negative axes: --forward=-Y')
    p.add_argument('--anchor-frame', type=int, default=0, help='index in the sampled 30 fps clip')
    p.add_argument('--ground', type=float, help='ground height in imported Blender units; default lowest joint')
    a = p.parse_args(argv)
    path = Path(a.input).resolve()
    if not path.is_file():
        p.error(f'asset not found: {path.name}')
    # Run in a separate background Blender process: importing starts a new scene.
    bpy.ops.wm.read_factory_settings(use_empty=True)
    suffix = path.suffix.lower()
    if suffix in ('.glb', '.gltf'):
        bpy.ops.import_scene.gltf(filepath=str(path))
    elif suffix == '.fbx':
        bpy.ops.import_scene.fbx(filepath=str(path))
    elif suffix == '.bvh':
        bpy.ops.import_anim.bvh(filepath=str(path), update_scene_fps=True, update_scene_duration=True)
    else:
        p.error('supported assets: .glb, .gltf, .fbx, .bvh')
    arms = [o for o in bpy.context.scene.objects if o.type == 'ARMATURE']
    if a.armature:
        arms = [o for o in arms if o.name == a.armature]
    if len(arms) != 1:
        p.error('select one --armature; available: ' + ', '.join(o.name for o in bpy.context.scene.objects if o.type == 'ARMATURE'))
    arm = arms[0]
    roots = [b for b in arm.data.bones if b.parent is None]
    if a.root:
        root = arm.data.bones.get(a.root)
        if root is None:
            p.error(f'unknown --root {a.root}; available bones: ' + ', '.join(b.name for b in arm.data.bones))
    elif len(roots) == 1:
        root = roots[0]
    else:
        p.error('select one --root subtree; roots: ' + ', '.join(b.name for b in roots))
    bones = [root]
    for b in bones:
        bones.extend(b.children)
    names = [b.name for b in bones]
    if not 2 <= len(bones) <= 72:
        p.error(f'{len(bones)} joints; SAMoR supports 2–72. Select a smaller body subtree with --root or simplify the rig.')
    index = {name: i for i, name in enumerate(names)}
    parents = [-1 if b == root else index[b.parent.name] for b in bones]
    scene = bpy.context.scene
    source_fps = a.source_fps if a.source_fps is not None else scene.render.fps / scene.render.fps_base
    if not math.isfinite(source_fps) or source_fps <= 0:
        p.error('--source-fps must be positive')
    positions = None
    active = arm.animation_data.action if arm.animation_data else None
    # Blender 4.0 imports glTF clips as armature actions; avoid silently choosing one.
    actions = [act for act in bpy.data.actions if any(fc.data_path.startswith('pose.bones[') for fc in getattr(act, 'fcurves', []))]
    if not a.rest_only:
        if a.action:
            active = bpy.data.actions.get(a.action)
            if active is None:
                p.error('unknown --action; available: ' + ', '.join(x.name for x in bpy.data.actions))
        elif len(actions) > 1:
            p.error('select --action or --rest-only; actions: ' + ', '.join(x.name for x in actions))
        elif len(actions) == 1:
            active = actions[0]
        if active is not None:
            arm.animation_data_create(); arm.animation_data.action = active
            for track in arm.animation_data.nla_tracks:
                track.mute = True
            start = a.start if a.start is not None else float(active.frame_range[0])
            end = a.end if a.end is not None else float(active.frame_range[1])
            if not math.isfinite(start) or not math.isfinite(end) or end < start:
                p.error('frame range must be finite with end >= start')
            if start < active.frame_range[0] or end > active.frame_range[1]:
                p.error('--start/--end must lie inside the selected action')
            times = start + np.arange(int(np.floor((end - start) * 30 / source_fps + 1e-8)) + 1) * source_fps / 30
            frames = []
            for t in times:
                scene.frame_set(math.floor(t), subframe=float(t % 1))
                frames.append([tuple(arm.matrix_world @ arm.pose.bones[n].head) for n in names])
            positions = np.asarray(frames)
            scene.frame_set(math.floor(start), subframe=float(start % 1))
        elif a.start is not None or a.end is not None or a.action:
            p.error('no armature animation found')
    rest = np.array([tuple(arm.matrix_world @ b.head_local) for b in bones])
    result = prepare(rest, parents, names, positions=positions, fps=30, up=a.up, forward=a.forward,
                     anchor_frame=a.anchor_frame, ground=a.ground)
    result['metadata'].update(asset=path.name, armature=arm.name, root=root.name,
                              action=active.name if active and positions is not None else None,
                              blender_version=bpy.app.version_string, imported_fps=float(source_fps))
    print('Prepared: ' + ', '.join(write_inputs(result, a.out)))
    if positions is None:
        print('No motion extracted: firstframe.json uses the bind pose. Supply an animated asset for a motion-specific first frame.')


if __name__ == '__main__':
    main(sys.argv[sys.argv.index('--') + 1:] if '--' in sys.argv else sys.argv[1:])
