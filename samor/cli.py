"""Command line interface: ``samor {list,verify-weights,generate,transfer,preview,...}`` (same as ``python -m samor ...``)."""
import argparse
import json
import os
import sys


def _cmd_prepare(a):
    from .data.prepare import prepare_file
    files = prepare_file(a.input, a.out, up=a.up, forward=a.forward,
                         anchor_frame=a.anchor_frame, ground=a.ground)
    print('Prepared: ' + ', '.join(files))


def _cmd_list(a):
    from .config import list_configs
    print(json.dumps(list_configs(), indent=1))


def _cmd_verify(a):
    """--config NAME [--variant V]: only the three files of that generator (exit 1 if one is missing or corrupt).
    Without --config: every registered file is checked if present; missing files are listed but are not an error unless --all,
    which requires the files of both generators with every MaskT option (8 files). The two ``reference`` S1 checkpoints are never
    required. A present file with a wrong SHA-256 is always an error."""
    from . import registry
    from .config import list_configs, load_config
    cat = registry.catalog()
    wd = a.weights_dir or os.environ.get('SAMOR_WEIGHTS_DIR')
    if a.transfer:
        if a.config:
            sys.exit('give --config or --transfer, not both')
        from .transfer import DEFAULT_TOKENIZER
        st = registry.status(DEFAULT_TOKENIZER, a.weights_dir)
        print(json.dumps(dict(transfer=dict(id=DEFAULT_TOKENIZER, file=cat[DEFAULT_TOKENIZER]['filename'], status=st), weights_dir=wd,
                              ready=st == 'ok'), indent=1))
        if st != 'ok':
            print(f"transfer is not ready: put {cat[DEFAULT_TOKENIZER]['filename']} in {wd or '$SAMOR_WEIGHTS_DIR (not set)'}", file=sys.stderr)
        return 0 if st == 'ok' else 1
    if a.config:
        cfg = load_config(a.config)
        ids = registry.config_weight_ids(cfg, a.variant)
        rows = {r: dict(id=w, file=cat[w]['filename'], status=registry.status(w, a.weights_dir)) for r, w in ids.items()}
        ok = all(v['status'] == 'ok' for v in rows.values())
        print(json.dumps(dict(config=cfg['name'], maskT_option=a.variant or cfg['weights'].get('maskT_default'), weights_dir=wd,
                              files=rows, ready=ok), indent=1))
        if not ok:
            print(f"config {cfg['name']!r} is not ready: put the files above in {wd or '$SAMOR_WEIGHTS_DIR (not set)'}", file=sys.stderr)
        return 0 if ok else 1
    res = registry.verify_all(a.weights_dir)
    configs = {}
    for name in list_configs():
        cfg = load_config(name)
        for opt in sorted(cfg['weights']['maskT_options']):
            ids = registry.config_weight_ids(cfg, opt)
            configs[f'{name}:{opt}'] = 'ready' if all(res[w] == 'ok' for w in ids.values()) else \
                'missing ' + ', '.join(cat[w]['filename'] for w in ids.values() if res[w] != 'ok')
    bad = sorted(k for k, v in res.items() if v.startswith('ChecksumError'))
    missing = sorted(k for k, v in res.items() if v == 'missing')
    gen_files = sorted({w for name in list_configs() for opt in load_config(name)['weights']['maskT_options']
                        for w in registry.config_weight_ids(load_config(name), opt).values()})
    gen_missing = [k for k in gen_files if res[k] != 'ok']
    tr_ids = [k for k, e in cat.items() if e.get('transfer_tokenizer')]
    configs['transfer'] = 'ready' if all(res[k] == 'ok' for k in tr_ids) else 'missing ' + ', '.join(cat[k]['filename'] for k in tr_ids if res[k] != 'ok')
    print(json.dumps(dict(weights_dir=wd, files={k: dict(file=cat[k]['filename'], tier=cat[k].get('tier'), status=v) for k, v in res.items()},
                          configs=configs, n_ok=sum(v == 'ok' for v in res.values()), n_missing=len(missing),
                          generator_files_missing=gen_missing, corrupt=bad), indent=1))
    if bad:
        print(f'corrupt files (wrong SHA-256): {bad}', file=sys.stderr)
        return 1
    if not any(v == 'ok' for v in res.values()):
        print(f"no registered checkpoint found in {wd or '$SAMOR_WEIGHTS_DIR (not set)'}", file=sys.stderr)
        return 1
    if a.all and gen_missing:
        print(f'--all: {len(gen_missing)} of the {len(gen_files)} generator files are missing: '
              + ', '.join(cat[k]['filename'] for k in gen_missing), file=sys.stderr)
        return 1
    return 0


def _cmd_generate(a):
    from .pipeline import Generator
    gen = Generator.from_config(a.config, device=a.device, variant=a.variant, weights_dir=a.weights_dir, allow_pending=a.allow_pending)
    if a.rig_json:
        rig = gen.rig_from_json(a.rig_json)
    elif a.chunk:
        rig = gen.rig_from_chunk(a.chunk, frame=a.anchor_frame)
    elif a.motion:
        rig = gen.rig_from_uniml3d(a.motion, a.proc)
    else:
        sys.exit('give --rig-json, --chunk (first-frame) or --motion [--proc] (rest)')
    if a.out and not a.out.endswith('.npz'):
        sys.exit('--out must end with .npz')
    from .results import save
    for s in a.seeds:
        o = gen.generate(rig, a.text, n_frames=a.frames, seconds=a.seconds, seed=s, mode=a.mode)
        print(f"seed {s}: {o['n_frames']} frames, tokens {o['tokens'].shape}" +
              (f", world {o['world'].shape}" if 'world' in o else f", positions {o['positions'].shape} (root-free)"))
        if a.out:
            path = a.out if len(a.seeds) == 1 else f'{a.out[:-4]}_seed{s}.npz'
            save(path, o, rig, gen, extra=dict(input=os.path.basename(a.rig_json or a.chunk or a.motion)))
            print('wrote', path, '(+ .json)')
            if a.preview:
                from .preview import render
                pv = a.preview if len(a.seeds) == 1 else f'{os.path.splitext(a.preview)[0]}_seed{s}{os.path.splitext(a.preview)[1]}'
                print('preview', json.dumps(render(path, pv, fps=a.preview_fps)))


def _cmd_transfer(a):
    from . import transfer as T
    if not a.out.endswith('.npz'):
        sys.exit('--out must end with .npz')
    src = T.read_motion(a.source)
    tgt = T.read_target_json(a.target)
    P = T.prepare_motion(src['positions'], scale=a.scale) if a.prepare else src['positions']
    if not a.prepare and a.scale != 1.0:
        sys.exit('--scale is applied by --prepare; add --prepare')
    tr = T.Transfer.load(device=a.device, weights_dir=a.weights_dir)
    out = tr.transfer(P, src['parents'], src['joint_names'], tgt['joints'], tgt['parents'], tgt['joint_names'])
    fps = a.fps or src.get('fps')
    T.save(a.out, out, fps=fps, extra=dict(source=os.path.basename(a.source), target=os.path.basename(a.target),
                                           prepared=bool(a.prepare), scale=a.scale if a.prepare else None))
    print(f"transfer: {out['n_frames']} frames, {len(src['joint_names'])} -> {len(tgt['joint_names'])} joints; wrote {a.out} (+ .json)")
    if a.preview:
        from .preview import render_transfer
        print('preview', json.dumps(render_transfer(a.out, a.preview, fps=fps)))


def _cmd_preview(a):
    from .preview import render
    print(json.dumps(render(a.npz, a.out, fps=a.fps, size=a.size, poster=a.poster), indent=1))


def _load_cfg(path):
    with open(path) as f:
        C = json.load(f)
    bad = [k for k, v in C.items() if isinstance(v, str) and '<' in v and '>' in v]
    bad += [f'{k}.{k2}' for k, v in C.items() if isinstance(v, dict) for k2, v2 in v.items() if isinstance(v2, str) and '<' in v2 and '>' in v2]
    if bad:
        sys.exit(f'{path}: unresolved placeholders in {bad}')
    return C


def _sids(path):
    if not path:
        return None
    with open(path) as f:
        d = json.load(f)
    return d if isinstance(d, dict) else {'train': d, 'val': d}


def _cmd_encode_ff(a):
    from .train import firstframe as FT
    splits = dict(train=a.train_list, val=a.val_list, **({'test': a.test_list} if a.test_list else {}))
    if a.group_list:
        if not a.caption_dirs:
            sys.exit('--group-list needs --caption-dirs (caption, generic, detail)')
        splits = {k: v for k, v in splits.items() if k in a.group_splits.split(',')}
        meta = FT.build_group_cache(a.motions, a.proc, splits, a.caption_dirs, a.group_list, a.out, tokenizer=a.tokenizer, device=a.device, weights_dir=a.weights_dir,
                                    starts=a.group_starts, group=a.group_name)
        print(json.dumps(dict(cache_key=meta['cache_key'], clips=meta['clips'], windows=meta['windows'], counts=meta['counts']), indent=1)); return
    if not (a.crop_eligibility and a.text_variants):
        sys.exit('the window cache needs --crop-eligibility and --text-variants (or --group-list for a group cache)')
    meta = FT.build_cache(a.motions, a.proc, dict(train=a.train_list, val=a.val_list), a.crop_eligibility, a.text_variants, a.out, tokenizer=a.tokenizer,
                          device=a.device, weights_dir=a.weights_dir, sids=_sids(a.sids))
    print(json.dumps(dict(cache_key=meta['cache_key'], stats=meta['stats']), indent=1))


def _cmd_encode_rest(a):
    from .train.rest import build_cache
    m = build_cache(a.motions, a.proc, a.captions, dict(train=a.train_list if len(a.train_list) > 1 else a.train_list[0], val=a.val_list), a.out, tokenizer=a.tokenizer, device=a.device,
                    weights_dir=a.weights_dir, sids=_sids(a.sids), fmt=a.format, variant_dirs=a.variant_dirs)
    print(json.dumps({k: dict(cache_key=v['cache_key'], n_clips=v['n_clips'], n_windows=v['n_windows']) for k, v in m.items() if k in ('train', 'val')}, indent=1))


def _cmd_train_ff(a):
    from .train.firstframe import train
    train(_load_cfg(a.config), device=a.device, weights_dir=a.weights_dir)


def _cmd_train_rest(a):
    from .train.rest_train import train
    train(_load_cfg(a.config), device=a.device, weights_dir=a.weights_dir)


def main(argv=None):
    p = argparse.ArgumentParser(prog='samor', description='SAMoR skeleton-agnostic text-to-motion')
    sp = p.add_subparsers(dest='cmd', required=True)
    sp.add_parser('list', help='list family/variant configs').set_defaults(fn=_cmd_list)
    prep = sp.add_parser('prepare', help='convert world-space skeleton JSON/NPZ to inference inputs')
    prep.add_argument('--input', required=True, help='rest_joints, parents, joint_names; optional positions and fps')
    prep.add_argument('--out', required=True, help='output directory')
    prep.add_argument('--up', default='Z', help='source up axis (X, Y, Z, -X, -Y, -Z)')
    prep.add_argument('--forward', default='Y', help='source facing axis; use --forward=-Y for a negative axis')
    prep.add_argument('--anchor-frame', type=int, default=0, help='first-frame anchor index after resampling to 30 fps')
    prep.add_argument('--ground', type=float, default=None, help='source ground height along up axis; default lowest joint')
    prep.set_defaults(fn=_cmd_prepare)
    v = sp.add_parser('verify-weights', help='sha256-check the checkpoint files of one config (--config) or of every registered file present')
    v.add_argument('--config', default=None, help="check only this generator's files: rest or firstframe")
    v.add_argument('--variant', default=None, help='MaskT option of --config (default: the config default)')
    v.add_argument('--all', action='store_true', help='require the files of both generators, all MaskT options (default: missing files are only listed)')
    v.add_argument('--transfer', action='store_true', help='check only the transfer S1 used by `samor transfer`')
    v.add_argument('--weights-dir', default=None); v.set_defaults(fn=_cmd_verify)
    g = sp.add_parser('generate', help='text-to-motion for one rig')
    g.add_argument('--config', required=True, help="'rest' or 'firstframe' ('samor list' shows both)")
    g.add_argument('--variant', default=None, help="MaskT training seed: 's42' (default) or 's43'")
    g.add_argument('--text', required=True)
    g.add_argument('--frames', type=int, default=None, help='duration in frames (first-frame family: 16-64)')
    g.add_argument('--seconds', type=float, default=None, help='duration in seconds (30 fps configs; must be a whole number of frames)')
    g.add_argument('--seeds', type=int, nargs='+', default=[0])
    g.add_argument('--mode', default=None, choices=[None, 'auto', 'single', 'continue'], help='level-0 windowing (default auto)')
    g.add_argument('--rig-json', default=None)
    g.add_argument('--chunk', default=None, help='first-frame: motion_chunks_abs chunk .npz (anchor = --anchor-frame)')
    g.add_argument('--anchor-frame', type=int, default=0)
    g.add_argument('--motion', default=None, help='rest: UniML3D R_bindrest motion .npz')
    g.add_argument('--proc', default=None, help='rest: processed rig .npz with name_embs/name_known (optional)')
    g.add_argument('--weights-dir', default=None)
    g.add_argument('--allow-pending', action='store_true', help='development only: load pending (unregistered) checkpoints')
    g.add_argument('--device', default='cuda')
    g.add_argument('--out', default=None, help='output .npz (+ .json metadata); several seeds -> <stem>_seed<k>.npz')
    g.add_argument('--preview', default=None, help='also write a preview .mp4 / .gif (needs samor[preview])')
    g.add_argument('--preview-fps', type=float, default=None, help="preview playback rate (default: the result's frame rate, 30 fps)")
    g.set_defaults(fn=_cmd_generate)
    x = sp.add_parser('transfer', help='move a motion to another skeleton with the transfer S1 (no text, deterministic)')
    x.add_argument('--source', required=True, help='source motion: .json {joint_names, parents, positions (T, J, 3), fps} or .npz with the '
                   'same arrays; 16-64 frames, Z up, root frozen at its frame-0 position with x = y = 0, floor z = 0 (or add --prepare)')
    x.add_argument('--target', required=True, help='target pose: rig JSON {joint_names, parents, joints (J, 3)}, same convention')
    x.add_argument('--prepare', action='store_true', help='freeze the source root at its frame-0 position, move it to x = y = 0 and the clip floor to z = 0 (prepare_motion)')
    x.add_argument('--scale', type=float, default=1.0, help='with --prepare: multiply the source positions by this factor')
    x.add_argument('--fps', type=float, default=None, help="source frame rate, for metadata and the preview (default: the file's fps)")
    x.add_argument('--weights-dir', default=None); x.add_argument('--device', default='cuda')
    x.add_argument('--out', required=True, help='output .npz (+ .json metadata)')
    x.add_argument('--preview', default=None, help='also write source | target pose | result as .mp4 / .gif (needs samor[preview])')
    x.set_defaults(fn=_cmd_transfer)
    pv = sp.add_parser('preview', help='stick-figure .mp4 / .gif of a saved result (needs samor[preview])')
    pv.add_argument('npz'); pv.add_argument('--out', required=True, help='.mp4 or .gif')
    pv.add_argument('--fps', type=float, default=None, help="playback rate (default: the result's frame rate)")
    pv.add_argument('--size', type=int, default=None, help='panel height in pixels (default 480; 432 per panel for transfer results)')
    pv.add_argument('--poster', default=None, help='also save the middle frame as a .png')
    pv.set_defaults(fn=_cmd_preview)
    e = sp.add_parser('encode-firstframe', help='first-frame window token cache (frozen ep83; the recipe of the released first-frame MaskT / ResT)')
    for k, h in (('--motions', 'UniML3D R_bindrest/motions dir'), ('--proc', 'R_bindrest/proc dir'), ('--train-list', 'train sid list'), ('--val-list', 'val sid list'),
                 ('--out', 'output dir')):
        e.add_argument(k, required=True, help=h)
    e.add_argument('--crop-eligibility', default=None, help='window cache: crop-eligibility npz (sid, elig_text, starts_ok)')
    e.add_argument('--text-variants', default=None, help='window cache: text-variant npz (train_/val_ sid + embs)')
    e.add_argument('--test-list', default=None, help='group cache: test sid list (only read if --group-splits includes test)')
    e.add_argument('--caption-dirs', nargs=3, default=None, help='group cache: caption, generic, detail embedding dirs (<sid>.npz)')
    e.add_argument('--group-list', default=None, help='build a GROUP cache from this clip-id list (txt or json {clips: [...]}); the EXPO gait-group list is not distributed with this release')
    e.add_argument('--group-starts', default='start0', choices=['start0', 'stride4'])
    e.add_argument('--group-splits', default='train,val,test', help="splits taken from the list (the EXPO recipe used 'train')")
    e.add_argument('--group-name', default='r33_gait_phase_v1')
    e.add_argument('--tokenizer', default='ff_s1_ep83'); e.add_argument('--sids', default=None, help='optional JSON {train: [...], val: [...]} subset')
    e.add_argument('--weights-dir', default=None); e.add_argument('--device', default='cuda'); e.set_defaults(fn=_cmd_encode_ff)
    r = sp.add_parser('encode-rest', help='rest long-sequence token cache (frozen rest S1 + E1 strategy)')
    for k, h in (('--motions', 'UniML3D R_bindrest/motions dir'), ('--proc', 'R_bindrest/proc dir'), ('--captions', 'caption_embs_caption dir'),
                 ('--val-list', 'val sid list'), ('--out', 'output dir')):
        r.add_argument(k, required=True, help=h)
    r.add_argument('--train-list', required=True, nargs='+', help='train sid list(s)')
    r.add_argument('--variant-dirs', nargs=3, default=None, help='caption / generic / detail caption-embedding dirs -> also write text_variants.npz')
    r.add_argument('--format', default='samor_token_cache_v2_longseq', help="cache format tag (UniML3D caches: 'samor_token_cache_v2_longseq__r17_v3src_v1')")
    r.add_argument('--tokenizer', default='rest_s1'); r.add_argument('--sids', default=None, help='optional JSON {train: [...], val: [...]} subset')
    r.add_argument('--weights-dir', default=None); r.add_argument('--device', default='cuda'); r.set_defaults(fn=_cmd_encode_rest)
    for name, fn, hlp in (('train-firstframe', _cmd_train_ff, 'first-frame MaskT / ResT (config: samor/configs/train/firstframe_*.json)'),
                          ('train-rest', _cmd_train_rest, 'rest MaskT / ResT (config: samor/configs/train/rest_*.json)')):
        t = sp.add_parser(name, help=hlp); t.add_argument('--config', required=True); t.add_argument('--weights-dir', default=None)
        t.add_argument('--device', default='cuda'); t.set_defaults(fn=fn)
    a = p.parse_args(argv)
    from .errors import SamorError
    try:
        return a.fn(a) or 0
    except (SamorError, ValueError, ImportError, FileNotFoundError) as e:   # refusals: one readable message, no traceback
        print(f'samor {a.cmd}: {type(e).__name__}: {e}', file=sys.stderr)
        return 2


if __name__ == '__main__':
    sys.exit(main())
