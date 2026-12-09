"""Stick-figure preview of a saved result (``samor preview result.npz --out result.mp4``).

Optional dependencies (``pip install "samor[preview]"``): matplotlib, and imageio-ffmpeg for MP4 (it ships its own ffmpeg binary).
GIF output needs only matplotlib (Pillow comes with it).

What is drawn:

* rest family: ``world`` = body + generated root path; the root path is drawn on the floor;
* first-frame family: ``positions`` exactly as generated. The output is root-free, so no trajectory is drawn or added;
* transfer results (``samor.transfer.save``): three panels, source motion | target pose (input) | transferred motion.

The left panel is a fixed front three-quarter 3D view, the right panel a side view (+Y forward to the right, Z up). The camera and axis limits are
fixed over the whole clip. Playback runs at the result's frame rate (30 fps for both generators); ``fps`` overrides it.
"""
from __future__ import annotations

import os
import textwrap

import numpy as np

from .results import load

_COL = {'left': '#2f6fd0', 'right': '#e07020', 'mid': '#333333'}


def _side(name):
    n = str(name).lower().replace('.', '_')
    if 'left' in n or n.startswith('l_') or n.endswith('_l'):
        return 'left'
    if 'right' in n or n.startswith('r_') or n.endswith('_r'):
        return 'right'
    return 'mid'


def _frames(P, parents, names, fps, title, note, size, trace=None, dpi=100):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    T = P.shape[0]
    pts = P.reshape(-1, 3) if trace is None else np.concatenate([P.reshape(-1, 3), trace], 0)
    lo, hi = pts.min(0), pts.max(0)
    lo[2] = min(lo[2], 0.0)
    c = (lo + hi) / 2
    r = max(float((hi - lo).max()) / 2 * 1.1, 0.3)
    bones = [(j, int(p)) for j, p in enumerate(parents) if p >= 0]
    cols = [_COL[_side(names[j])] for j, _ in bones]

    fig = plt.figure(figsize=(2 * size / dpi, size / dpi), dpi=dpi)
    ax = fig.add_axes([0.0, 0.08, 0.5, 0.80], projection='3d')
    ax2 = fig.add_axes([0.58, 0.16, 0.38, 0.68])
    ax.set_xlim(c[0] - r, c[0] + r); ax.set_ylim(c[1] - r, c[1] + r); ax.set_zlim(0 if lo[2] >= 0 else lo[2], 2 * r + min(lo[2], 0))
    ax.set_box_aspect((1, 1, 1)); ax.view_init(elev=15, azim=40)   # front three-quarter view (characters face +Y)
    ax.set_xlabel('X'); ax.set_ylabel('Y (forward)'); ax.set_zlabel('Z')
    ax.tick_params(labelsize=6)
    g = np.linspace(-r, r, 5)
    for v in g:   # floor grid at z = 0
        ax.plot([c[0] + v] * 2, [c[1] - r, c[1] + r], [0, 0], color='#cccccc', lw=0.6)
        ax.plot([c[0] - r, c[0] + r], [c[1] + v] * 2, [0, 0], color='#cccccc', lw=0.6)
    ax2.set_xlim(c[1] - r, c[1] + r); ax2.set_ylim(min(lo[2], 0) - 0.05, 2 * r + min(lo[2], 0)); ax2.set_aspect('equal')
    ax2.axhline(0, color='#bbbbbb', lw=0.8); ax2.set_xlabel('Y (forward)'); ax2.set_ylabel('Z (up)'); ax2.tick_params(labelsize=6)
    ax2.set_title('side view', fontsize=8)
    if trace is not None:
        ax.plot(trace[:, 0], trace[:, 1], np.zeros(len(trace)), color='#999999', lw=1.0, ls='--')
        ax2.plot(trace[:, 1], trace[:, 2], color='#999999', lw=0.8, ls='--')
    L3 = [ax.plot([], [], [], color=cc, lw=2.0)[0] for cc in cols]
    L2 = [ax2.plot([], [], color=cc, lw=1.6)[0] for cc in cols]
    J3 = ax.plot([], [], [], 'o', color='#111111', ms=2.0)[0]
    fig.text(0.01, 0.97, '\n'.join(textwrap.wrap(title, 120)[:2]), fontsize=8, va='top')
    ft = fig.text(0.01, 0.015, '', fontsize=7.5, va='bottom')
    for t in range(T):
        X = P[t]
        for (j, p), l3, l2 in zip(bones, L3, L2):
            l3.set_data_3d([X[j, 0], X[p, 0]], [X[j, 1], X[p, 1]], [X[j, 2], X[p, 2]])
            l2.set_data([X[j, 1], X[p, 1]], [X[j, 2], X[p, 2]])
        J3.set_data_3d(X[:, 0], X[:, 1], X[:, 2])
        ft.set_text(f'frame {t + 1}/{T}   t = {t / fps:.2f} s   {fps:g} fps   {note}')
        fig.canvas.draw()
        yield np.asarray(fig.canvas.buffer_rgba())[..., :3].copy()
    plt.close(fig)


def _transfer_frames(S, sp, sn, A, tp, tn, P, fps, title, size, labels, dpi=100):
    """Three 3D panels with one camera: source motion | target pose (input, static) | transferred motion. Each character has its
    own axis limits (sizes differ), fixed over the clip; the floor grid is at z = 0."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    T = P.shape[0]
    fig = plt.figure(figsize=(3 * size / dpi, size / dpi), dpi=dpi)
    panels = []
    for i, (X, par, names, lab) in enumerate(((S, sp, sn, labels[0]), (A[None], tp, tn, labels[1]), (P, tp, tn, labels[2]))):
        ax = fig.add_axes([i / 3.0, 0.07, 1 / 3.0, 0.74], projection='3d')
        pts = X.reshape(-1, 3); lo, hi = pts.min(0), pts.max(0); lo[2] = min(lo[2], 0.0)
        c = (lo + hi) / 2; r = max(float((hi - lo).max()) / 2 * 1.1, 0.3)
        ax.set_xlim(c[0] - r, c[0] + r); ax.set_ylim(c[1] - r, c[1] + r); ax.set_zlim(min(lo[2], 0), 2 * r + min(lo[2], 0))
        ax.set_box_aspect((1, 1, 1)); ax.view_init(elev=15, azim=40)
        ax.set_xticks([]); ax.set_yticks([]); ax.set_zticks([])
        for v in np.linspace(-r, r, 5):
            ax.plot([c[0] + v] * 2, [c[1] - r, c[1] + r], [0, 0], color='#cccccc', lw=0.6)
            ax.plot([c[0] - r, c[0] + r], [c[1] + v] * 2, [0, 0], color='#cccccc', lw=0.6)
        bones = [(j, int(p)) for j, p in enumerate(par) if p >= 0]
        L = [ax.plot([], [], [], color=_COL[_side(names[j])], lw=2.0)[0] for j, _ in bones]
        Jd = ax.plot([], [], [], 'o', color='#111111', ms=1.8)[0]
        ax.set_title(lab, fontsize=8)
        panels.append((X, bones, L, Jd))
    fig.text(0.01, 0.985, '\n'.join(textwrap.wrap(title, 160)[:2]), fontsize=8, va='top')
    ft = fig.text(0.01, 0.015, '', fontsize=7.5, va='bottom')
    for t in range(T):
        for X, bones, L, Jd in panels:
            Y = X[min(t, len(X) - 1)]
            for (j, p), l in zip(bones, L):
                l.set_data_3d([Y[j, 0], Y[p, 0]], [Y[j, 1], Y[p, 1]], [Y[j, 2], Y[p, 2]])
            Jd.set_data_3d(Y[:, 0], Y[:, 1], Y[:, 2])
        ft.set_text(f'frame {t + 1}/{T}   t = {t / fps:.2f} s   {fps:g} fps   output: S1 decoder prediction on the target skeleton (root-free)')
        fig.canvas.draw()
        yield np.asarray(fig.canvas.buffer_rgba())[..., :3].copy()
    plt.close(fig)


def _write(frames, out_path, fps, T, poster):
    ext = os.path.splitext(out_path)[1].lower()
    n = 0
    mid = None
    if ext == '.mp4':
        try:
            import imageio_ffmpeg
        except ImportError as e:
            raise ImportError('MP4 previews need imageio-ffmpeg: pip install "samor[preview]" (or write a .gif)') from e
        w = None
        for f in frames:
            if w is None:
                w = imageio_ffmpeg.write_frames(out_path, (f.shape[1], f.shape[0]), fps=fps, codec='libx264', pix_fmt_in='rgb24',
                                                pix_fmt_out='yuv420p', macro_block_size=16, quality=7, ffmpeg_log_level='error',
                                                output_params=['-movflags', '+faststart'])
                w.send(None)
            w.send(np.ascontiguousarray(f).tobytes())
            if n == T // 2:
                mid = f
            n += 1
        w.close()
    elif ext == '.gif':
        from PIL import Image
        imgs = []
        for f in frames:
            imgs.append(Image.fromarray(f).quantize(colors=64, method=Image.Quantize.MEDIANCUT))
            if n == T // 2:
                mid = f
            n += 1
        # GIF delays are whole centiseconds: alternate them so that frame k starts at round(k / fps) (no drift)
        ts = [int(round(100.0 * k / fps)) for k in range(n + 1)]
        imgs[0].save(out_path, save_all=True, append_images=imgs[1:], loop=0, duration=[10 * (b - a) for a, b in zip(ts, ts[1:])],
                     disposal=1)
    else:
        raise ValueError(f'{out_path}: write .mp4 or .gif')
    if poster and mid is not None:
        from PIL import Image
        Image.fromarray(mid).save(poster)
    return n


def render_transfer(npz_path, out_path, fps=None, size=432, title=None, poster=None, labels=None):
    """Preview of a transfer result written by ``samor.transfer.save``: source | target pose | result. -> info dict."""
    r = load(npz_path)
    meta = r['meta'] or {}
    fps = fps or meta.get('fps')
    if not fps:
        raise ValueError(f'{npz_path}: this transfer result records no frame rate (the source clip\'s); pass fps / --fps')
    fps = float(fps)
    P = r['positions'].astype(np.float64)
    labels = labels or ('source motion (input)', 'target skeleton: given pose (input)', 'transferred (S1 decoder output)')
    title = title or f"transfer  {meta.get('checkpoint', {}).get('file', '')}  ({P.shape[0]} frames)"
    out_path = os.path.abspath(out_path)
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    frames = _transfer_frames(r['source_positions'].astype(np.float64), r['source_parents'], [str(n) for n in r['source_names']],
                              r['target_anchor'].astype(np.float64), r['parents'], [str(n) for n in r['joint_names']], P, fps, title, size, labels)
    n = _write(frames, out_path, fps, P.shape[0], poster)
    return dict(path=out_path, frames=n, fps=fps, seconds=n / fps, family='transfer', **probe(out_path))


def render(npz_path, out_path, fps=None, size=None, title=None, poster=None):
    """Render ``npz_path`` (written by ``samor.results.save`` or ``samor.transfer.save``) to ``out_path`` (.mp4 or .gif). -> info dict.
    size: panel height in pixels (default 480 for generation results, 432 per panel for transfer results)."""
    r = load(npz_path)
    if 'source_positions' in r:
        return render_transfer(npz_path, out_path, fps=fps, size=size or 432, title=title, poster=poster)
    size = size or 480
    meta = r['meta'] or {}
    rest = 'world' in r
    P = (r['world'] if rest else r['positions']).astype(np.float64)
    fps = fps or meta.get('fps')
    if not fps:
        raise ValueError(f"{npz_path}: this result records no frame rate (config {meta.get('config')!r}); pass fps / --fps")
    fps = float(fps)
    names = [str(n) for n in r['joint_names']]
    trace = r['root_path'][:, :3].copy() if rest else None
    if trace is not None:
        trace[:, 2] = 0.0
    note = 'rest family: root path generated (dashed)' if rest else 'first-frame family: root-free output, no trajectory drawn'
    title = title or f"{meta.get('config', '?')}  seed {meta.get('seed', '?')}:  \"{meta.get('text', '')}\""
    out_path = os.path.abspath(out_path)
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    frames = _frames(P, r['parents'], names, fps, title, note, size, trace)
    n = _write(frames, out_path, fps, P.shape[0], poster)
    return dict(path=out_path, frames=n, fps=fps, seconds=n / fps, family='rest' if rest else 'firstframe', **probe(out_path))


def probe(path):
    """Read a written preview back: -> dict(probe_frames, probe_seconds)."""
    ext = os.path.splitext(path)[1].lower()
    if ext == '.mp4':
        import imageio_ffmpeg
        nf, secs = imageio_ffmpeg.count_frames_and_secs(path)
        return dict(probe_frames=int(nf), probe_seconds=float(secs))
    from PIL import Image
    with Image.open(path) as im:
        n, ms = 0, 0
        try:
            while True:
                ms += im.info.get('duration', 0); n += 1
                im.seek(im.tell() + 1)
        except EOFError:
            pass
    return dict(probe_frames=n, probe_seconds=ms / 1000.0)
