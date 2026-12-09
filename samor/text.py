"""Text and joint-name encoders (lazy optional dependencies: ``open_clip``, ``clip``).

Text (both generators): open_clip ViT-L-14 (laion2b_s32b_b82k) pooled feature, L2-normalised, computed on CPU in batches of 64
(the recipe of the training caption embeddings; the config's ``text`` block selects it).
Joint names: OpenAI CLIP ViT-B/32 text features of ``clean_joint_name(name)``, L2-normalised.

Pretrained encoder files are downloaded on first use. Set ``SAMOR_ENCODER_CACHE=<dir>`` to choose where: open_clip weights go
to ``<dir>/open_clip`` (Hugging Face hub layout) and the OpenAI CLIP file to ``<dir>/clip/ViT-B-32.pt``. Without it the
libraries' own defaults are used (the Hugging Face cache and ``~/.cache/clip``). With it, ``HF_HOME`` defaults to
``<dir>/huggingface`` too, so the hub's auxiliary files stay there.

Manual download (any downloader, e.g. for a slow or offline network): put the two files of ``ENCODER_FILES`` at
``<dir>/open_clip/open_clip_pytorch_model.bin`` and ``<dir>/clip/ViT-B-32.pt``. The open_clip file is then loaded directly after a
SHA-256 check, and CLIP checks its own file's SHA-256 before using it, so no network access is needed.
"""
from __future__ import annotations

import os

import numpy as np

from .data.names import canonicalize_joint_name, clean_joint_name

_CACHE = {}
ENV_CACHE = 'SAMOR_ENCODER_CACHE'
LOADED = {}   # what was actually loaded (recorded in result metadata)
# Pretrained files (for a manual download: put them at <SAMOR_ENCODER_CACHE>/open_clip/<file> and <SAMOR_ENCODER_CACHE>/clip/<file>)
ENCODER_FILES = {
    'open_clip': dict(model='ViT-L-14', pretrained='laion2b_s32b_b82k', file='open_clip_pytorch_model.bin', bytes=1710631365,
                      sha256='5ddb47339f44e4fd9cace3d3960d38af1b51a25857440cfae90afc44706d7e2b',
                      url='https://huggingface.co/laion/CLIP-ViT-L-14-laion2B-s32B-b82K/resolve/main/open_clip_pytorch_model.bin'),
    'clip': dict(model='ViT-B/32', file='ViT-B-32.pt', bytes=353976522,
                 sha256='40d365715913c9da98579312b702a82c18be219cc2a73407c4526f58eba950af',
                 url='https://openaipublic.azureedge.net/clip/models/40d365715913c9da98579312b702a82c18be219cc2a73407c4526f58eba950af/ViT-B-32.pt'),
}


def _sha256(path):
    import hashlib
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for b in iter(lambda: f.read(1 << 22), b''):
            h.update(b)
    return h.hexdigest()


def encoder_cache_dir():
    """-> absolute ``SAMOR_ENCODER_CACHE`` or None (library defaults)."""
    d = os.environ.get(ENV_CACHE)
    return os.path.abspath(os.path.expanduser(d)) if d else None


def _sub(name):
    d = encoder_cache_dir()
    if d is None:
        return None
    p = os.path.join(d, name)
    os.makedirs(p, exist_ok=True)
    return p


def _open_clip(model, pretrained):
    key = ('open_clip', model, pretrained)
    if key not in _CACHE:
        cache = _sub('open_clip')
        spec = ENCODER_FILES['open_clip']
        manual = os.path.join(cache, spec['file']) if cache else None
        if manual and os.path.isfile(manual) and (model, pretrained) == (spec['model'], spec['pretrained']):
            got = _sha256(manual)
            if got != spec['sha256']:
                raise ValueError(f"{manual}: sha256 {got} is not the {model} {pretrained} file ({spec['sha256']}); download it again from {spec['url']}")
        else:
            manual = None
        if cache is not None:
            # the Hugging Face hub also writes auxiliary files (xet logs / chunk cache) under HF_HOME, by default ~/.cache:
            # keep them inside SAMOR_ENCODER_CACHE unless the user set HF_HOME (read when huggingface_hub is first imported)
            os.environ.setdefault('HF_HOME', _sub('huggingface'))
        try:
            import open_clip
        except ImportError as e:   # pragma: no cover
            raise ImportError('text encoding needs open_clip_torch (pip install open_clip_torch)') from e
        m, _, _ = open_clip.create_model_and_transforms(model, pretrained=manual or pretrained, cache_dir=cache)
        m.eval()
        _CACHE[key] = (m, open_clip.get_tokenizer(model))
        LOADED['text'] = dict(library='open_clip', version=getattr(open_clip, '__version__', None), model=model, pretrained=pretrained,
                              source=f'file {manual} (sha256 checked)' if manual else 'Hugging Face hub (download or hub cache)',
                              cache_dir=cache or 'library default (Hugging Face cache)')
    return _CACHE[key]


class TextEncoder:
    """encode(list_of_str) -> torch.FloatTensor (B, 768) on ``out_device``."""

    def __init__(self, spec: dict, model_device='cpu'):
        self.spec = dict(spec)
        self.normalize = bool(spec['l2_normalize'])
        self.run_device = model_device if spec.get('device', 'cpu') == 'model' else spec.get('device', 'cpu')

    def __call__(self, texts, out_device=None):
        import torch
        m, tok = _open_clip(self.spec['model'], self.spec['pretrained'])
        m = m.to(self.run_device)
        if isinstance(texts, str):
            texts = [texts]
        bs = int(self.spec.get('batch', len(texts)) or len(texts))
        out = []
        with torch.no_grad():
            for s in range(0, len(texts), bs):
                e = m.encode_text(tok(list(texts[s:s + bs])).to(self.run_device)).float()
                if self.normalize:
                    e = e / e.norm(dim=-1, keepdim=True)
                out.append(e)
        e = torch.cat(out, 0)
        if self.normalize and str(self.run_device) == 'cpu':
            # identical to the research recipe: normalise in torch, round-trip through float32 numpy
            e = torch.from_numpy(e.numpy().astype(np.float32))
        return e.to(out_device or self.run_device)


def _clip_b32(device):
    key = ('clip', 'ViT-B/32', str(device))
    if key not in _CACHE:
        try:
            import clip
        except ImportError as e:   # pragma: no cover
            raise ImportError('joint-name encoding needs OpenAI CLIP: pip install '
                              'https://github.com/openai/CLIP/archive/dcba3cb2e2827b402d2701e7e1c7d9fed8a20ef1.zip') from e
        root = _sub('clip')
        m, _ = clip.load('ViT-B/32', device=device, download_root=root)
        m.eval()
        _CACHE[key] = (m, clip)
        LOADED['names'] = dict(library='openai clip', model='ViT-B/32',
                               file=os.path.join(root or os.path.expanduser('~/.cache/clip'), 'ViT-B-32.pt'))
    return _CACHE[key]


class NameEncoder:
    """encode(joint_names) -> (name_embs (J, 512) float32 numpy, name_known (J,) bool numpy)."""

    def __init__(self, spec: dict, model_device='cpu'):
        self.spec = dict(spec)
        self.device = model_device if spec.get('device', 'cpu') == 'model' else spec.get('device', 'cpu')

    def __call__(self, names):
        import torch
        m, clip = _clip_b32(self.device)
        fb = self.spec.get('empty_fallback', 'joint')
        cleaned = [clean_joint_name(str(n)) or fb for n in names]
        if self.spec.get('name_known') == 'all real joints':
            known = np.ones(len(names), dtype=bool)
        else:
            known = np.array([canonicalize_joint_name(str(n))[0] != '[UNK]' for n in names], dtype=bool)
        toks = clip.tokenize(cleaned, truncate=bool(self.spec.get('truncate', False))).to(self.device)
        with torch.no_grad():
            f = m.encode_text(toks).float()
            f = f / f.norm(dim=-1, keepdim=True)
        return f.cpu().numpy().astype(np.float32), known
