"""SAMoR: skeleton-agnostic text-to-motion generation and motion transfer.

Entry points:
    samor.load_generator('rest' | 'firstframe', device='cuda', variant=None, weights_dir=None)   # variant: 's42' (default) or 's43'
        -> samor.pipeline.Generator
    samor.list_configs()
    samor.results.save / samor.results.load      (one result: .npz arrays + .json metadata)
    samor.transfer.Transfer.load(device='cuda')  (motion transfer between skeletons with the transfer S1; no text, deterministic)
    samor --help                                 (command line; same as python -m samor)
Heavy optional dependencies (open_clip, clip) are imported lazily.
"""
__version__ = '0.1.0rc1'


def load_generator(*a, **k):
    from .pipeline import Generator
    return Generator.from_config(*a, **k)


def list_configs():
    from .config import list_configs as _l
    return _l()
