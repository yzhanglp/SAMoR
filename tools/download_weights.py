"""Download a selected SAMoR checkpoint set from Hugging Face and verify SHA-256."""
import argparse
import hashlib
import json
from pathlib import Path

from huggingface_hub import snapshot_download


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--bundle', choices=['default', 'rest', 'firstframe', 'transfer', 'all'], default='default')
    parser.add_argument('--variant', choices=['s42', 's43'], default='s42')
    parser.add_argument('--out', default='weights')
    parser.add_argument('--revision', default='main', help='Hugging Face commit SHA or branch')
    args = parser.parse_args()
    manifest = json.loads((Path(__file__).resolve().parents[1] / 'WEIGHTS_MANIFEST.json').read_text())
    weights = list(manifest['weights'].values())
    if args.bundle == 'all':
        names = {w['filename'] for w in weights}
    elif args.bundle == 'transfer':
        names = set(manifest['file_sets']['transfer'])
    else:
        families = ['rest', 'firstframe'] if args.bundle == 'default' else [args.bundle]
        names = {name for family in families for name in manifest['file_sets'][family]
                 if '_s43_' not in name}
        if args.variant == 's43':
            names = {name.replace('_maskT_s42_', '_maskT_s43_').replace('_NEW_s42_', '_NEW_s43_')
                     for name in names}
        if args.bundle == 'default':
            names.update(manifest['file_sets']['transfer'])
    expected = {w['filename']: w for w in weights if w['filename'] in names}
    if len(expected) != len(names):
        raise ValueError('Requested checkpoint is not in WEIGHTS_MANIFEST.json')
    print(f'Downloading {len(names)} files ({sum(w["bytes"] for w in expected.values()) / 1e9:.2f} GB)', flush=True)
    snapshot_download('yzhanglp/SAMoR', revision=args.revision, allow_patterns=sorted(names), local_dir=args.out)
    for name, entry in sorted(expected.items()):
        path = Path(args.out) / name
        digest = hashlib.sha256()
        with path.open('rb') as stream:
            for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b''):
                digest.update(chunk)
        if path.stat().st_size != entry['bytes'] or digest.hexdigest() != entry['sha256']:
            raise ValueError(f'Checkpoint checksum mismatch: {name}')
        print(f'OK {name}')
    print(f'Use SAMOR_WEIGHTS_DIR={Path(args.out).resolve()}')


if __name__ == '__main__':
    main()
