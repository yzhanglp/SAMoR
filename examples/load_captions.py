"""Read the SAMoR Objaverse-XL caption file (dataset/samor_oxl_captions_v1.jsonl).

    python examples/load_captions.py dataset/samor_oxl_captions_v1.jsonl [--check dataset/CHECKSUMS.json]

Each line: {"oxl_sha256": "<64 hex>", "captions": ["...", ...]}. The id is the Objaverse-XL ``sha256`` of the source file;
use it to obtain the object from Objaverse-XL under that object's own licence. No motion, mesh or other data is included.
"""
import argparse
import hashlib
import json
import re


def load(path):
    rows = {}
    with open(path, encoding='utf-8') as f:
        for line in f:
            r = json.loads(line)
            assert set(r) == {'oxl_sha256', 'captions'}, r.keys()
            assert re.fullmatch(r'[0-9a-f]{64}', r['oxl_sha256'])
            assert r['oxl_sha256'] not in rows
            rows[r['oxl_sha256']] = r['captions']
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('path')
    ap.add_argument('--check', default=None, help='CHECKSUMS.json next to the file')
    a = ap.parse_args()
    if a.check:
        want = json.load(open(a.check))
        got = hashlib.sha256(open(a.path, 'rb').read()).hexdigest()
        print('sha256', 'ok' if got == want['sha256'] else f'MISMATCH ({got})')
    rows = load(a.path)
    n = sum(len(v) for v in rows.values())
    sid = next(iter(rows))
    print(f'{len(rows)} Objaverse-XL objects, {n} captions; e.g. {sid}: {rows[sid][:2]}')


if __name__ == '__main__':
    main()
