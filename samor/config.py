"""Generator configs (samor/configs/*.json, format ``samor_generator_config_v1``).

This release has two generators: ``rest`` = ``rest_new`` (rest-pose condition) and ``firstframe`` = ``firstframe_r33_expo``
(first-frame condition). ``samor list`` prints both with their MaskT options (training seeds ``s42`` default, ``s43``).
"""
import json
import os

_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'configs')
ALIASES = {'rest': 'rest_new', 'firstframe': 'firstframe_r33_expo'}
TIERS = ('main', 'optional', 'archival')


def list_configs():
    out = {}
    rows = []
    for f in sorted(os.listdir(_DIR)):
        if f.endswith('.json') and f != 'weights.json':
            c = load_config(f[:-5])
            rows.append(c)
    rows.sort(key=lambda c: (TIERS.index(c.get('tier', 'archival')), c['family'] != 'rest', c['name']))
    alias_of = {v: k for k, v in ALIASES.items()}
    for c in rows:
        out[c['name']] = dict(tier=c.get('tier'), title=c.get('title'), alias=alias_of.get(c['name']), family=c['family'],
                              variant=c['variant'], status=c['status'], maskT_options=sorted(c['weights']['maskT_options']),
                              maskT_default=c['weights'].get('maskT_default'))
    return out


def load_config(name_or_path):
    name_or_path = ALIASES.get(name_or_path, name_or_path)
    p = name_or_path if name_or_path.endswith('.json') and os.path.exists(name_or_path) else os.path.join(_DIR, f'{name_or_path}.json')
    if not os.path.isfile(p):
        known = [f"'{a}' (= {c})" for a, c in ALIASES.items()]
        known += [f[:-5] for f in sorted(os.listdir(_DIR)) if f.endswith('.json') and f != 'weights.json' and f[:-5] not in ALIASES.values()]
        raise ValueError(f"unknown generator config {name_or_path!r}; this release has {', '.join(known)}")
    with open(p) as f:
        c = json.load(f)
    if c.get('format') != 'samor_generator_config_v1':
        raise ValueError(f'{p}: not a samor_generator_config_v1 file')
    for k in ('family', 'variant', 'weights', 'slots', 'anchor', 'skeleton', 'text', 'names', 'sampler', 'decode'):
        if k not in c:
            raise ValueError(f'{p}: missing {k!r}')
    if c['family'] not in ('firstframe', 'rest'):
        raise ValueError(f'{p}: unknown family {c["family"]!r}')
    if c.get('tier', 'archival') not in TIERS:
        raise ValueError(f'{p}: unknown tier {c.get("tier")!r}')
    return c
