"""Execute the NumPy examples as written in the two DINO learning posts.

The pretrained PyTorch example is syntax-checked only: no weight download,
environment modification or claim to have reproduced model benchmarks.
"""
from pathlib import Path
import ast
import re
import sys

sys.stdout.reconfigure(encoding='utf-8')
ROOT = Path(__file__).resolve().parents[1]
executed = syntax_only = 0
for slug in ('dino', 'dinov2'):
    path = ROOT / f'_posts/2026-10-25-{slug}.md'
    blocks = re.findall(r'^```python\n(.*?)^```', path.read_text(encoding='utf-8'), re.M | re.S)
    assert len(blocks) == (1 if slug == 'dino' else 2), f'{slug}: unexpected examples'
    for index, source in enumerate(blocks, 1):
        ast.parse(source)
        if 'import torch' in source:
            syntax_only += 1
            print(f'{slug} block {index}: syntax checked; pretrained inference not run')
            continue
        scope = {}
        exec(compile(source, f'{path.name}:python-{index}', 'exec'), scope)
        if slug == 'dino':
            assert abs(scope['loss'](scope['z']) - 0.9738271463645113) < 1e-12
        else:
            np = scope['np']
            assert np.max(np.abs(scope['q3'].mean(axis=0)-0.25)) > 1e-8
            assert np.allclose(scope['uv_original'], [60.54054054, 71.35135135])
        executed += 1
        print(f'{slug} block {index}: all numerical checks passed')
assert (executed, syntax_only) == (2, 1)
print('PASS: 2 executable numerical examples; 1 inference example syntax-only.')
