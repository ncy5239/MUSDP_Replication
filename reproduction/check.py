"""Bounded replay against two distinct archives. Never writes into result/."""
import csv
import json
import math
import os
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

for key in ('OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'OMP_NUM_THREADS', 'BLIS_NUM_THREADS'):
    os.environ[key] = '1'
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'experiments'))
import demo_MUSDP as demo
from demo_all_methods import run_all_methods

sample = ['activemq-5.0.0', 'jruby-1.1']
labels = ['label1', 'label2']
here = Path(__file__).resolve().parent
out = ROOT / 'build' / 'verification'
out.mkdir(parents=True, exist_ok=True)
with (here / 'original_musdp_results.csv').open() as f:
    reader = csv.DictReader(f)
    metrics = reader.fieldnames[3:]
    reference = {(r['release'], r['labeling'], int(r['round'])): r for r in reader}
with (ROOT / 'result/all_methods/rounds.jsonl').open() as f:
    group = {(r['dataset'], r['method'], r['seed']): r for r in map(json.loads, f)
             if r['dataset'] in sample and r['method'].startswith('MUSDP_')}

checks = []


def compare(source, release, label, seed, actual, expected):
    for metric, value in actual.items():
        target = float(expected[metric])
        delta = abs(value - target)
        checks.append([source, release, label, seed, metric, target, value, delta,
                       math.isclose(value, target, abs_tol=1e-10, rel_tol=0)])


with TemporaryDirectory() as tmp:
    for release in sample:
        data = demo.pd.read_csv(ROOT / 'data' / (release + '.csv'))
        views = [demo.AutoSpearman(data.iloc[:, i:j]) for i, j in [(0,54),(54,59),(59,65)]]
        for seed in range(2):
            demo.np.random.seed(seed)
            demo.run_(views + [data.iloc[:, -1]], data['CountLineCode'], 2, 1,
                      tmp + os.sep, release, 'MUSDP', seed)
        for label in labels:
            with (Path(tmp) / ('MUSDP_' + label) / (release + '.csv')).open() as f:
                rows = list(csv.reader(f))
            if len(rows) != 2:
                raise ValueError('Unexpected demo output length')
            for seed, row in enumerate(rows):
                compare('original', release, label, seed, dict(zip(metrics, map(float, row), strict=True)),
                        reference[release, label, seed])
    dest = Path(tmp) / 'group'
    run_all_methods(save_path=dest, Reps=2, datasets=sample, methods=['MUSDP_' + l for l in labels])
    with (dest / 'rounds.jsonl').open() as f:
        for row in map(json.loads, f):
            key = row['dataset'], row['method'], row['seed']
            compare('group', *key, {m: row[m] for m in ['AUC','G_mean','Popt','Recall20']}, group[key])

with (out / 'checks.csv').open('w', newline='') as f:
    writer = csv.writer(f, lineterminator='\n')
    writer.writerow('archive release method seed metric expected observed absolute_error match'.split())
    writer.writerows(checks)
for source in ['original', 'group']:
    rows = [r for r in checks if r[0] == source]
    print(source, sum(r[-1] for r in rows), '/', len(rows), 'matched')
if len({tuple(r[:5]) for r in checks}) != 136 or len(checks) != 136 or not all(r[-1] for r in checks):
    sys.exit('Missing or different results. See build/verification/checks.csv')
