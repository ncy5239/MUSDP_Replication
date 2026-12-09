"""Raw-data stages for the smoke and full pipelines."""
import csv
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def fit(out, small):
    from experiments import demo_MUSDP as original
    from experiments.demo_all_methods import run_all_methods, METHODS
    from experiments.demo_MUSDP_importance_comparison import MEASURES
    from experiments import run_aeeem as views
    from aeeem.comparison import run_comparison as baselines
    from aeeem.comparison.summarize import load_musdp
    from aeeem.loader import SYSTEMS, DATA_DIR
    import pandas as pd

    reps = 1 if small else 100
    systems = ['EQ'] if small else list(SYSTEMS)
    releases = ['jruby-1.1'] if small else sorted(p.stem for p in (ROOT/'data').glob('*.csv'))
    out.mkdir(parents=True, exist_ok=False)
    print('1/4  Original MUSDP', flush=True)
    with (out/'original_musdp_results.csv').open('w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['labeling', 'release', 'round', *MEASURES])
        for release in releases:
            frame = pd.read_csv(ROOT/'data'/(release+'.csv'))
            data = [original.AutoSpearman(frame.iloc[:, i:j]) for i,j in [(0,54),(54,59),(59,65)]]
            for seed in range(reps):
                original.np.random.seed(seed)
                original.run_(data+[frame.iloc[:,-1]], frame['CountLineCode'], 2, 1,
                              str(out)+os.sep, release, 'MUSDP', seed)
            for label in ['label1','label2']:
                with (out/('MUSDP_'+label)/(release+'.csv')).open() as saved:
                    for seed, row in enumerate(csv.reader(saved)):
                        writer.writerow([label,release,seed,*row])
    print('2/4  Original benchmark comparison', flush=True)
    methods = ['ManualDown','SC','MUSDP_label1','MUSDP_label2'] if small else list(METHODS)
    run_all_methods(save_path=out/'all_methods', Reps=reps, datasets=releases, methods=methods)
    if (out/'all_methods/failures.jsonl').stat().st_size:
        raise RuntimeError('Check all_methods/failures.jsonl')
    print('3/4  Paired feature importance', flush=True)
    subprocess.run([sys.executable, str(ROOT/'experiments/demo_MUSDP_importance_comparison.py'),
                    '--datasets',*releases,'--reps','1' if small else '10',
                    '--permutation-repeats','1' if small else '5','--output',str(out/'importance')],
                   cwd=ROOT, check=True)
    if len(pd.read_csv(out/'importance/skipped_rounds.csv')):
        raise RuntimeError('Check importance/skipped_rounds.csv')
    print('4/4  AEEEM baselines and all 12 view configurations', flush=True)
    methods = ['SC','ManualDown','ManualUp','Churn','ChurnSet','CLA'] if small else baselines.METHODS
    rows, variants = [], []
    for system in systems:
        views.init_worker({system: views.load(system, DATA_DIR)})
        for seed in range(reps):
            values, failures = baselines.run_round((system,seed,seed,methods))
            if failures:
                raise RuntimeError(failures)
            rows.extend(values)
            for cfg in views.CONFIGS:
                record = views.one_run((system,cfg,seed))
                if record['skipped']:
                    raise RuntimeError(record)
                variants.append(record)
        pd.DataFrame(variants).to_csv(out/'views.csv',index=False)
        pd.DataFrame(rows).to_csv(out/'baselines.csv',index=False)
    merged = pd.concat([pd.DataFrame(rows), load_musdp(out/'views.csv')], ignore_index=True)
    merged['n_defective'] = merged.groupby(['system','round'])['n_defective'].transform('max')
    merged.to_csv(out/'aeeem_raw_results.csv', index=False)
