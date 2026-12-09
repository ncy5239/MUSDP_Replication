"""Build report exhibits from saved observations only. Python 3.12, no packages."""
import csv
import hashlib
import math
import json
from collections import defaultdict
from pathlib import Path
from statistics import median, fmean
from xml.sax.saxutils import escape

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent



def build_report(inputs, OUT, archived=True, reps=100):
    OUT.mkdir(parents=True, exist_ok=True)
    SOURCE = (HERE if archived else inputs) / 'original_musdp_results.csv'
    if archived and hashlib.sha256(SOURCE.read_bytes()).hexdigest() != 'faf5ee1e3adc7239ed59708f584113b4e595c496c80e436bd9ee504ebdb8d825':
        raise ValueError('The original CSV differs from the submission snapshot')
    labels = ['label1', 'label2']
    main = ['AUC', 'G_mean', 'Popt', 'recall_effort']
    titles = ['AUC', 'G-mean', 'Popt', 'Recall@20% LOC']
    releases = sorted(p.stem for p in (ROOT / 'data').glob('*.csv'))


    def save(name, header, rows):
        with (OUT / (name + '.csv')).open('w', newline='', encoding='utf-8') as f:
            writer = csv.writer(f, lineterminator='\n')
            writer.writerow(header)
            writer.writerows(rows)


    def aggregate(path, keys, columns=None):
        groups = defaultdict(dict)
        with path.open(encoding='utf-8-sig', newline='') as f:
            reader = csv.DictReader(f)
            columns = columns or reader.fieldnames[3:]
            for row in reader:
                key = tuple(row[k] for k in keys)
                seed = int(row['round'])
                values = [float(row[m]) for m in columns]
                if seed in groups[key] or not all(map(math.isfinite, values)):
                    raise ValueError((key, seed))
                groups[key][seed] = values
        for key, rows in groups.items():
            if set(rows) != set(range(reps)):
                raise ValueError(('Incomplete rounds', key))
        return columns, {k: dict(zip(columns, map(median, zip(*v.values())))) for k, v in groups.items()}


    metrics, scores = aggregate(SOURCE, ['release', 'labeling'])
    if not archived:
        releases = sorted({r for r,l in scores})
    paired = [r for r in releases if (r, 'label2') in scores]
    expected = (28,20,48) if archived else ((1,1,2) if reps==1 else (28,28,56))
    if (len(releases),len(paired),len(scores)) != expected:
        raise ValueError('Unexpected coverage')
    save('coverage', ['release', *labels], ([r, *[reps if (r,l) in scores else 0 for l in labels]] for r in releases))
    save('release_medians', ['release','labeling',*metrics],
         ([r,l,*scores.get((r,l),{}).values()] if (r,l) in scores else [r,l,*['']*len(metrics)]
          for r in releases for l in labels))
    save('summary', ['scope','labeling','releases',*metrics],
         ([scope,l,len(rs),*[median(scores[r,l][m] for r in rs) for m in metrics]]
          for scope,l,rs in [('all','label1',releases),('paired','label1',paired),('paired','label2',paired)]))
    diffs = [[scores[r,'label2'][m] - scores[r,'label1'][m] for m in main] for r in paired]
    save('paired_differences', ['release',*main], ([r,*d] for r,d in zip(paired,diffs)))
    save('paired_summary', ['metric','median_delta','label2_higher','tie','label1_higher'],
         ([m,median(ds),sum(d>1e-10 for d in ds),sum(abs(d)<=1e-10 for d in ds),sum(d< -1e-10 for d in ds)]
          for m,ds in zip(main,zip(*diffs))))
    secondary = ['AUC','G_mean','Popt','Recall20']
    _, aeeem = aggregate(inputs/'aeeem_raw_results.csv', ['system','method'],secondary)
    save('aeeem_medians',['system','method',*secondary],([*k,*v.values()] for k,v in sorted(aeeem.items())))


    def plot(delta=False):
        rows = paired if delta else releases
        height = 145 + 26*len(rows)
        title = 'Paired differences by release' if delta else 'MUSDP performance by release'
        svg = [f'<svg xmlns="http://www.w3.org/2000/svg" width="1140" height="{height}" font-family="Arial,sans-serif" font-size="13" fill="#172e46">',
               '<rect width="100%" height="100%" fill="white"/>']
        def label(x,y,s,size=13,color='#172e46',anchor='start'):
            svg.append(f'<text x="{x}" y="{y}" font-size="{size}" text-anchor="{anchor}" fill="{color}">{escape(s)}</text>')
        label(18,32,title,23)
        colors = ['#1263a3','#b3460c']
        if delta:
            label(18,57,'Label 2 minus label 1   /   Left of zero favors label 1. Right of zero favors label 2.')
        else:
            label(18,57,'●  Label 1',15,colors[0])
            label(115,57,'■  Label 2',15,colors[1])
            label(226,57,f'Rounds per mark: {reps}. A missing square indicates unavailable results.')
        for i,r in enumerate(rows):
            y = 126 + i*26
            if i%2 == 0:
                svg.append(f'<rect x="10" y="{y-13}" width="1120" height="26" fill="#f0f5f8"/>')
            label(18,y+4,r)
        for j,m in enumerate(main):
            x = 232 + j*225
            label(x+95,84,titles[j],15,anchor='middle')
            for t in range(3):
                xx = x+t*95
                label(xx,104,str(t-1 if delta else t/2),12,anchor='middle')
                svg.append(f'<path d="M{xx} 112 V{height-31}" stroke="#b1bfca"/>')
            for i,r in enumerate(rows):
                y = 126+i*26
                if delta:
                    d = diffs[i][j]
                    c = colors[int(d>0)] if abs(d)>1e-10 else '#63717c'
                    svg.append(f'<path d="M{x+95} {y} h{95*d}" stroke="{c}" stroke-width="4"/><circle cx="{x+95+95*d}" cy="{y}" r="3" fill="{c}"/>')
                else:
                    for n,l in enumerate(labels):
                        if (r,l) in scores:
                            xx = x+190*scores[r,l][m]
                            svg.append(f'<rect x="{xx-4}" y="{y-9+10*n}" width="8" height="8" rx="{4 if n==0 else 0}" fill="{colors[n]}"/>')
        svg.append('</svg>')
        name = 'differences.svg' if delta else 'performance.svg'
        (OUT/name).write_bytes('\n'.join(svg).encode())


    plot()
    plot(True)
    print('Validated',len(scores)*reps,'original observations and',len(aeeem)*reps,'AEEEM observations. Outputs:',OUT)

    # Validate the separate group archive against its four published matrices.
    base = inputs / 'all_methods'
    groups = defaultdict(dict)
    with (base / 'rounds.jsonl').open() as f:
        for row in map(json.loads, f):
            key = row['dataset'], row['method']
            if row['seed'] in groups[key]:
                raise ValueError(('Duplicate group seed', key))
            groups[key][row['seed']] = row
    for metric in secondary:
        with (base / (metric+'.csv')).open(encoding='utf-8-sig') as f:
            reader = csv.DictReader(f)
            methods = reader.fieldnames[1:]
            matrix = []
            for row in reader:
                values = []
                for method in methods:
                    group = groups[row['Dataset'],method]
                    value = median(r[metric] for r in group.values()) if len(group)==reps else ''
                    if value == '':
                        if row[method]:
                            raise ValueError(('Unexpected estimate', method, row['Dataset']))
                    elif not math.isclose(value,float(row[method]),abs_tol=1e-10,rel_tol=0):
                        raise ValueError((metric,method,row['Dataset']))
                    values.append(value)
                matrix.append([row['Dataset'],*values])
            save('group_'+metric,reader.fieldnames,matrix)
    print('Verified four group matrices against saved rounds.')

    # The historical importance study averaged round statistics. The newer
    # compare_importance utility summarizes medians and answers a different question.
    if not archived:
        return
    study = ROOT / 'result/MUSDP_importance_comparison_10/comparison_report'
    with (study / 'round_stability.csv').open() as f:
        rounds = defaultdict(list)
        for row in csv.DictReader(f):
            rounds[row['dataset'],row['labeling']].append(row)
    with (study / 'dataset_stability.csv').open() as f:
        reader = csv.DictReader(f)
        fields = reader.fieldnames[2:]
        rebuilt = []
        for row in reader:
            key = row['dataset'],row['labeling']
            sample = rounds.pop(key)
            if sorted(int(r['round']) for r in sample) != list(range(10)):
                raise ValueError(key)
            values = [fmean(float(r[k]) for r in sample if r[k]) for k in fields]
            for k,v in zip(fields,values):
                if not math.isclose(v,float(row[k]),abs_tol=1e-10,rel_tol=0):
                    raise ValueError((key,k,v,row[k]))
            rebuilt.append([*key,*values])
        if rounds:
            raise ValueError('Missing historical stability rows')
        save('importance_stability',reader.fieldnames,rebuilt)
    print('Verified historical importance means:',len(rebuilt),'rows')


if __name__ == '__main__':
    build_report(ROOT/'result', ROOT/'build/archive')
