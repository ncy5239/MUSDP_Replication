"""Project-level analyses corresponding to the three presentation questions."""
import csv
from collections import defaultdict
from html import escape
from pathlib import Path
from itertools import product
from statistics import median, fmean

METRICS = ['G_mean', 'AUC', 'Popt', 'Recall20']
VIEWS = ['source', 'churn', 'entropy_src', 'entropy_chg', 'prev_defects']
CONFIGS = ['full5', 'concat'] + [p+v for p in ('only_', 'drop_') for v in VIEWS]


def read(path):
    with path.open(encoding='utf-8-sig', newline='') as f:
        yield from csv.DictReader(f)


def rank(values, x):
    return 1 + sum(v > x for v in values) + (values.count(x)-1)/2


def signed_test(deltas):
    """Exact two-sided Wilcoxon signed-rank test by sign enumeration, n <= 5."""
    sizes = [abs(d) for d in deltas if d]
    if not sizes:
        return 1.0
    ranks = [rank([-s for s in sizes], -abs(d)) for d in deltas if d]
    obs = abs(sum(r if d > 0 else -r for r,d in zip(ranks,filter(bool,deltas))))
    return sum(abs(sum(r*s for r,s in zip(ranks,signs))) >= obs
               for signs in product([-1,1],repeat=len(ranks))) / 2**len(ranks)


def summarize(inputs, out, mode):
    def table(name, columns, rows):
        with (out/(name+'.csv')).open('w',newline='',encoding='utf-8') as f:
            w = csv.writer(f,lineterminator='\n')
            w.writerow(columns)
            w.writerows(rows)

    archived = mode == 'archive'
    importance = inputs / ('MUSDP_importance_comparison_10' if archived else 'importance')
    features = defaultdict(list)
    for r in read(importance/'importance.csv'):
        features[r['labeling'],r['feature'],r['strategy']].append(float(r['importance'])*100)
    table('feature_effects',['label','feature','strategy','observations','mean_drop_pp'],
          ([*k,len(v),fmean(v)] for k,v in sorted(features.items())))
    summary = list(read(out/'summary.csv'))
    v2 = next(r for r in summary if r['labeling']=='label2')
    table('rq1',['metric','slide26_published','slide26_replication','computed_label2','releases'],
          ([m,p,s,v2['recall_effort' if m=='Recall20' else m],v2['releases']]
           for m,p,s in zip(METRICS,[.747,.750,.638,.398],[.747,.750,.636,.398])))
    scores = {(r['system'],r['method']):[float(r[m]) for m in METRICS]
              for r in read(out/'aeeem_medians.csv')}
    systems = sorted({s for s,m in scores})
    methods = sorted({m for s,m in scores})
    if systems != (['EQ'] if mode=='smoke' else ['EQ','JDT','LC','ML','PDE']):
        raise ValueError('Unexpected system coverage')
    rounds = defaultdict(dict)
    samples = {}
    for row in read(inputs/'aeeem_raw_results.csv'):
        s,seed = row['system'],int(row['seed'])
        sample = (int(row['n_test']),float(row['n_defective']))
        if seed != int(row['round']) or samples.setdefault((s,seed),sample) != sample:
            raise ValueError(('Unpaired AEEEM records',s,seed))
        rounds[s,row['method']][seed] = float(row['G_mean'])
    focus = ['MUSDP_v1_'+c for c in ['full5','concat','only_churn']]
    comparison = focus + [m for m in methods if not m.startswith('MUSDP_')]
    if len(comparison) != (9 if mode=='smoke' else 13):
        raise ValueError('Unexpected baseline coverage')
    overall = []
    for m in comparison:
        med = [median(scores[s,m][j] for s in systems) for j in range(4)]
        ranks = [rank([scores[s,k][0] for k in comparison],scores[s,m][0]) for s in systems]
        overall.append([m,*med,fmean(ranks)])
    table('rq2',['method',*METRICS,'mean_G_rank'],sorted(overall,key=lambda r:-r[1]))
    wins = []
    for s in systems:
        best = max(comparison,key=lambda k:scores[s,k][0])
        a,b = rounds[s,focus[0]],rounds[s,'SC']
        if a.keys()!=b.keys():
            raise ValueError('Unpaired rounds')
        wins.append([s,best,scores[s,best][0],scores[s,focus[0]][0],sum(a[i]>b[i] for i in a),len(a)])
    table('wins',['system','best_G_method','best_G','five_views_G','wins_vs_SC','rounds'],wins)
    configs, changes = [], []
    for cfg in CONFIGS:
        method = 'MUSDP_v1_'+cfg
        if method not in methods:
            if not archived or cfg in ('full5','concat','only_churn'):
                raise ValueError(cfg)
            configs.append([cfg,'unavailable','','',''])
            continue
        g = [scores[s,method][0] for s in systems]
        delta = [v-scores[s,focus[0]][0] for s,v in zip(systems,g)]
        configs.append([cfg,len(g),fmean(g),fmean(delta),signed_test(delta) if len(g)==5 and cfg!='full5' else ''])
        changes.extend([s,cfg,v,d] for s,v,d in zip(systems,g,delta))
    table('rq3',['configuration','systems','mean_G','change_vs_full5','Wilcoxon_p'],configs)
    table('view_effects',['system','configuration','G_mean','change_vs_full5'],changes)
    if archived:
        checks = [(f'{s} wins vs SC', r[4], n, 0) for s,r,n in
                  zip(systems,wins,[75,20,49,5,76],strict=True)]
        checks += [(f'{s} winner',r[1],m,0) for s,r,m in
                   zip(systems,wins,['Churn','SC','SC','ManualDown','MUSDP_v1_full5'],strict=True)]
        checks += [('Five views mean G',configs[0][2],.695,.0005),
                   ('Concatenation mean G',configs[1][2],.682,.0005),
                   ('Wilcoxon p',configs[1][4],.3125,1e-10)]
        for feature,perm,repl in [('Added_lines',6.71,5.92),('Del_lines',.86,.21)]:
            for strategy,target in [('permutation',perm),('mean_replacement',repl)]:
                checks.append((feature+' '+strategy,fmean(features['label1',feature,strategy]),target,.005))
        checks += [(m,float(r['computed_label2']),float(r['slide26_replication']),.0005)
                   for m,r in zip(METRICS,read(out/'rq1.csv'),strict=True)]
        table('slide_checks',['measure','computed','slide','agreement'],
              ([k,a,b,'match' if (a==b if tol==0 else abs(a-b)<=tol) else 'review']
               for k,a,b,tol in checks))
    elif mode=='smoke':
        historical = Path(__file__).resolve().parents[1]/'result/aeeem_raw_results.csv'
        ref = {r['method']:r for r in read(historical) if r['system']=='EQ' and r['seed']=='0'}
        comparisons = [[m,k,values[j],float(ref[m][k]),abs(values[j]-float(ref[m][k]))]
                       for (_,m),values in scores.items() if m in ref for j,k in enumerate(METRICS)]
        table('sample_checks',['method','metric','observed','archive','absolute_error'],comparisons)
        if len(comparisons)!=48 or any(r[-1]>1e-10 for r in comparisons):
            raise ValueError('Inspect sample_checks.csv for AEEEM differences')
    render(out,mode)


def render(out,mode):
    def fmt(x):
        try:
            return f'{float(x):.4f}' if '.' in x or 'e-' in x else escape(x)
        except ValueError:
            return escape(x)

    def show(name, keep=lambda r:True):
        rows = [r for r in read(out/(name+'.csv')) if keep(r)]
        if not rows:
            return '<p>No selected target features in this sample.</p>'
        head = ''.join('<th>'+escape(k.replace('_',' '))+'</th>' for k in rows[0])
        body = ''.join('<tr>'+''.join('<td>'+fmt(v)+'</td>' for v in r.values())+'</tr>' for r in rows)
        return f'<table><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table>'

    note = {'archive':'Saved results • 28 label 1 releases, 20 label 2 releases. Nine view configurations lack archived rounds.',
            'smoke':'TEST ONLY • JRuby 1.1 and EQ, one round each. Exclude these results from the report.',
            'full':'Fresh raw-data experiment • 100 prediction rounds and 10 importance rounds. Compare with the archive before reporting.'}[mode]
    links = ''.join(f'<li><a href="{p.name}">{p.stem.replace("_"," ")}</a></li>'
                    for p in sorted(out.glob('*.csv')))
    bars = ''.join(f'<tr><td>{escape(r["method"])}</td>' + ''.join(
        f'<td><div style="width:{100*float(r[m]):.3f}%;background:{color};height:12px"></div></td>'
        for m,color in [('G_mean','#166583'),('Popt','#b45025')])+'</tr>' for r in read(out/'rq2.csv'))
    html = f"""<!doctype html><html lang="en"><meta charset="utf-8"><title>MUSDP | {mode}</title>
<style>body{{max-width:1060px;margin:4% auto;padding:0 3%;font:16px/1.5 system-ui;color:#173149}}
h2{{margin-top:2em;border-top:2px solid #16776d;padding-top:1em}}th,td{{text-align:right;padding:7px 10px}}
td:first-child,th:first-child{{text-align:left}}table{{width:100%;border-collapse:collapse;font-size:14px}}
th{{background:#173149;color:white}}tr:nth-child(even),aside{{background:#ecf5f5}}aside{{padding:1em}}
a{{color:#076b73}}ul{{columns:2}}img{{width:100%}}section{{overflow:auto}}</style>
<h1>MUSDP | Replication and cross-benchmark study</h1><aside>{note}</aside><section>
<h2>RQ1 · Original benchmark</h2><p>Slide 26 values are transcribed references. Computed values are medians of release medians. The archived label 2 subset differs from the slide totals.</p>
{show('rq1')}<h3>Feature importance</h3><p>Mean accuracy loss in percentage points, label 1, selected features only.</p>
{show('feature_effects',lambda r:r['label']=='label1' and r['feature'] in ['Added_lines','Del_lines'])}
<details><summary>Release figures</summary><img src="performance.svg" alt="Release medians"><img src="differences.svg" alt="Paired differences"></details>
<h2>RQ2 · AEEEM generalization</h2><p>Median of system medians. Mean G-mean ranks use the three v1 models and available baselines. Lower ranks are better.</p>
<table><tr><th>Method</th><th style="width:35%">G-mean · 0 to 1</th><th style="width:35%">Popt · 0 to 1</th></tr>{bars}</table>
{show('rq2')}<h3>Five views versus spectral clustering</h3>{show('wins')}
<h2>RQ3 · View structure</h2><p>Each change is the configuration minus five views, averaged across systems. Two-sided exact Wilcoxon tests use paired system medians without multiplicity adjustment.</p>
{show('rq3')}<h2>Data tables</h2><ul>{links}</ul></section></html>"""
    (out/'index.html').write_text(html,encoding='utf-8')
