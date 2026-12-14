"""Rebuild report figures/tables from checked-in evaluation records. Run from any directory."""
from pathlib import Path
import csv
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
OUT = Path(__file__).resolve().parent
(OUT / 'figures').mkdir(exist_ok=True)
plt.rcParams.update({'font.size': 9, 'pdf.fonttype': 42, 'axes.spines.top': False,
                     'axes.spines.right': False, 'axes.labelsize': 9})
KEYS = ['math/arithmetic', 'math/gsm8k_easy', 'code/python_math', 'code/mbpp_easy']
def result(name):
    return json.loads((ROOT / 'results' / (name + '.json')).read_text(encoding='utf-8'))
def score(name):
    return 100 * result(name)['summary']['final_score']
def save(fig, name):
    fig.tight_layout()
    for ext in ('pdf', 'png'):
        fig.savefig(OUT / 'figures' / f'{name}.{ext}', dpi=190, bbox_inches='tight')
    plt.close(fig)

fig, ax = plt.subplots(figsize=(3.5, 2.05))
seeds = [42, 43, 44]
x = np.arange(len(seeds))
paired = {}
for mode, label, offset, color in [('random','Random',-.19,'#557891'),
                                    ('hard','Hard first',.19,'#ae481b')]:
    values = [score('curriculum_'+mode+('' if seed==42 else f'_seed{seed}')) for seed in seeds]
    paired[mode] = values
    bars = ax.bar(x+offset, values, width=.35, color=color, label=label)
    ax.bar_label(bars, fmt='%.2f', padding=2, fontsize=8)
print('Paired hard-first gains', np.subtract(paired['hard'], paired['random']))
ax.set(xticks=x, xticklabels=[f'Seed {seed}' for seed in seeds],
       yticks=[0,2,4,6], ylabel='Validation score (%)', ylim=(0,7.4))
ax.set_axisbelow(True)
ax.grid(axis='y', alpha=.24)
ax.tick_params(axis='x',length=0,pad=5)
ax.legend(loc='lower center', bbox_to_anchor=(.5, .98), ncol=2, frameon=False,
          fontsize=8, handlelength=1.2, columnspacing=1.6)
save(fig, 'curriculum')

fig, ax = plt.subplots(figsize=(3.5, 2.2))
for names, label, color in [(['d12_c1_codeparrot_ast_hard_fine_tinygsm', 'rl_codeparrot_ast_mixed40'], 'Standard SFT', '#788795'),
                            (['sft_ast_functions', 'rl_ast_functions_mixed40'], 'Function SFT', '#be531a')]:
    vals = list(map(score, names))
    ax.plot([0, 1], vals, 'o-', color=color, label=label, lw=2)
    for x, y in enumerate(vals):
        ax.annotate(f'{y:.2f}', (x, y), xytext=(4, 8 if label=='Standard SFT' and not x else (-10 if (not x or label=='Standard SFT') else 4)), textcoords='offset points', color=color)
ax.set(xticks=[0, 1], xticklabels=['After SFT', 'After matched RL'], xlim=(-.15, 1.36), ylim=(0, 43), ylabel='Validation score (%)')
ax.legend(loc='upper left', fontsize=8, frameon=False)
ax.grid(axis='y', alpha=.2)
save(fig, 'interaction')

fig, ax = plt.subplots(figsize=(3.5, 2.15))
names = ['d12_c1_codeparrot_ast_hard_fine_tinygsm', 'sft_ast_functions', 'rl_codeparrot_ast_mixed40', 'rl_ast_functions_mixed40']
data = np.array([[100*result(n)['summary']['subsets'][k]['accuracy'] for k in KEYS] for n in names])
im = ax.imshow(data, cmap='Blues', vmin=0, vmax=100, aspect='auto')
for i in range(4):
    for j in range(4):
        ax.text(j, i, f'{data[i,j]:.1f}', ha='center', va='center', color='white' if data[i,j]>55 else '#152e40', fontsize=8)
ax.set(xticks=range(4), xticklabels=['Arith.', 'GSM8K', 'Py. math', 'MBPP'], yticks=range(4),
       yticklabels=['Standard SFT', 'Function SFT', 'Standard + RL', 'Function + RL'])
save(fig, 'subsets')

fig, ax = plt.subplots(figsize=(3.5, 2.1))
for n, label in [('rl_ast_functions_mixed40', 'Selected recipe'), ('rl_ast_cont2200_functions_mixed40', 'Longer pretraining'),
                 ('rl_d12_w1024_ast_functions_mixed40', 'Wider d12'), ('rl_d12_w896_full_ast_functions_mixed40', 'Near-full budget')]:
    d=result(n); x=d['budget']['total_flops']/1e18; y=score(n)
    offsets = {'Selected recipe': (7, 5), 'Longer pretraining': (-5, 10),
               'Wider d12': (-5, -12), 'Near-full budget': (-5, 6)}
    ax.scatter(x,y,s=28)
    ax.annotate(label,(x,y),xytext=offsets[label],textcoords='offset points',
                ha='left' if label == 'Selected recipe' else 'right',fontsize=7)
ax.axvline(3,ls='--',color='gray',lw=1)
ax.set(xlim=(.85,3.2),ylim=(26,41),xlabel=r'Lineage training FLOPs ($10^{18}$)',ylabel='Validation score (%)')
ax.grid(alpha=.2)
save(fig,'compute')

def outputs(name):
    p=ROOT/'results'/(name+'_outputs.jsonl')
    rows = [json.loads(l) for l in p.read_text(encoding='utf-8').splitlines()]
    by_id = {x['id']:x for x in rows}
    assert len(rows) == len(by_id) == 638
    for k in KEYS:
        group = [r for r in rows if r['family']+'/'+r['subset']==k]
        ref = result(name)['summary']['subsets'][k]
        assert len(group)==ref['n'] and np.isclose(np.mean([r['correct'] for r in group]),ref['accuracy'])
    return by_id
rng=np.random.default_rng(433)
comparisons={}
for label, a, b in [('function_vs_standard_rl','rl_codeparrot_ast_mixed40','rl_ast_functions_mixed40'),
                     ('rl_vs_standard_sft','d12_c1_codeparrot_ast_hard_fine_tinygsm','rl_codeparrot_ast_mixed40'),
                     ('extra100','rl_ast_functions_mixed40','rl_ast_functions_extend_100m'),
                     ('extra200','rl_ast_functions_mixed40','rl_ast_functions_extend_200m')]:
    aa,bb=outputs(a),outputs(b)
    assert aa.keys()==bb.keys()
    bootstrap=np.zeros(10000); transitions={}
    for key in KEYS:
        ids=[i for i,v in aa.items() if v['family']+'/'+v['subset']==key]
        av=np.array([aa[i]['correct'] for i in ids],dtype=int); bv=np.array([bb[i]['correct'] for i in ids],dtype=int)
        diff=bv-av
        bootstrap+=diff[rng.integers(0,len(ids),(10000,len(ids)))].mean(axis=1)*25
        transitions[key]={'n':len(ids),'fixed':int(np.sum(diff==1)),'broken':int(np.sum(diff==-1))}
    comparisons[label]={'difference_pp':score(b)-score(a),'ci95_pp':np.quantile(bootstrap,[.025,.975]).tolist(),'transitions':transitions}
# Distinguish extraction failures from wrong numbers using the official traces.
parent = outputs("rl_ast_functions_mixed40")
math = {}
for tag in ['mixed40','extend_100m','extend_200m']:
    rows = outputs('rl_ast_functions_'+tag)
    groups = {}
    for r in rows.values():
        if r['family'] != 'math':
            continue
        for key in [r['subset'], r['id'].split('-')[0]] if r['subset']=='arithmetic' else [r['subset']]:
            groups.setdefault(key,[]).append(r)
    math[tag] = {}
    for key, group in sorted(groups.items()):
        correct = sum(r['correct'] for r in group)
        missing = sum(r['extracted'] is None for r in group)
        assert all(r['extracted'] is not None or not r['correct'] for r in group)
        lost_missing = sum(parent[r['id']]['correct'] and r['extracted'] is None for r in group)
        math[tag][key] = dict(n=len(group),correct=correct,missing=missing,
                              wrong_number=len(group)-correct-missing,lost_missing=lost_missing)
comparisons['math_diagnostics'] = math
fig,ax = plt.subplots(figsize=(3.5,1.8))
left = np.zeros(3)
for field, label, color in [('correct','Correct','#156b72'),('wrong_number','Wrong number','#a94b23'),('missing','No number','#d4dde4')]:
    counts = np.array([groups['arithmetic'][field] for groups in math.values()])
    bars = ax.barh(range(3),counts,left=left,label=label,color=color,height=.72)
    ax.bar_label(bars,labels=[str(n) if n else '' for n in counts], label_type='center',
                 color='#152e40' if field=='missing' else 'white',fontsize=8)
    left += counts
ax.set(yticks=range(3),yticklabels=['40M','+100M','+200M'],xticks=[],xlim=(0,200))
ax.spines[['left','bottom']].set_visible(False)
ax.tick_params(length=0)
ax.invert_yaxis()
ax.legend(ncol=3,loc='lower right',bbox_to_anchor=(1.04,1),frameon=False,
          fontsize=7.5,columnspacing=.9,handlelength=1)
save(fig,'arithmetic')
# Compare structural ranks to a held-out measure before any adaptive updates.
probes = {}
with (ROOT/'results/curriculum_adaptive_sampling.jsonl').open() as stream:
    initial = json.loads(next(stream))
assert initial['step'] == 0
for source in ['gsm8k','tinygsm','mbpp']:
    scored = result('scored_'+source)
    assert scored['fingerprint'] == result('audit_sft_'+source)['manifest_fingerprint']
    buckets = []
    for level in range(3):
        group = [r for r in scored['rows'] if r['valid'] and r['bucket']==level]
        lengths = [r['features']['solution_tokens'] for r in group if not r.get('probe')]
        buckets.append(dict(eligible=len(lengths), probes=len(group)-len(lengths),
                            median_length=float(np.median(lengths)),
                            initial_loss=initial['losses'][f'{source}/{level}']))
    probes[source] = buckets
comparisons['curriculum_probes'] = probes
# Check that the endpoint comparison is consistent with intermediate evaluations.
comparisons['checkpoints_pct'] = {
    step: [score(f'rl_{variant}_mixed40_step{step}') for variant in ['codeparrot_ast','ast_functions']]
    for step in [800,900,1000]}
comparisons['mixtures_pct'] = {variant:[score('sft_ast_'+variant),score('rl_ast_'+variant+'_mixed40')]
                               for variant in ['functions','multistep','combined']}
comparisons['mixtures_pct']['standard'] = [score(names[0]), score(names[2])]
(OUT/'analysis.json').write_text(json.dumps(comparisons,indent=2))

rows=[]
for p in sorted((ROOT/'experiments').glob('*.json')):
    d=json.loads(p.read_text());e=d['evaluation'];rows.append({'run_id':d['run_id'],'hypothesis':d['hypothesis'],
       'score_percent':100*e['summary']['final_score'],'budget_percent':100*e['budget']['fraction_of_budget']})
with (OUT/'experiment_inventory.csv').open('w',newline='',encoding='utf-8') as f:
    w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
with (OUT/'inventory.tex').open('w',encoding='utf-8') as f:
    for row in rows:
        name=row['run_id'].replace('_',r'\_')
        f.write(f"{name} & {row['score_percent']:.2f} & {row['budget_percent']:.2f} \\\\\n")
print('Saved comparisons and diagnostics to analysis.json')
