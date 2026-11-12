"""Export a readable complete numerical formula for the current handoff."""
import importlib.metadata as md
import json
from pathlib import Path
import sys
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'docs/handoff_20261028'
MODEL=ROOT/'pipeline/output/interpretability/jendl_z_capacity_20261025_01/bounded/models/rest001_osc04/model.json'

def expression(node, parameters):
    op=node[0]
    if op=='x': return 'x'
    if op=='p': return repr(parameters[node[1]])
    if op=='const': return repr(node[1])
    a=expression(node[1],parameters)
    if op=='square': return f'({a})**2'
    if op=='neg': return f'(-({a}))'
    if op in ['sin','cos','exp','tanh']: return f'{op}({a})'
    b=expression(node[2],parameters)
    return f'({a} {dict(add="+",sub="-",mul="*",div="/")[op]} {b})'

def main():
    OUT.mkdir(exist_ok=True)
    model=json.loads(MODEL.read_text(encoding='utf-8')); source=model['source']
    lines=['Current 48-weight formula - exported 2026-10-28; no fitting',
        'Authority: '+MODEL.relative_to(ROOT).as_posix(),
        'Domain: integer Z=23..71, E=0..14 MeV. x=(Z-47)/24.',
        'Output is restored yield scale. No square, clipping or post-normalization.',
        'g(E)=[1,E/14,exp(-k*E)], k=exp(2.6358128849194555)/14.',
        'k='+repr(float(np.exp(source['energy_by_group'][0]['parameters'][0])/14)),
        'Phi is the following 22-column vector. Indexing is zero-based.','']
    column=0
    for i,atom in enumerate(source['z']):
        for tree in atom['trees']:
            group='osc' if i in source['oscillatory_terms'] else 'rest'
            lines.append(f'phi[{column}] = {expression(tree,atom["parameters"])}  # atom {i}, {group}')
            column+=1
    matrices=[]; offset=0
    for name,bank in zip(['rest','osc'],model['z_banks']):
        bank=np.asarray(bank); count=bank.shape[1]*3
        weight=np.asarray(model['weights'][offset:offset+count]).reshape(-1,3); offset+=count
        matrices.append(bank@weight)
        lines.extend(['',f'B_{name} (22 x 8), f_{name}=B_{name}.T @ phi:',json.dumps(bank.tolist()),
                      f'W_{name} (8 x 3), row-major:',json.dumps(weight.tolist())])
    total=matrices[0]+matrices[1]
    lines.extend(['','Y=f_rest.T@W_rest@g + f_osc.T@W_osc@g.',
        'Collapsed: Y=sum_i phi[i]*(Q[i,0]+Q[i,1]*E/14+Q[i,2]*exp(-k*E)).',
        'Q=B_rest@W_rest+B_osc@W_osc (derived float64; original order remains authoritative):'])
    lines.extend(f'Q[{i}] = {json.dumps(row)}' for i,row in enumerate(total.tolist()))
    lines.extend(['','Training:147 labels;smooth=1e-6;floor=-0.17569981535209211;',
        'three anchor total equalities;tolerance=2e-9.Still permits negatives.',
        'Frozen source fitted constants=111;target weights=48.',
        'Provisional fit candidate, not independent physical validation.'])
    (OUT/'FORMULA_EXACT.txt').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    env={'recorded_date':'2026-10-28','python':sys.version,'executable':sys.executable,
         'distributions':dict(sorted((d.metadata['Name'],d.version) for d in md.distributions() if d.metadata['Name']))}
    (OUT/'environment_20261028.json').write_text(json.dumps(env,ensure_ascii=False,indent=2),encoding='utf-8')
    print('Wrote formula and environment snapshot.')

if __name__=='__main__': main()
