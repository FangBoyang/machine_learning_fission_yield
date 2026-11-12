"""W-only, fixed-support physical hypotheses; no checkpoint training or mutation.

All JENDL rows are descriptive, including original training rows. Proxy holdouts
test compression of model outputs, NOT out-of-sample nuclear-yield prediction.
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
from pathlib import Path

import numpy as np
import pandas as pd

from common import PROJECT_ROOT
from .audit import sha256, write_json

REGIONS = {'light': (85, 105), 'heavy': (125, 145)}
COORDS = ['E', 'A', 'Z']


def fixed_support(frame):
    """Reject changing nuclear supports and duplicate coordinates, never fill zeros."""
    frame = frame.sort_values(COORDS).reset_index(drop=True)
    if frame.duplicated(COORDS).any():
        raise ValueError('Duplicate nuclear coordinates')
    if not np.array_equal(frame.N, frame.A - frame.Z):
        raise ValueError('N != A-Z')
    sets = [set(zip(g.A, g.Z)) for _, g in frame.groupby('E')]
    if len(sets) < 2 or not all(s == sets[0] for s in sets):
        raise ValueError('Energy slices must have identical nuclear support')
    return frame


def descriptors(frame, values):
    f = frame.assign(y=np.asarray(values, dtype=float))
    if not np.isfinite(f.y).all() or (f.y < 0).any():
        raise ValueError('Descriptors require finite, nonnegative yields')
    records, moments, masses = [], [], []
    for e, g in f.groupby('E'):
        total = g.y.sum()
        if total <= 0:
            raise ValueError('Zero total yield')
        m = g.groupby('A').y.sum()
        row = dict(E=e, total_yield=total, n_nuclei=len(g),
                   S_Z=np.dot(g.y, (-1.) ** g.Z) / total,
                   S_N=np.dot(g.y, (-1.) ** g.N) / total,
                   mean_A=np.dot(g.y, g.A) / total,
                   mean_Z=np.dot(g.y, g.Z) / total,
                   peak_light=int(m[m.index < 118].idxmax()),
                   peak_heavy=int(m[m.index >= 118].idxmax()))
        for lo, hi in [(108, 126), (110, 124), (112, 122)]:
            row[f'central_{lo}_{hi}'] = m[m.index.to_series().between(lo, hi)].sum() / total
        records.append(row)
        masses.extend(dict(E=e, A=a, fraction=y / total) for a, y in m.items())
        for a, h in g.groupby('A'):
            if h.y.sum() <= 0:
                continue
            mean = np.dot(h.Z, h.y) / h.y.sum()
            moments.append(dict(E=e, A=a, mean_Z=mean,
                                sigma_Z=np.sqrt(np.dot((h.Z - mean) ** 2, h.y) / h.y.sum()),
                                mass_yield=h.y.sum(), n_charges=len(h)))
    return pd.DataFrame(records), pd.DataFrame(moments), pd.DataFrame(masses)


def centroid_laws(moments):
    rows = []
    for region, (lo, hi) in REGIONS.items():
        center = (lo + hi) / 2
        for e, g in moments[moments.A.between(lo, hi)].groupby('E'):
            x = np.column_stack([np.ones(len(g)), g.A.to_numpy() - center])
            y = g.mean_Z.to_numpy()
            holdout = g.A.to_numpy() % 5 == 0
            beta = np.linalg.lstsq(x, y, rcond=None)[0]
            train_beta = np.linalg.lstsq(x[~holdout], y[~holdout], rcond=None)[0]
            rows.append(dict(region=region, E=e, mass_center=center, intercept=beta[0],
                             slope=beta[1], full_rmse=np.sqrt(np.mean((x @ beta-y)**2)),
                             heldout_mass_rmse=np.sqrt(np.mean((x[holdout] @ train_beta-y[holdout])**2)),
                             n_masses=len(g), n_heldout=int(holdout.sum()),
                             mean_sigma_Z=g.sigma_Z.mean()))
    return pd.DataFrame(rows)


def design(a, z, region, kind='background'):
    """Mass fixed effects prevent mass staggering from being called charge pairing.

    At one fixed A, proton and neutron parity are collinear. Joint odd/even mass
    chains identify the two coefficients; rank checks enforce that distinction.
    q's .39 is just a fixed numerical centering, not a conservation-law claim.
    """
    a, z = np.asarray(a, int), np.asarray(z, int)
    lo, hi = REGIONS[region]
    t, q = (a - (lo+hi)/2) / 10, z - .39*a
    names = [f'c_A{v}' for v in np.unique(a)] + ['q', 'q2', 't_q', 't_q2']
    x = np.column_stack([a == v for v in np.unique(a)] + [q, q*q, t*q, t*q*q]).astype(float)
    if kind == 'parity':
        x = np.column_stack([x, (-1.)**z, (-1.)**(a-z)])
        names += ['alpha_Z', 'alpha_N']
    elif kind.startswith('period'):
        period = int(kind[-1])
        x = np.column_stack([x, np.cos(2*np.pi*z/period), np.cos(2*np.pi*(a-z)/period)])
        names += [f'cos_Z_period{period}', f'cos_N_period{period}']
    elif kind != 'background':
        raise ValueError(kind)
    return x, names


def linear_fit(x, y):
    beta, _, rank, singular = np.linalg.lstsq(x, y, rcond=None)
    if rank != x.shape[1] or singular[0] / singular[-1] > 1e6:
        raise ValueError('Non-identifiable or ill-conditioned proxy')
    return beta


def holdout_by_mass(a, seed):
    rng = np.random.default_rng(seed)
    test = np.zeros(len(a), bool)
    for value in np.unique(a):
        idx = np.flatnonzero(a == value)
        if len(idx) < 3:
            raise ValueError('At least three charges per mass are required')
        test[rng.choice(idx, max(1, len(idx)//4), replace=False)] = True
    return test


def parity_support(reference, values):
    """Single nuclear intersection for every W stage/seed AND every energy."""
    conditional = reference.Yield_ref / reference.groupby(['E', 'A']).Yield_ref.transform('sum')
    positive = np.logical_and.reduce([np.isfinite(y) & (y > 0) for y in values.values()])
    eligible = (conditional >= .001).to_numpy() & positive
    nuclear = reference.assign(eligible=eligible).groupby(['A', 'Z']).eligible.all()
    keys = set(nuclear[nuclear].index)
    keep = np.array([(a, z) in keys for a, z in zip(reference.A, reference.Z)])
    per_mass = reference[keep].drop_duplicates(['A', 'Z']).groupby('A').size()
    keep &= reference.A.isin(per_mass[per_mass >= 3].index).to_numpy()
    result = reference[COORDS + ['N', 'Yield_ref']].copy()
    result['all_models_positive'] = positive
    result['reference_conditional_fraction'] = conditional
    result['shared_selected'] = keep
    return result


def fit_parity(frame, values, selected, repetitions=20):
    rows, cvs, coefficients = [], [], {}
    kinds = ['background', 'parity', 'period3', 'period4']
    for region, (lo, hi) in REGIONS.items():
        for e, g in frame[selected & frame.A.between(lo, hi)].groupby('E'):
            idx = g.index.to_numpy()
            y = np.log(np.asarray(values)[idx])
            matrices = {kind: design(g.A, g.Z, region, kind) for kind in kinds}
            full = {kind: linear_fit(x, y) for kind, (x, _) in matrices.items()}
            all_region = (frame.E == e) & frame.A.between(lo, hi)
            row = dict(region=region, E=e, n_rows=len(g), n_masses=g.A.nunique(),
                       reference_yield_coverage=frame.loc[idx, 'Yield_ref'].sum()/frame.loc[all_region, 'Yield_ref'].sum(),
                       model_yield_coverage=np.asarray(values)[idx].sum()/np.asarray(values)[all_region].sum(),
                       alpha_Z=full['parity'][-2], alpha_N=full['parity'][-1])
            for kind, (x, names) in matrices.items():
                row[f'{kind}_full_log_rmse'] = np.sqrt(np.mean((x @ full[kind]-y)**2))
                coefficients[f'{region}:{e:.12g}:{kind}'] = dict(zip(names, full[kind].tolist()))
            for split_seed in range(135, 135+repetitions):
                test = holdout_by_mass(g.A.to_numpy(), split_seed)
                cv = dict(region=region, E=e, split_seed=split_seed, n_fit=int((~test).sum()), n_assessment=int(test.sum()))
                for kind, (x, _) in matrices.items():
                    beta = linear_fit(x[~test], y[~test])
                    cv[f'{kind}_log_rmse'] = np.sqrt(np.mean((x[test] @ beta-y[test])**2))
                    if kind == 'parity':
                        cv['alpha_Z'], cv['alpha_N'] = beta[-2:]
                cv['parity_improvement'] = 1-cv['parity_log_rmse']/cv['background_log_rmse']
                cv['beats_both_period_controls'] = cv['parity_log_rmse'] < min(cv['period3_log_rmse'], cv['period4_log_rmse'])
                cvs.append(cv)
            rows.append(row)
    return pd.DataFrame(rows), pd.DataFrame(cvs), coefficients


def load_cohort(root):
    base = root / 'pipeline/output/interpretability'
    paths = []
    for seed in range(1, 7):
        for suffix in ['gef_isomer', 'ft_235UALL_power']:
            paths.append(base/'quant_20261018_01/predictions'/f'w{seed}_{suffix}__target.csv')
        paths.append(base/'scratch_complete_20261018_01/predictions'/f'symbolic_scratch_20261018_w{seed}_scratch_j1__target.csv')
    frames, identities, inputs = {}, {}, {}
    reference = None
    for path in paths:
        f = pd.read_csv(path)
        if not f.family.eq('w').all():
            raise ValueError('This study only accepts W models')
        f = fixed_support(f[f.source == 'JENDL'])
        if reference is None:
            reference = f.copy()
        pd.testing.assert_frame_equal(reference[COORDS+['row_id', 'split', 'split_id', 'Yield_ref']],
                                      f[COORDS+['row_id', 'split', 'split_id', 'Yield_ref']])
        model_id = f.model_id.iloc[0]
        frames[model_id] = f.Yield_post.to_numpy()
        identities[model_id] = dict(model_id=model_id, stage=f.stage.iloc[0], seed=int(f.seed.iloc[0]))
        inputs[str(path.relative_to(root))] = sha256(path)
    frames = {'reference': reference.Yield_ref.to_numpy(), **frames}
    identities['reference'] = dict(model_id='reference', stage='reference', seed=0)
    return reference, frames, identities, inputs


def figures(out, desc, mass, parity_summary):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    colors = dict(reference='black', pretrained='#a87920', finetuned='#1478ac', scratch='#ad536c')
    labels = dict(reference='JENDL reference', pretrained='W GEF only', finetuned='W fine-tuned', scratch='W scratch')
    energies = sorted(desc.E.unique())
    fig, axs = plt.subplots(1, 3, figsize=(13, 3.9), constrained_layout=True)
    for ax, metric, title in zip(axs, ['central_110_124', 'S_Z', 'S_N'], ['Central mass share: A=110..124', 'Charge even-odd asymmetry', 'Neutron even-odd asymmetry']):
        for stage in ['reference', 'pretrained', 'finetuned', 'scratch']:
            g = desc[desc.stage == stage].groupby('E')[metric].agg(['mean', 'min', 'max']).reindex(energies)
            scale = 100 if metric.startswith('central') else 1
            ax.plot(range(3), scale*g['mean'], 'o-', color=colors[stage], label=labels[stage])
            if stage != 'reference':
                ax.fill_between(range(3), scale*g['min'], scale*g['max'], color=colors[stage], alpha=.12)
        ax.set_xticks(range(3), ['thermal', '0.5', '14'])
        ax.set_xlabel('Incident neutron energy (MeV; categorical spacing)')
        ax.set_title(title, fontsize=11)
        ax.grid(alpha=.2)
    axs[0].set_ylabel('% of yield on fixed observed support')
    axs[1].legend(fontsize=8)
    fig.savefig(out/'w_energy_patterns.png', dpi=180)
    fig.savefig(out/'w_energy_patterns.svg')
    plt.close(fig)
    fig, axs = plt.subplots(1, 3, figsize=(13, 3.9), constrained_layout=True)
    for ax, e, label in zip(axs, energies, ['Thermal', '0.5 MeV', '14 MeV']):
        for stage in ['reference', 'finetuned', 'scratch']:
            g = mass[(mass.stage == stage) & (mass.E == e)].groupby('A').fraction.agg(['mean', 'min', 'max'])
            ax.plot(g.index, 100*g['mean'], color=colors[stage], label=labels[stage], lw=1.1)
            if stage != 'reference':
                ax.fill_between(g.index, 100*g['min'], 100*g['max'], color=colors[stage], alpha=.15)
        ax.axvspan(110, 124, color='grey', alpha=.12)
        ax.set_xlim(75, 160)
        ax.set_title(label)
        ax.set_xlabel('Mass number A')
        ax.grid(alpha=.2)
    axs[0].set_ylabel('Normalized yield on observed support (%)')
    axs[2].legend(fontsize=8)
    fig.savefig(out/'w_mass_patterns.png', dpi=180)
    fig.savefig(out/'w_mass_patterns.svg')
    plt.close(fig)
    fig, axs = plt.subplots(1, 2, figsize=(10, 4), constrained_layout=True)
    for ax, region in zip(axs, REGIONS):
        for stage in ['reference', 'pretrained', 'finetuned', 'scratch']:
            g = parity_summary[(parity_summary.stage == stage) & (parity_summary.region == region)].groupby('E').mean_improvement.agg(['mean', 'min', 'max']).reindex(energies)
            ax.plot(range(3), 100*g['mean'], 'o-', color=colors[stage], label=labels[stage])
            if stage != 'reference':
                ax.fill_between(range(3), 100*g['min'], 100*g['max'], color=colors[stage], alpha=.12)
        ax.set_xticks(range(3), ['thermal', '0.5', '14'])
        ax.axhline(0, color='grey', lw=.7)
        ax.set_title(f'{region.capitalize()} fragments: log-yield proxy')
        ax.set_xlabel('Incident neutron energy (MeV)')
    axs[0].set_ylabel('Held-out RMSE reduction with parity terms (%)')
    axs[1].legend(fontsize=8)
    fig.savefig(out/'w_parity_proxy.png', dpi=180)
    plt.close(fig)


def execute(root, run_id):
    root = Path(root)
    if Path(run_id).name != run_id or any(c in run_id for c in '/\\:'):
        raise ValueError('run_id must be one directory name')
    out = root/'pipeline/output/interpretability'/run_id
    out.mkdir(parents=True, exist_ok=False)
    manifest = dict(status='running', family='w', created_utc=dt.datetime.now(dt.timezone.utc).isoformat(),
                    scope='JENDL all rows, identical nuclei across energies; includes training data',
                    proxy_assessment='Within-mass held-out coordinates of saved outputs, NOT independent physical validation',
                    hypothesis_status='Exploratory, motivated by a pilot; fixed period-2 prior, not autonomous symbolic discovery',
                    source_hash=sha256(Path(__file__)), repetitions=20,
                    conditions='All 18 W models positive; reference conditional charge fraction >=0.001 at ALL energies; >=3 charges/mass',
                    regions=REGIONS, prediction_column='Yield_post', yield_normalization='Only observed-support fractions; not absolute fission probabilities')
    write_json(out/'manifest.json', manifest)
    try:
        frame, values, identities, inputs = load_cohort(root)
        manifest.update(inputs=inputs, models=list(identities.values()), n_rows=len(frame), n_nuclei=frame[['A', 'Z']].drop_duplicates().shape[0],
                        energy_MeV=sorted(frame.E.unique().tolist()))
        support = parity_support(frame, values)
        support.to_csv(out/'parity_support.csv', index=False)
        tables = {name: [] for name in ['descriptors', 'charge_moments', 'mass_curves', 'centroid_laws', 'parity_fits', 'parity_cv']}
        coef = {}
        for model_id, y in values.items():
            desc, moments, mass = descriptors(frame, y)
            laws = centroid_laws(moments)
            fits, cv, coefficients = fit_parity(frame, y, support.shared_selected)
            coef[model_id] = coefficients
            for name, table in zip(tables, [desc, moments, mass, laws, fits, cv]):
                for k, v in identities[model_id].items():
                    table[k] = v
                tables[name].append(table)
            print(f'Completed {model_id}', flush=True)
        tables = {k: pd.concat(v, ignore_index=True) for k, v in tables.items()}
        for name, table in tables.items():
            table.to_csv(out/f'{name}.csv', index=False)
        write_json(out/'proxy_coefficients.json', coef)
        cv = tables['parity_cv']
        summary = cv.groupby(['model_id', 'stage', 'seed', 'region', 'E']).agg(
            mean_improvement=('parity_improvement', 'mean'), min_improvement=('parity_improvement', 'min'),
            positive_splits=('parity_improvement', lambda x: int((x > 0).sum())),
            beats_controls_splits=('beats_both_period_controls', 'sum'),
            background_rmse=('background_log_rmse', 'mean'), parity_rmse=('parity_log_rmse', 'mean'),
            alpha_Z_mean=('alpha_Z', 'mean'), alpha_Z_min=('alpha_Z', 'min'), alpha_Z_max=('alpha_Z', 'max'),
            alpha_N_mean=('alpha_N', 'mean'), alpha_N_min=('alpha_N', 'min'), alpha_N_max=('alpha_N', 'max')).reset_index()
        summary.to_csv(out/'parity_summary.csv', index=False)
        figures(out, tables['descriptors'], tables['mass_curves'], summary)
        manifest['status'] = 'complete'
        manifest['finished_utc'] = dt.datetime.now(dt.timezone.utc).isoformat()
        manifest['table_rows'] = {k: len(v) for k, v in tables.items()}
        write_json(out/'manifest.json', manifest)
        return out
    except Exception as exc:
        manifest.update(status='failed', error=repr(exc))
        write_json(out/'manifest.json', manifest)
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-id', required=True)
    args = parser.parse_args()
    print(execute(PROJECT_ROOT, args.run_id))


if __name__ == '__main__':
    main()
