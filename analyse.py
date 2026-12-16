"""Experiment: alle Szenarien x 30 Seeds, gepaarte Differenzen gegen Referenz (CRN), 95-%-KI mit t-Quantil."""
import sys, json, numpy as np, pandas as pd
from multiprocessing import Pool
from scipy import stats
sys.path.insert(0, '.')
import company_twin_sim as S
SEEDS = range(1, 31)
MATS = S.material_master()
def job(a):
    name, seed = a
    k = S.kpis(S.run_one(seed, S.SCENARIOS[name], MATS)); k.update(scenario=name, seed=seed); return k
if __name__ == '__main__':
    with Pool(2) as p:
        rows = p.map(job, [(n, s) for n in S.SCENARIOS for s in SEEDS], chunksize=5)
    df = pd.DataFrame(rows); df.to_csv('sim_results_raw.csv', index=False)
    tq = stats.t.ppf(0.975, len(SEEDS) - 1)
    out = []
    for sc, g in df.groupby('scenario', sort=False):
        g = g.set_index('seed'); ref = df[df.scenario == S.REFERENCE[sc]].set_index('seed')
        r = dict(scenario=sc, reference=S.REFERENCE[sc], n=len(g))
        for k in ['otd_lines', 'otd_value', 'late_lines', 'late_cause_block', 'late_cause_stock', 'ct_median', 'ct_p90',
                  'overdue_open_end', 'wip_end', 'avg_inventory_value', 'holding_cost', 'extra_staff_cost', 'clerk_util',
                  'cash_in', 'open_receivables_uncleared', 'alloc_contested_share', 'lines_in']:
            r[k] = g[k].mean()
        for k in ['late_lines', 'avg_inventory_value', 'otd_lines', 'ct_p90', 'open_receivables_uncleared']:
            d = g[k] - ref[k]
            r['d_' + k] = d.mean(); r['ci_' + k] = tq * d.std(ddof=1) / np.sqrt(len(d))
        dcost = (g.extra_staff_cost - ref.extra_staff_cost) + (g.holding_cost - ref.holding_cost)
        avoided = -(g.late_lines - ref.late_lines)
        r['d_cost'] = dcost.mean()
        r['cost_per_avoided'] = dcost.mean() / avoided.mean() if avoided.mean() > 0 and sc != S.REFERENCE[sc] else None
        r['share_seeds_improved'] = float((avoided > 0).mean())
        out.append(r)
    res = pd.DataFrame(out); res.to_csv('sim_results_summary.csv', index=False)
    json.dump(out, open('sim_results_summary.json', 'w'), indent=1, default=float)
    pd.set_option('display.width', 250); pd.set_option('display.max_columns', 30)
    print(res.set_index('scenario').round(3).T.to_string())
