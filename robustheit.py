"""Robustheit: doppeltes Messfenster (Tag 30-390), 10 Seeds. Bleiben Richtung und Reihenfolge der Effekte?"""
import sys, numpy as np
from multiprocessing import Pool
sys.path.insert(0, '.')
import company_twin_sim as S
S.BASE['horizon'] = 390.0
MATS = S.material_master()
SC = ['S0 Baseline', 'S1 +1 Klärkraft', 'S2 Wert/Alterungs-Regel', 'S3 Sicherheitsbestand B']
def job(a):
    n, s = a; return n, s, S.kpis(S.run_one(s, S.SCENARIOS[n], MATS))
if __name__ == '__main__':
    with Pool(2) as p: r = p.map(job, [(n, s) for n in SC for s in range(101, 111)])
    d = {(n, s): k for n, s, k in r}
    for n in SC:
        dl = np.array([d[n, s]['late_lines'] - d[SC[0], s]['late_lines'] for s in range(101, 111)])
        otd = np.mean([d[n, s]['otd_lines'] for s in range(101, 111)])
        print(f"{n:28s} OTD {otd:.3f}  d_late/360T {dl.mean():8.1f}  je 180T {dl.mean()/2:7.1f}  min {dl.min():.0f} max {dl.max():.0f}")
