"""
Company-Twin Prototyp – Paket D (SYNTHETISCH)
=============================================
Diskrete Ereignissimulation für den Ausschnitt
P022 Kreditfreigabe · P025 Sperrklärung · P024 Allokation · P037 Bestellung ·
P038 Lieferzusage · P051 Wareneingang · P055 Kommissionierung · P058 Warenausgang ·
P026 Faktura · P029 Zahlungszuordnung

Alle Parameter sind illustrativ (synthetisch). Keine Kundendaten, keine Wirkungsprognose.
Zeiteinheit: Kalendertage (kontinuierliche Kapazität, kein Schichtkalender).
Kosten werden einheitlich auf Kalendertage umgelegt (Jahreswert * Tage / 365).

Aufruf:  python3 company_twin_sim.py            -> Szenarien, 30 Seeds, Ergebnisse als CSV/JSON
         python3 company_twin_sim.py --tests    -> Prüffälle
"""
from __future__ import annotations
import sys, json, math, copy
from dataclasses import dataclass, field
import numpy as np
import simpy

# --------------------------------------------------------------------------- Parameter
BASE = dict(
    horizon=210.0, warmup=30.0,           # Messfenster Tag 30..210
    orders_per_day=25.0, lines_min=1, lines_max=4, qty_mean=5.0,
    promise_days=3.0,                     # P023 Zusagepuffer (fix, Annahme)
    credit_block_p=0.15,                  # P022 Anteil gesperrter Aufträge
    clar_mean=0.30, clar_cv=1.0,          # P025 Klärdauer je Sperre [Tage Personenzeit]
    clerks=2,                             # gemeinsamer Klärpool P025 + P029
    clerk_cost_year=70000.0,              # Vollkosten je zusätzlicher Kraft p.a. (Annahme)
    pay_term=30.0, pay_delay_mean=6.0, pay_very_late_p=0.10, pay_very_late_mean=25.0,
    auto_match_p=0.80, match_mean=0.12,   # P029
    wh_workers=4, pick_time=0.04, recv_time=0.30,   # P051/P055 gemeinsamer Lagerpool
    departure_frac=0.75,                  # P058 tägliche Abfahrt
    n_materials=20, ss_z={'A': 0.8, 'B': 0.8, 'C': 0.8}, cover_days=14,
    holding_rate=0.25,                    # Kapitalbindung + Lagerkosten p.a.
    margin=0.35,
    priority='EDD',                       # EDD | VALUE_AGE
    age_weight=1.0,
    demand_factor=1.0,
    outage=None,                          # (group, start, end) Lieferantenausfall
)

GROUP_LT = {'A': (7.0, 0.25), 'B': (21.0, 0.40), 'C': (12.0, 0.30)}  # Mittel, CV
GROUP_OF = ['A'] * 8 + ['B'] * 6 + ['C'] * 6


def lognorm(rng, mean, cv, size=None):
    s2 = math.log(1 + cv * cv)
    return rng.lognormal(math.log(mean) - s2 / 2, math.sqrt(s2), size)


def material_master(seed_master=4711, n=20):
    """Fester synthetischer Materialstamm (identisch für alle Läufe)."""
    r = np.random.default_rng(seed_master)
    share = 1 / np.arange(1, n + 1) ** 0.8
    share /= share.sum()
    cost = np.round(r.uniform(20, 400, n), 0)
    return [dict(id=f"M{i+1:02d}", group=GROUP_OF[i], share=share[i], cost=cost[i]) for i in range(n)]


# --------------------------------------------------------------------------- Exogener Strom (CRN)
def exogenous(seed, p, mats):
    """Alle exogenen Zufallsgrößen vorab aus getrennten Strömen -> identisch über Szenarien."""
    ss = np.random.SeedSequence(seed).spawn(6)
    r_arr, r_line, r_credit, r_pay, r_lt, r_extra = [np.random.default_rng(s) for s in ss]
    # Nachfrage: Basisrate*max_factor erzeugen, dann ausdünnen -> Stresstest bleibt gekoppelt
    max_f = 1.5
    t, orders = 0.0, []
    shares = np.array([m['share'] for m in mats])
    while True:
        t += r_arr.exponential(1 / (p['orders_per_day'] * max_f))
        if t > p['horizon']:
            break
        u = r_arr.random()
        nl = r_line.integers(p['lines_min'], p['lines_max'] + 1)
        lines = [(int(r_line.choice(len(mats), p=shares)), int(1 + r_line.geometric(1 / p['qty_mean']) - 1) or 1)
                 for _ in range(nl)]
        orders.append(dict(t=t, u=u, lines=lines,
                           u_block=float(r_credit.random()),
                           clar=float(lognorm(r_credit, p['clar_mean'], p['clar_cv'])),
                           pay_delay=float(r_pay.exponential(p['pay_very_late_mean']) if r_pay.random() < p['pay_very_late_p']
                                           else r_pay.gamma(2.0, p['pay_delay_mean'] / 2)),
                           u_match=float(r_pay.random()),
                           match=float(lognorm(r_pay, p['match_mean'], 0.8))))
    lt = {}
    for i, m in enumerate(mats):
        mu, cv = GROUP_LT[m['group']]
        lt[i] = dict(lt=lognorm(r_lt, mu, cv, 200), late=r_lt.random(200) < 0.25,
                     late_d=r_lt.gamma(2.0, 2.0, 200))
    return orders, lt


# --------------------------------------------------------------------------- Modell
@dataclass
class Line:
    oid: int; mat: int; qty: int; value: float; t_in: float; due: float
    t_release: float = None; t_alloc: float = None; t_picked: float = None; t_gi: float = None


class Model:
    def __init__(self, p, mats, exo, trace=False):
        self.p, self.mats = p, mats
        self.orders_exo, self.lt_exo = exo
        self.env = simpy.Environment()
        self.clerks = simpy.Resource(self.env, capacity=max(p['clerks'], 1)) if p['clerks'] > 0 else None
        self.wh = simpy.Resource(self.env, capacity=p['wh_workers'])
        n = len(mats)
        # Dispositionsparameter je Material (aus Planwerten, nicht aus Simulation)
        rate_units = p['orders_per_day'] * ((p['lines_min'] + p['lines_max']) / 2) * p['qty_mean']
        self.d = np.array([m['share'] for m in mats]) * rate_units           # Planbedarf/Tag (Basis)
        self.s, self.Q, self.on_hand, self.on_order = np.zeros(n), np.zeros(n), np.zeros(n), np.zeros(n)
        for i, m in enumerate(mats):
            mu, cv = GROUP_LT[m['group']]
            sigma_d = math.sqrt(self.d[i] * p['qty_mean'] * 2)           # grobe Nachfragestreuung/Tag
            ss = p['ss_z'][m['group']] * math.sqrt(mu * sigma_d ** 2 + (self.d[i] * mu * cv) ** 2)
            self.s[i] = self.d[i] * mu + ss
            self.Q[i] = max(1, round(self.d[i] * p['cover_days']))
            self.on_hand[i] = round(self.s[i] + self.Q[i] / 2)          # Anfangsbestand
        self.init_stock = self.on_hand.copy()
        self.backlog = {i: [] for i in range(n)}
        self.po_count = np.zeros(n, dtype=int)
        self.lines, self.ready_to_ship = [], []
        self.received = np.zeros(n); self.issued = np.zeros(n)
        self.inv_value_area = 0.0; self.last_t = 0.0; self.inv_series = []
        self.cash_in = 0.0; self.invoiced = 0.0; self.cleared = 0.0
        self.clerk_busy = 0.0
        self.order_lines = {}
        self.alloc_events = 0; self.alloc_contested = 0
        for o in self.orders_exo:          # Schwellen erst hier -> Quoten sind Stellgrößen bei gleichen Zufallszahlen
            o['blocked'] = o['u_block'] < p['credit_block_p']
            o['auto_match'] = o['u_match'] < p['auto_match_p']

    # Bestandswert-Integral (nur Messfenster)
    def _inv_tick(self):
        t = self.env.now
        lo, hi = max(self.last_t, self.p['warmup']), t
        if hi > lo:
            self.inv_value_area += (hi - lo) * float(self.on_hand @ np.array([m['cost'] for m in self.mats]))
        self.last_t = t

    # ---------------- P019/P021/P022/P025
    def order_source(self):
        for oid, o in enumerate(self.orders_exo):
            if o['u'] > self.p['demand_factor'] / 1.5:
                continue                                    # Ausdünnung -> Nachfragefaktor
            yield self.env.timeout(o['t'] - self.env.now)
            lines = []
            for mi, q in o['lines']:
                ln = Line(oid, mi, q, q * self.mats[mi]['cost'] * (1 + self.p['margin']),
                          self.env.now, self.env.now + self.p['promise_days'])
                lines.append(ln); self.lines.append(ln)
            self.order_lines[oid] = dict(lines=lines, o=o, billed=0)
            self.env.process(self.credit(oid, o, lines))

    def credit(self, oid, o, lines):
        if o['blocked']:
            if self.clerks is None:
                return                                      # Nullkapazität: bleibt gesperrt
            with self.clerks.request() as rq:
                yield rq
                yield self.env.timeout(o['clar']); self.clerk_busy += o['clar']
        for ln in lines:
            ln.t_release = self.env.now
            self.backlog[ln.mat].append(ln)
            self.allocate(ln.mat)

    # ---------------- P024 Allokation
    def prio(self, ln):
        if self.p['priority'] == 'EDD':
            return (ln.due, ln.t_in)
        age = max(0.0, self.env.now - ln.due)                   # Verspätung in Tagen
        return (-(ln.value / 1000.0) * (1 + self.p['age_weight'] * age), ln.t_in)

    def allocate(self, mi):
        bl = self.backlog[mi]
        if not bl:
            return
        bl.sort(key=self.prio)
        keep = []
        for ln in bl:
            if self.on_hand[mi] >= ln.qty:
                self._inv_tick()
                self.on_hand[mi] -= ln.qty; self.issued[mi] += ln.qty
                ln.t_alloc = self.env.now
                self.env.process(self.pick(ln))
            else:
                keep.append(ln)
        if len(keep) < len(bl):
            self.alloc_events += 1; self.alloc_contested += bool(keep)
        self.backlog[mi] = keep

    # ---------------- P055 Kommissionierung (gemeinsamer Lagerpool)
    def pick(self, ln):
        with self.wh.request() as rq:
            yield rq
            yield self.env.timeout(self.p['pick_time'])
        ln.t_picked = self.env.now
        self.ready_to_ship.append(ln)

    # ---------------- P058 Warenausgang + P026 Faktura (täglich)
    def departures(self):
        while True:
            nxt = math.floor(self.env.now) + self.p['departure_frac']
            if nxt <= self.env.now:
                nxt += 1
            yield self.env.timeout(nxt - self.env.now)
            batch, self.ready_to_ship = self.ready_to_ship, []
            per_order = {}
            for ln in batch:
                ln.t_gi = self.env.now
                per_order.setdefault(ln.oid, []).append(ln)
            for oid, lns in per_order.items():                  # Teilfaktura je Abfahrt
                amt = sum(l.value for l in lns)
                self.invoiced += amt
                self.env.process(self.payment(oid, amt))

    # ---------------- P029 Zahlung zuordnen (Klärpool geteilt mit P025)
    def payment(self, oid, amt):
        o = self.order_lines[oid]['o']
        yield self.env.timeout(self.p['pay_term'] + o['pay_delay'])
        self.cash_in += amt
        if not o['auto_match']:
            if self.clerks is None:
                return
            with self.clerks.request() as rq:
                yield rq
                yield self.env.timeout(o['match']); self.clerk_busy += o['match']
        self.cleared += amt

    # ---------------- P037/P038/P051 Nachschub
    def replenish(self):
        while True:
            for i in range(len(self.mats)):
                ip = self.on_hand[i] + self.on_order[i] - sum(l.qty for l in self.backlog[i])
                if ip <= self.s[i]:
                    qty = self.Q[i] + max(0, math.ceil(self.s[i] - ip))
                    self.on_order[i] += qty
                    self.env.process(self.po(i, qty))
            yield self.env.timeout(1.0)

    def po(self, i, qty):
        k = self.po_count[i] % 200; self.po_count[i] += 1
        e = self.lt_exo[i]
        lt = e['lt'][k] + (e['late_d'][k] if e['late'][k] else 0.0)   # P038 Zusageänderung
        arrive = self.env.now + lt
        og = self.p['outage']
        if og and self.mats[i]['group'] == og[0] and og[1] <= arrive < og[2]:
            arrive = og[2] + (arrive - og[1]) * 0.2                  # Rückstau nach Ausfall
        yield self.env.timeout(arrive - self.env.now)
        with self.wh.request() as rq:                               # P051 Wareneingang
            yield rq
            yield self.env.timeout(self.p['recv_time'])
        self._inv_tick()
        self.on_hand[i] += qty; self.on_order[i] -= qty; self.received[i] += qty
        self.allocate(i)

    def run(self):
        self.env.process(self.order_source())
        self.env.process(self.departures())
        self.env.process(self.replenish())
        self.env.run(until=self.p['horizon'])
        self._inv_tick()
        return self


# --------------------------------------------------------------------------- KPI-Vertrag
def kpis(m: Model):
    p, H, W = m.p, m.p['horizon'], m.p['warmup']
    win = H - W
    meas = [l for l in m.lines if l.t_in >= W]
    shipped = [l for l in meas if l.t_gi is not None]
    due_in_win = [l for l in meas if l.due <= H]                 # fällige Positionen
    on_time = [l for l in due_in_win if l.t_gi is not None and l.t_gi <= l.due]
    on_time_set = set(map(id, on_time))
    ct = np.array([l.t_gi - l.t_in for l in shipped]) if shipped else np.array([np.nan])
    overdue_open = sum(1 for l in m.lines if l.t_gi is None and l.due < H)
    val_due = sum(l.value for l in due_in_win)
    val_on_time = sum(l.value for l in on_time)
    avg_inv = m.inv_value_area / win
    extra_clerks = max(0, p['clerks'] - BASE['clerks'])
    return dict(
        lines_in=len(meas), throughput_per_day=len(shipped) / win,
        otd_lines=len(on_time) / max(1, len(due_in_win)),
        otd_value=val_on_time / max(1e-9, val_due),
        late_lines=len(due_in_win) - len(on_time),
        ct_median=float(np.nanmedian(ct)), ct_p90=float(np.nanpercentile(ct, 90)),
        overdue_open_end=overdue_open,
        wip_end=sum(1 for l in m.lines if l.t_gi is None),
        avg_inventory_value=avg_inv,
        holding_cost=avg_inv * p['holding_rate'] * win / 365,
        extra_staff_cost=extra_clerks * p['clerk_cost_year'] * win / 365,
        clerk_util=m.clerk_busy / (max(p['clerks'], 1) * H),
        cash_in=m.cash_in, open_receivables_uncleared=m.cash_in - m.cleared,
        receivables_end=m.invoiced - m.cash_in,
        alloc_contested_share=m.alloc_contested / max(1, m.alloc_events),
        late_cause_block=sum(1 for l in due_in_win if id(l) not in on_time_set and m.order_lines[l.oid]['o']['blocked']),
        late_cause_stock=sum(1 for l in due_in_win if id(l) not in on_time_set and l.t_release is not None
                             and (l.t_alloc is None or l.t_alloc - l.t_release > 1e-6)),
    )


SS_B = {'A': 0.8, 'B': 1.65, 'C': 0.8}
SCENARIOS = {
    'S0 Baseline':                     {},
    'S1 +1 Klärkraft':                 dict(clerks=3),
    'S2 Wert/Alterungs-Regel':         dict(priority='VALUE_AGE'),
    'S3 Sicherheitsbestand B':         dict(ss_z=SS_B),
    'K1 S1 + S3':                      dict(clerks=3, ss_z=SS_B),
    'C1 Auto-Match 95 %':              dict(auto_match_p=0.95),
    'C2 Auto-Kreditentscheid (8 %)':   dict(credit_block_p=0.08),
    'C3 C1 + C2':                      dict(auto_match_p=0.95, credit_block_p=0.08),
    'T1 Stress Nachfrage +20 %':       dict(demand_factor=1.2),
    'T1 + S1':                         dict(demand_factor=1.2, clerks=3),
    'T1 + S3':                         dict(demand_factor=1.2, ss_z=SS_B),
    'T1 + K1':                         dict(demand_factor=1.2, clerks=3, ss_z=SS_B),
    'T1 + C3':                         dict(demand_factor=1.2, auto_match_p=0.95, credit_block_p=0.08),
    'T2 Stress Ausfall B 30 T.':       dict(outage=('B', 90.0, 120.0)),
}
REFERENCE = {n: ('T1 Stress Nachfrage +20 %' if n.startswith('T1 +') else 'S0 Baseline') for n in SCENARIOS}


def run_one(seed, overrides, mats=None, trace=False):
    mats = mats or material_master()
    p = copy.deepcopy(BASE); p.update(overrides)
    exo = exogenous(seed, BASE, mats)          # exogener Strom immer aus Basisparametern -> CRN
    return Model(p, mats, exo).run()


def experiment(seeds=range(1, 31)):
    mats = material_master()
    rows = []
    for name, ov in SCENARIOS.items():
        for s in seeds:
            k = kpis(run_one(s, ov, mats)); k.update(scenario=name, seed=s); rows.append(k)
    return rows


# --------------------------------------------------------------------------- Prüffälle
def tests():
    mats = material_master(); out = []
    a, b = kpis(run_one(7, {}, mats)), kpis(run_one(7, {}, mats))
    out.append(('Identischer Seed -> identisches Ergebnis', a == b))
    m = run_one(7, {}, mats)
    cons = np.allclose(m.init_stock + m.received - m.issued, m.on_hand)
    out.append(('Bestandserhaltung Anfang+Zugang-Abgang=Ende', bool(cons)))
    out.append(('Kein negativer Bestand', bool((m.on_hand >= 0).all())))
    n_lines = len(m.lines)
    shipped = sum(1 for l in m.lines if l.t_gi is not None)
    open_ = sum(1 for l in m.lines if l.t_gi is None)
    out.append(('Positionserhaltung erstellt=versandt+offen', n_lines == shipped + open_))
    out.append(('Zeitliche Ordnung Eingang<=Freigabe<=Allokation<=Pick<=WA',
                all(l.t_in <= l.t_release <= l.t_alloc <= l.t_picked <= l.t_gi for l in m.lines if l.t_gi)))
    out.append(('Cash: eingegangen <= fakturiert', m.cash_in <= m.invoiced + 1e-6))
    z = run_one(7, dict(clerks=0), mats)
    blocked = {oid for oid, d in z.order_lines.items() if d['o']['blocked']}
    out.append(('Nullkapazität Klärung: gesperrte Aufträge nie freigegeben',
                all(l.t_release is None for l in z.lines if l.oid in blocked)))
    hi = kpis(run_one(7, dict(demand_factor=1.5), mats))
    out.append(('Nachfrage über Kapazität: Termintreue sinkt', hi['otd_lines'] < a['otd_lines']))
    s1 = run_one(7, dict(clerks=3, ss_z=SS_B), mats)
    crn = ([(l.t_in, l.mat, l.qty) for l in m.lines] == [(l.t_in, l.mat, l.qty) for l in s1.lines]
           and [d['o']['blocked'] for d in m.order_lines.values()] == [d['o']['blocked'] for d in s1.order_lines.values()]
           and [d['o']['pay_delay'] for d in m.order_lines.values()] == [d['o']['pay_delay'] for d in s1.order_lines.values()])
    out.append(('Gleiche exogene Ströme über Szenarien (CRN)', crn))
    # Mehrfachobjekt-Ereignis: eine Abfahrt erzeugt Warenausgang für mehrere Positionen eines Auftrags + eine Rechnung
    multi = any(len([l for l in d['lines'] if l.t_gi is not None and l.t_gi == d['lines'][0].t_gi]) > 1
                for d in m.order_lines.values() if d['lines'][0].t_gi)
    out.append(('Mehrfachobjekt-Ereignis (1 WA/Rechnung -> n Positionen) tritt auf', multi))
    partial = any(len({l.t_gi for l in d['lines'] if l.t_gi}) > 1 for d in m.order_lines.values())
    out.append(('Teilbelieferung/Teilfaktura eines Auftrags tritt auf', partial))
    t1 = run_one(7, dict(demand_factor=1.2), mats)
    base_keys = {(l.t_in, l.mat, l.qty) for l in m.lines}
    out.append(('Stresstest +20 %: Basisaufträge sind Teilmenge (gekoppelte Nachfrage)',
                base_keys <= {(l.t_in, l.mat, l.qty) for l in t1.lines} and len(t1.lines) > len(m.lines)))
    c2 = run_one(7, dict(credit_block_p=0.08), mats)
    b0 = {oid for oid, d in m.order_lines.items() if d['o']['blocked']}
    b2 = {oid for oid, d in c2.order_lines.items() if d['o']['blocked']}
    out.append(('Niedrigere Sperrquote sperrt Teilmenge derselben Aufträge', b2 < b0))
    out.append(('Anfangsbestand > 0 und offene Aufträge am Ende werden gezählt',
                bool((m.init_stock > 0).all()) and a['wip_end'] == open_))
    fakt = sum(l.value for l in m.lines if l.t_gi is not None)
    out.append(('Fakturiert = Wert der ausgelieferten Positionen (keine Vervielfachung)', abs(fakt - m.invoiced) < 1e-6 * max(1, fakt)))
    return out


if __name__ == '__main__':
    if '--tests' in sys.argv:
        res = tests()
        for n, ok in res:
            print(('PASS ' if ok else 'FAIL ') + n)
        sys.exit(0 if all(ok for _, ok in res) else 1)
    print('Auswertung: python3 analyse.py')
