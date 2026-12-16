# Company-Twin-Prototyp (SYNTHETISCH)

Alle Parameter sind ausgedacht. Die Ergebnisse sind Aussagen über das Modell, keine Prognose für ein Unternehmen.

| Datei | Inhalt |
|---|---|
| company_twin_sim.py | Simulator; Parameter im Block BASE, Szenarien in SCENARIOS |
| analyse.py | alle 14 Szenarien x 30 Seeds, gepaarte Differenzen, 95-%-KI (ca. 2 Minuten) |
| robustheit.py | Gegenprobe mit doppeltem Messfenster und anderen Seeds |
| prozessvertraege_P022-P058.yaml | zehn Prozessverträge mit allen Pflichtfeldern (Quellfelder = Sollvorschlag) |
| sim_results_summary.csv | Mittelwerte und Intervalle je Szenario |
| sim_results_raw.csv | ein Datensatz je Szenario und Seed |

Benötigt: Python 3 mit simpy, numpy, pandas, scipy, pyyaml.

    python3 company_twin_sim.py --tests   # 15 Prüffälle
    python3 analyse.py                    # Ergebnisse neu erzeugen
    python3 robustheit.py

Zeiteinheit sind Kalendertage bei durchgehendem Betrieb (kein Schichtkalender).
Kosten werden einheitlich als Jahreswert x Tage / 365 umgelegt.
