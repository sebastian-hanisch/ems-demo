"""Zahlen aus README ("Was der Vergleich misst") und App: Greedy-Wahl, HQM-Suche, bester Plan und bester Plan ohne Belegung an 200 Zufallsgebieten."""

import itertools

import numpy as np
import pytest

from ems_evaluation import hqm_summary, naive_self_assessed_art
from ems_hqm import solve_hqm
from ems_location import greedy_mclp, hqm_objective, local_search
from ems_metaheuristics import ant_colony_optimization, genetic_algorithm
from ems_model import generate_candidate_sites, generate_demand_points, scale_demand_to_utilization

MU = 2.0                                   # mittlere Einsatzdauer 0,5 h (Voreinstellung)
LASTEN = (0.25, 0.5, 0.75)
SEEDS = range(200)
PLAENE = list(itertools.combinations(range(10), 4))


@pytest.fixture(scope="module")
def messung():
    zeilen = {u: [] for u in LASTEN}
    ohne_zusatz = 0
    for seed in SEEDS:
        punkte, relativ = generate_demand_points(12, 2, 0.5, seed)
        kandidaten = generate_candidate_sites(10, seed, punkte)
        abstand = np.linalg.norm(punkte[:, None, :] - kandidaten[None, :, :], axis=2)
        ohne_belegung = min(PLAENE, key=lambda p: float((abstand[:, list(p)].min(axis=1) * relativ).sum()))

        gedeckt, leer = np.zeros(12, dtype=bool), False
        for c in greedy_mclp(kandidaten, punkte, relativ, 4, 4.0):
            leer = leer or not ((abstand[:, c] <= 4.0) & ~gedeckt).any()
            gedeckt |= abstand[:, c] <= 4.0
        ohne_zusatz += leer

        for u in LASTEN:
            gewicht = scale_demand_to_utilization(relativ, u, 4, MU)
            greedy = greedy_mclp(kandidaten, punkte, gewicht, 4, 4.0)
            suche, _ = local_search(greedy, kandidaten, punkte, gewicht, MU)
            ziel = {p: hqm_objective(list(p), kandidaten, punkte, gewicht, MU) for p in PLAENE}
            m_g = hqm_summary(solve_hqm(kandidaten[greedy], punkte, gewicht, MU), gewicht, 4.0)
            m_s = hqm_summary(solve_hqm(kandidaten[suche], punkte, gewicht, MU), gewicht, 4.0)
            selbst = naive_self_assessed_art(greedy, kandidaten, punkte, gewicht)
            z_g, z_s, z_o, best = ziel[tuple(sorted(greedy))], ziel[tuple(sorted(suche))], ziel[ohne_belegung], min(ziel.values())
            zeilen[u].append((
                (z_g - z_s) / z_g * 100,
                (z_o - best) / z_o * 100,
                z_s <= best + 1e-9,
                m_s["coverage_pct"] - m_g["coverage_pct"],
                (m_g["art_served"] - selbst) / selbst * 100,
            ))
    return {u: np.array(z, dtype=float) for u, z in zeilen.items()}, ohne_zusatz


@pytest.mark.parametrize("u, suche, belegung, gefunden, weniger, delta, optimismus", [
    (0.25, 14.3, 1.4, 193, 59, 1.9, 35.7),
    (0.5, 13.8, 5.1, 199, 42, 4.0, 67.2),
    (0.75, 14.6, 7.8, 198, 30, 4.3, 88.0),
])
def test_zahlen_aus_readme_und_app(messung, u, suche, belegung, gefunden, weniger, delta, optimismus):
    z = messung[0][u]
    assert z.shape == (200, 5)
    assert np.median(z[:, 0]) == pytest.approx(suche, abs=0.1)
    assert np.median(z[:, 1]) == pytest.approx(belegung, abs=0.1)
    assert int(z[:, 2].sum()) == gefunden
    assert int((z[:, 3] < -1e-9).sum()) == weniger
    assert np.median(z[:, 3]) == pytest.approx(delta, abs=0.1)
    assert np.median(z[:, 4]) == pytest.approx(optimismus, abs=0.1)


def test_greedy_hat_oft_ein_fahrzeug_ohne_zusatzabdeckung(messung):
    assert messung[1] == 162


@pytest.mark.parametrize("u, hilfetext", [(0.25, 16), (0.75, 45)])
def test_preset_hilfetexte(u, hilfetext):
    punkte, relativ = generate_demand_points(12, 2, 0.5, 42)
    kandidaten = generate_candidate_sites(10, 42, punkte)
    gewicht = scale_demand_to_utilization(relativ, u, 4, MU)
    greedy = greedy_mclp(kandidaten, punkte, gewicht, 4, 4.0)
    real = hqm_summary(solve_hqm(kandidaten[greedy], punkte, gewicht, MU), gewicht, 4.0)["art_served"]
    selbst = naive_self_assessed_art(greedy, kandidaten, punkte, gewicht)
    assert round((real - selbst) / selbst * 100) == hilfetext


@pytest.mark.parametrize("fahrzeuge, kandidaten_zahl, punkte_zahl, schwerpunkte, konz, seed, last, schwelle", [
    (4, 10, 12, 2, 0.5, 42, 0.25, 4.0),
    (4, 10, 12, 2, 0.5, 42, 0.75, 4.0),
    (6, 14, 18, 3, 0.4, 7, 0.7, 3.5),
])
def test_einsatzdauer_aendert_keine_ergebnisse(fahrzeuge, kandidaten_zahl, punkte_zahl, schwerpunkte, konz, seed, last, schwelle):
    """Hilfetext des Reglers: bei fester Ziel-Auslastung bleiben Standorte und Kennzahlen gleich, an den Reglergrenzen 0,1 und 2,0 Stunden."""
    def lauf(dauer):
        mu = 1.0 / dauer
        punkte, relativ = generate_demand_points(punkte_zahl, schwerpunkte, konz, seed)
        kandidaten = generate_candidate_sites(kandidaten_zahl, seed, punkte)
        gewicht = scale_demand_to_utilization(relativ, last, fahrzeuge, mu)
        greedy = greedy_mclp(kandidaten, punkte, gewicht, fahrzeuge, schwelle)
        suche, _ = local_search(greedy, kandidaten, punkte, gewicht, mu)
        ga = genetic_algorithm(kandidaten, punkte, gewicht, mu, fahrzeuge, seed)[0]
        aco = ant_colony_optimization(kandidaten, punkte, gewicht, mu, fahrzeuge, seed)[0]
        plaene = [sorted(int(i) for i in p) for p in (greedy, suche, ga, aco)]
        werte = []
        for p in (greedy, suche):
            m = hqm_summary(solve_hqm(kandidaten[p], punkte, gewicht, mu), gewicht, schwelle)
            werte += [m["art_served"], m["coverage_pct"], m["p_loss"], *m["workload"]]
        return plaene, np.array(werte)

    plaene_kurz, werte_kurz = lauf(0.1)
    plaene_lang, werte_lang = lauf(2.0)
    assert plaene_kurz == plaene_lang
    assert werte_kurz == pytest.approx(werte_lang, rel=1e-8)
