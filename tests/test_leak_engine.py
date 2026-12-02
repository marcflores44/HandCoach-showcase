"""Leak engine on synthetic data: candidates vs. the player pool, solver confirmation on a random sample."""
import sqlite3

import pandas as pd

import leak_engine as PL


def _con():
    con = sqlite3.connect(":memory:")
    con.executescript("CREATE TABLE leak_sample (hand_id TEXT, spot TEXT, ts TEXT, PRIMARY KEY (hand_id, spot));"
                      "CREATE TABLE solver_sample (hand_id TEXT PRIMARY KEY);")
    return con


def _df(hero_acts, pool_acts, spot="river|srp|oop|call|apuesta_l"):
    st, pot, ip, pfa, fc = spot.split("|")
    rows = []
    for i, (a, hc) in enumerate(hero_acts):
        rows.append(dict(hand_id=f"h{i}", player="hero", hero=1, date=f"2026-01-{1 + i % 28:02d}", street=st, k=1,
                         pot=pot, ip=int(ip == "ip"), pfa=int(pfa == "agr"), multi=0, facing=fc, act=a, hcat=hc))
    for i, a in enumerate(pool_acts):
        rows.append(dict(hand_id=f"p{i}", player=f"v{i % 7}", hero=0, date="2026-01-01", street=st, k=1, pot=pot,
                         ip=int(ip == "ip"), pfa=int(pfa == "agr"), multi=0, facing=fc, act=a, hcat=""))
    d = pd.DataFrame(rows)
    d["spot"] = PL.spot_key(d)
    return d


def _solved(loss_by_hand):
    def get(hid):
        if hid not in loss_by_hand:
            return None
        loss, best = loss_by_hand[hid]
        return {"status": "hecho", "data": {"decisiones": [
            {"calle": "river", "camino": [0], "perdida_bb": loss, "mejor": best, "hiciste": "Pagar",
             "precision": {"tipo": "exacto"}}]}}
    return get


def test_candidate_only_with_a_reliable_difference():
    """Calls 70 % vs 40 % for the pool, with enough sample: candidate. Same frequency or too few hands: nothing."""
    hero = [("call", "media")] * 49 + [("fold", "nada")] * 21
    c = PL.candidates(_df(hero, ["call"] * 80 + ["fold"] * 120))
    assert len(c) == 1 and c[0].act == "call" and c[0].more and c[0].n == 70
    assert not PL.candidates(_df([("call", "media")] * 28 + [("fold", "nada")] * 42, ["call"] * 80 + ["fold"] * 120))
    assert not PL.candidates(_df(hero[:20] + hero[-8:], ["call"] * 80 + ["fold"] * 120))


def test_solver_decides_with_a_random_sample():
    """5 random hands decide when the result is clear; doubtful spots ask for 3 more (up to 12). Hands sent to the
    solver for other reasons (e.g. because they lost a lot) do not count, so the cost is not inflated."""
    con = _con()
    spot = "river|srp|oop|call|apuesta_l"
    d = _df([("call", "media")] * 49 + [("fold", "nada")] * 21, ["call"] * 80 + ["fold"] * 120)
    cand = PL.candidates(d)[0]
    res0 = PL.confirm(con, d, spot, lambda h: None)
    assert res0["estado"] == "revisando" and PL.need(res0) == PL.MIN_SOLVED
    ids = [h for h, _ in PL.pick_for_solver(con, [(cand, res0)], n=12, seed=1)]
    assert len(ids) == PL.MIN_SOLVED
    get = _solved({**{h: (1.4, "Fold") for h in ids[:4]}, ids[4]: (0.0, "Pagar"), "h69": (25.0, "Fold")})
    PL.mark_sample(con, spot, ids)
    r = PL.confirm(con, d, spot, get)
    assert r["estado"] == "confirmado" and r["solved"] == 5                   # h69 is not in the sample
    assert r["cost"] == round(4 * 1.4 / 5 * 70, 1)                           # mean EV loss x decisions in the spot
    assert PL.confirm(con, d, spot, _solved({h: (0.0, "Pagar") for h in ids}))["estado"] == "bien"
    dud = PL.confirm(con, d, spot, _solved({**{h: (0.0, "Pagar") for h in ids[:4]}, ids[4]: (2.0, "Fold")}))
    assert dud["estado"] == "revisando" and PL.need(dud) == PL.STEP
    assert PL.case_text(r["cases"][0])[0] == "Con mano media, foldea"
