"""Motor de leaks postflop (01/12): cada decisión por separado, candidatos por frecuencia y confirmación con el solver.

Por qué existe: el Leak Finder de siempre compara lo que GANAS con lo que ganan tus rivales en la misma situación.
Eso mide resultados, no decisiones, y en postflop mezcla la suerte con los errores. Este motor separa tres cosas:

1. QUÉ HACES (`pdec`): una fila por cada decisión postflop de cada jugador, con su contexto (calle, tipo de bote,
   posición, quién abrió, a qué apuesta te enfrentas, qué hiciste, tamaño) y, para ti, la fuerza de tu mano en
   cuatro grupos sencillos. Solo hechos del historial, sin interpretar intenciones.
2. DÓNDE PUEDE HABER UN LEAK (`candidates`): situaciones concretas en las que repites una jugada con una frecuencia
   muy distinta a la de tus rivales en exactamente la misma situación. Es solo un indicio: que la población de NL5
   haga otra cosa no significa que tú lo hagas mal.
3. SI ES UN LEAK DE VERDAD (`confirm`): el solver revisa una muestra al azar de tus manos de esa situación. El leak
   se confirma solo si la pérdida de EV media (mejor jugada del solver menos la tuya, con las estrategias mixtas a 0)
   es relevante y fiable. El coste se estima con esa pérdida, nunca con lo que ganaste o perdiste en la mano.

La muestra del solver tiene que ser al azar dentro de la situación (tabla `leak_sample`): si se usaran las manos que
el jugador mandó al solver porque perdió mucho, la pérdida media saldría inflada.
"""

# Extracto de HandCoach AI (analyzer/postleak.py). Aquí solo está el motor: candidatos, confirmación con el solver,
# muestreo y textos. En la app, la tabla de decisiones `pdec` sale del parser de historiales de PokerStars y
# `gto_get(hand_id)` devuelve la solución del solver propio para esa mano.

from __future__ import annotations

import math
import random
from dataclasses import dataclass

import pandas as pd

HCAT = ["fuerte", "media", "proyecto", "nada"]
HCAT_ES = {"fuerte": "mano fuerte", "media": "mano media", "proyecto": "proyecto", "nada": "nada"}
_STRONG = {"Trío", "Escalera", "Color", "Full", "Póker", "Escalera de color", "Doble pareja", "Overpair"}
_GOOD_KICK = set("AKQJT")


# ---------------------------------------------------------------- situaciones
FACING_ES = {"nada": "", "apuesta_s": "frente a apuesta pequeña", "apuesta_m": "frente a apuesta media",
             "apuesta_l": "frente a apuesta grande", "subida": "frente a una subida"}
STREET_ES = {"flop": "Flop", "turn": "Turn", "river": "River"}
ACT_ES = {"check": "pasar", "bet": "apostar", "call": "pagar", "raise": "subir", "fold": "foldear"}
ACT_VERB = {"check": "Pasas", "bet": "Apuestas", "call": "Pagas", "raise": "Subes", "fold": "Foldeas"}


def spot_key(d: pd.DataFrame) -> pd.Series:
    if d.empty:
        return pd.Series([], dtype=object, index=d.index)
    return pd.Series([f"{a}|{b}|{'ip' if c == 1 else 'oop'}|{'agr' if e == 1 else 'call'}|{f}" for a, b, c, e, f in
                      zip(d.street, d.pot, d.ip, d.pfa, d.facing)], index=d.index, dtype=object)


def spot_name(key: str) -> str:
    """«River · SRP · fuera de posición · pagaste preflop · frente a apuesta grande»."""
    st, pot, ip, pfa, fc = key.split("|")
    parts = [STREET_ES[st], "SRP" if pot == "srp" else "bote de 3bet", "en posición" if ip == "ip" else
             "fuera de posición", "abriste tú" if pfa == "agr" else "pagaste preflop"]
    if fc == "nada":
        parts.append("primero en apostar" if ip == "oop" else "te pasan")
    else:
        parts.append(FACING_ES[fc])
    return " · ".join(parts)


def spot_title(key: str) -> str:
    """Nombre corto en lenguaje de póker: «Seguir apostando el turn en posición · SRP»."""
    st, pot, ip, pfa, fc = key.split("|")
    calle = {"flop": "el flop", "turn": "el turn", "river": "el river"}[st]
    pos = "en posición" if ip == "ip" else "fuera de posición"
    if fc == "nada":
        if pfa == "agr":
            t = f"Cbet en el flop {pos}" if st == "flop" else f"Seguir apostando {calle} {pos}"
        else:
            t = f"Apostar {calle} cuando te pasan" if ip == "ip" else f"Apostar primero en {calle} (donk)"
    elif fc == "subida":
        t = f"Frente a una subida en {calle} ({pos})"
    else:
        t = f"Defender {calle} {pos} " + {"apuesta_s": "contra apuesta pequeña", "apuesta_m": "contra apuesta media",
                                          "apuesta_l": "contra apuesta grande"}[fc]
    return f"{t} · {'SRP' if pot == 'srp' else 'bote de 3bet'}"


def options(facing: str) -> list[str]:
    return ["check", "bet"] if facing == "nada" else ["fold", "call", "raise"]


# ---------------------------------------------------------------- 2. candidatos
MIN_N = 30            # tus decisiones mínimas en la situación
MIN_Z = 2.6           # misma barra que el Leak Finder para «fiable» (con ~100 situaciones, pocos falsos positivos)
MIN_DIFF = 0.08       # 8 puntos de diferencia como mínimo: menos no merece la noche del solver


@dataclass
class Candidate:
    spot: str
    act: str              # la jugada que repites más (o menos) que tus rivales
    more: bool            # True: la haces más que ellos
    n: int                # tus decisiones en la situación
    n_act: int            # cuántas veces hiciste `act`
    freq: float           # tu frecuencia de `act` (0–1)
    ref: float            # la de tus rivales
    n_ref: int
    z: float
    by_hcat: dict         # {grupo: (veces que hiciste act, decisiones)} con tu fuerza de mano
    ids: list             # tus manos de la situación (las más recientes primero)

    @property
    def name(self) -> str:
        return spot_name(self.spot)

    @property
    def short(self) -> str:
        return spot_title(self.spot)

    @property
    def title(self) -> str:
        """«Foldeas más que tus rivales» (en la situación)."""
        return f"{ACT_VERB[self.act]} {'más' if self.more else 'menos'} que tus rivales"

    @property
    def weight(self) -> float:
        """Para ordenar y repartir la noche del solver: decisiones afectadas por la diferencia."""
        return self.n * abs(self.freq - self.ref)


def _z(k1: int, n1: int, k2: int, n2: int) -> float:
    p1, p2 = k1 / n1, k2 / n2
    p = (k1 + k2) / (n1 + n2)
    se = math.sqrt(max(p * (1 - p) * (1 / n1 + 1 / n2), 1e-12))
    return (p1 - p2) / se


def candidates(d: pd.DataFrame, min_n: int = MIN_N, min_z: float = MIN_Z) -> list[Candidate]:
    """Situaciones en las que tu frecuencia de una jugada se aleja mucho de la de tus rivales (solo indicios)."""
    if d.empty:
        return []
    H, P = d[d.hero == 1], d[d.hero == 0]
    out = []
    for spot, g in H.groupby("spot"):
        n = len(g)
        if n < min_n:
            continue
        r = P[P.spot == spot]
        if len(r) < 2 * min_n:
            continue
        best = None
        fc = spot.rsplit("|", 1)[1]
        for act in (["bet"] if fc == "nada" else options(fc)):   # pasar menos = apostar más: se dice una vez
            k1, k2 = int((g.act == act).sum()), int((r.act == act).sum())
            z = _z(k1, n, k2, len(r))
            # a igual diferencia (pagar más = foldear menos) se dice lo que haces de más
            if abs(z) >= min_z and abs(k1 / n - k2 / len(r)) >= MIN_DIFF and (
                    best is None or (round(abs(z), 6), z > 0) > (round(abs(best[1]), 6), best[1] > 0)):
                best = (act, z, k1, k2)
        if not best:
            continue
        act, z, k1, k2 = best
        bh = {c: (int(((g.hcat == c) & (g.act == act)).sum()), int((g.hcat == c).sum())) for c in HCAT}
        out.append(Candidate(spot, act, z > 0, n, k1, k1 / n, k2 / len(r), len(r), round(z, 2),
                             {c: v for c, v in bh.items() if v[1]},
                             g.sort_values("date", ascending=False).hand_id.tolist()))
    out.sort(key=lambda c: c.weight, reverse=True)
    return out


# ---------------------------------------------------------------- 3. confirmación con el solver
# Un usuario normal resuelve unas 15 manos al día, así que el solver se gasta con cuidado: solo en las TOP
# situaciones candidatas que más decisiones mueven, se decide con MIN_SOLVED manos si el resultado ya está claro y
# solo las dudosas piden más (de 3 en 3, hasta MAX_SOLVED).
TOP = 3               # candidatos que se revisan a la vez
MIN_SOLVED = 5        # manos revisadas para poder decidir si está claro
MAX_SOLVED = 12       # si con 12 no está claro, se descarta (no se puede afirmar)
STEP = 3              # cuántas más se piden a la vez cuando aún está dudoso
LOSS_MIN = 0.5        # pérdida media mínima por decisión (bb) para que sea un leak que merezca la pena
LOSS_OK = 0.15        # por debajo: lo haces bien en esa situación
STATES = ("confirmado", "bien", "descartado", "revisando")


def solver_decision(gto_data: dict | None, street: str, k: int) -> dict | None:
    """La decisión del solver que corresponde a tu acción número `k` de la calle (None si el solver no la siguió)."""
    for dec in (gto_data or {}).get("decisiones") or []:
        if dec.get("calle") == street and len(dec.get("camino") or []) == k:
            return dec
    return None


def sample_ids(con, spot: str) -> set[str]:
    """Manos elegidas al azar para esta situación + la muestra al azar general de Seguimiento (también sin sesgo)."""
    ids = {r[0] for r in con.execute("SELECT hand_id FROM leak_sample WHERE spot=?", (spot,))}
    return ids | {r[0] for r in con.execute("SELECT hand_id FROM solver_sample")}


def mark_sample(con, spot: str, ids: list[str]) -> None:
    from datetime import datetime
    ts = datetime.now().isoformat(timespec="seconds")
    con.executemany("INSERT OR IGNORE INTO leak_sample VALUES (?,?,?)", [(i, spot, ts) for i in ids])
    con.commit()


def _mean_ci(xs: list[float], seed: int = 0) -> tuple[float, float, float]:
    """Media e intervalo del 90 % por bootstrap (las pérdidas no siguen una normal: muchos 0 y alguna grande)."""
    if not xs:
        return 0.0, 0.0, 0.0
    m = sum(xs) / len(xs)
    rnd = random.Random(seed)
    bs = sorted(sum(rnd.choice(xs) for _ in xs) / len(xs) for _ in range(400))
    return m, bs[int(0.05 * len(bs))], bs[int(0.95 * len(bs)) - 1]


def confirm(con, d: pd.DataFrame, spot: str, gto_get) -> dict:
    """Lo que dice el solver de tus decisiones en la situación, solo con las manos de la muestra al azar.

    estado: «confirmado» (pierdes EV de forma fiable) · «bien» (el solver juega como tú) · «revisando» (faltan
    manos o aún está dudoso) · «descartado» (con MAX_SOLVED manos no se puede afirmar que te cueste EV)."""
    H = d[(d.hero == 1) & (d.spot == spot)]
    ids = sample_ids(con, spot)
    rows, pending = [], 0
    for r in H[H.hand_id.isin(ids)].itertuples():
        g = gto_get(r.hand_id)
        if g and g.get("status") in ("cola", "calculando"):
            pending += 1
        if not g or g.get("status") != "hecho":
            continue
        dec = solver_decision(g.get("data"), r.street, int(r.k))
        if dec is None:
            continue
        rows.append({"hand_id": r.hand_id, "act": r.act, "hcat": r.hcat, "loss": float(dec.get("perdida_bb") or 0),
                     "best": dec.get("mejor"), "did": dec.get("hiciste"), "exact": dec["precision"]["tipo"] == "exacto"})
    n_dec = len(H)
    out = {"spot": spot, "n": n_dec, "solved": len(rows), "rows": rows, "pending": pending, "estado": "revisando",
           "cases": []}
    if len(rows) < MIN_SOLVED:
        return out
    m, lo, hi = _mean_ci([x["loss"] for x in rows])
    out.update(loss=round(m, 2), lo=round(lo, 2), hi=round(hi, 2), cost=round(m * n_dec, 1),
               errors=sum(1 for x in rows if x["loss"] >= 1.0), cases=cases(rows))
    if m >= LOSS_MIN and lo >= LOSS_MIN / 2:
        out["estado"] = "confirmado"
    elif m <= LOSS_OK and hi <= 2 * LOSS_OK:
        out["estado"] = "bien"
    elif len(rows) >= MAX_SOLVED:
        out["estado"] = "descartado"
    return out


def need(res: dict) -> int:
    """Cuántas manos más hay que mandar al solver para esta situación (0 si ya está decidida o hay de sobra en cola)."""
    if res["estado"] != "revisando":
        return 0
    have = res["solved"] + res["pending"]
    target = MIN_SOLVED if res["solved"] < MIN_SOLVED else min(MAX_SOLVED, res["solved"] + STEP)
    return max(0, target - have)


def pick_for_solver(con, plan: list[tuple["Candidate", dict]], n: int, eligible=None, seed: int | None = None,
                    done: set[str] | None = None, top: int = TOP) -> list[tuple[str, str]]:
    """(hand_id, situación) para el solver: solo las TOP situaciones aún sin decidir, al azar dentro de cada una (sin
    mirar si ganaste o perdiste la mano), lo justo para poder decidir."""
    rnd = random.Random(seed)
    done = done or set()
    picked: list[tuple[str, str]] = []
    used: set[str] = set()
    for c, res in [(c, r) for c, r in plan if r["estado"] == "revisando"][:top]:
        k = need(res)
        smp = sample_ids(con, c.spot)
        ids = [i for i in dict.fromkeys(c.ids) if i not in done and i not in smp]
        rnd.shuffle(ids)
        while k > 0 and ids and len(picked) < n:
            i = ids.pop()
            if i in used or (eligible and not eligible(i)):
                continue
            picked.append((i, c.spot))
            used.add(i)
            k -= 1
    return picked


def cases(rows: list[dict], k: int = 3) -> list[dict]:
    """Dónde se concentra la pérdida: por (lo que hiciste, fuerza de tu mano). Lo que hace el solver en su lugar es
    la jugada más repetida como «mejor» en ese grupo."""
    grp: dict[tuple, list[dict]] = {}
    for x in rows:
        grp.setdefault((x["act"], x["hcat"]), []).append(x)
    tot = sum(x["loss"] for x in rows) or 1.0
    out = []
    for (act, hc), xs in grp.items():
        loss = sum(x["loss"] for x in xs)
        if loss <= 0:
            continue
        bests = [x["best"] for x in xs if x["loss"] > 0 and x["best"]]
        out.append({"act": act, "hcat": hc, "n": len(xs), "k": len(bests), "loss": round(loss / len(xs), 2),
                    "share": round(loss / tot, 2), "best": max(set(bests), key=bests.count) if bests else None,
                    "ids": [x["hand_id"] for x in sorted(xs, key=lambda x: -x["loss"])]})
    out.sort(key=lambda c: -c["share"])
    return out[:k]


# ---------------------------------------------------------------- textos
_PAST = {"bet": "Apostaste", "check": "Pasaste", "call": "Pagaste", "fold": "Foldeaste", "raise": "Subiste"}
_ACT_OF = {"Pasar": "check", "Fold": "fold", "Pagar": "call", "Apostar": "bet", "Subir": "raise", "All-in": "raise"}
_IMPER = {"check": "pasa", "fold": "foldea", "call": "paga", "bet": "apuesta", "raise": "sube"}
_3RD = {"check": "pasa", "fold": "foldea", "call": "paga", "bet": "apuesta", "raise": "sube"}


def best_act(label: str | None) -> str | None:
    """«Apostar 50% (3.2 bb)» → bet (las etiquetas del solver)."""
    return _ACT_OF.get((label or "").split(" ")[0]) if label else None


def case_text(c: dict) -> tuple[str, str]:
    """(título, por qué) de una de las «3 cosas para mejorar», solo con lo que ha dicho el solver."""
    hc = HCAT_ES.get(c["hcat"], c["hcat"] or "tu mano")
    ba = best_act(c.get("best"))
    num = f"{c['loss']:.1f}".replace(".", ",")
    if ba and ba == c["act"]:
        title = f"Con {hc}, cambia el tamaño"
        why = (f"{_PAST[c['act']]} {c['n']} {'vez' if c['n'] == 1 else 'veces'} con {hc}; en {c['k']} el solver "
               f"prefiere otro tamaño ({c['best']}). Pierdes {num} bb de media cada vez.")
    else:
        title = f"Con {hc}, {_IMPER.get(ba, 'cambia de jugada')}" if ba else f"Con {hc}, revisa tu jugada"
        why = (f"{_PAST[c['act']]} {c['n']} {'vez' if c['n'] == 1 else 'veces'} con {hc}; el solver "
               f"{_3RD.get(ba, 'juega otra cosa')} en {c['k']} de ellas. Pierdes {num} bb de media cada vez.")
    return title[0].upper() + title[1:], why


def facts(c: "Candidate", res: dict) -> str:
    """Lo que se le pasa a la IA para explicar un leak postflop: solo lo calculado (frecuencias y solver)."""
    lines = [f"Situación postflop: {spot_name(c.spot)}.",
             f"Decisiones del jugador aquí: {c.n}. {c.title}: {100 * c.freq:.0f} % frente a {100 * c.ref:.0f} % de sus "
             f"rivales en lo mismo ({ACT_ES[c.act]}).",
             f"El solver ha revisado {res['solved']} de sus manos elegidas al azar: pierde {res['loss']:.2f} bb de EV de "
             f"media por decisión (las jugadas que el solver también hace a veces cuentan 0).",
             "Dónde se concentra (ya calculado, no lo cambies):"]
    lines += ["- " + " ".join(case_text(x)) for x in res.get("cases") or []]
    return "\n".join(lines)
