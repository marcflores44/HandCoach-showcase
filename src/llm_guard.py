"""Validador de números del Coach de HandCoach AI (extracto de analyzer/coach.py).

El Coach es un LLM con tool use: consulta los datos del jugador con herramientas y responde en un formato fijo.
Regla: la IA nunca calcula ni inventa números. Cada número de «Lo que dicen tus datos» tiene que aparecer (o ser
un redondeo) en alguna salida de herramienta de esa pregunta. Si no, se le devuelve a la IA como error para que lo
corrija una vez; si insiste, la línea se enseña marcada como «sin verificar».
"""
from __future__ import annotations

import re

_NUM = re.compile(r"(?<![A-Za-z0-9_#])[+\-−]?\d+(?:[.,]\d+)*(?=bb\b|[^A-Za-z0-9]|$)")
_STRIP = re.compile(r"bb\s*/\s*100|6-max|\b\d{1,2}/\d{1,2}(?:/\d{2,4})?\b|\b\d{1,2}[:h]\d{2}\b", re.I)
_PAIRS = {22, 33, 44, 55, 66, 77, 88, 99}
_UNITS = ("%", "bb", "€", "vec", "man", "cas", "dec", "ses", "ejer")


def _vals(tok: str) -> list[tuple[float, int]]:
    """Valores posibles de un número escrito (formato español o inglés) → [(valor, decimales)]."""
    t = tok.replace("−", "-").lstrip("+-")
    out = []
    if re.fullmatch(r"\d{1,3}(\.\d{3})+(,\d+)?", t):                 # 1.448 / 1.448,5 (miles con punto)
        a, _, b = t.partition(",")
        out.append((float(a.replace(".", "") + ("." + b if b else "")), len(b)))
    if re.fullmatch(r"\d+", t):
        out.append((float(t), 0))
    elif re.fullmatch(r"\d+[.,]\d+", t):
        a, b = re.split(r"[.,]", t)
        out.append((float(f"{a}.{b}"), len(b)))
    return out


def numbers_in(text: str) -> list[tuple[str, list[tuple[float, int]], str]]:
    """(texto, [(valor, decimales)…], lo que viene detrás) de cada número de un texto."""
    text = _STRIP.sub(" ", text or "")
    out = []
    for m in _NUM.finditer(text):
        vs = _vals(m.group(0))
        if vs:
            out.append((m.group(0), vs, text[m.end():m.end() + 8].lstrip().lower()))
    return out


def check_numbers(texts: list[str], sources: list[str]) -> list[str]:
    """Números de `texts` que NO aparecen (ni redondeados) en `sources`. Vacío = todo verificado.
    Se permiten sin verificar: cuentas pequeñas (0–10) y parejas (22…99) cuando no llevan unidad detrás."""
    have = [v for s in sources for _t, vs, _n in numbers_in(s) for v, _d in vs]
    bad = []
    for txt in texts:
        for tok, vs, nxt in numbers_in(txt):
            unit = nxt.startswith(_UNITS)
            if any(d == 0 and not unit and (v <= 10 or v in _PAIRS) for v, d in vs):
                continue
            # redondeos: medio punto del último decimal; en enteros grandes, además un 1,5 % («unas 150» por 149)
            if not any(abs(v - h) <= max(0.5 * 10 ** (-d), 0.015 * abs(h) if d == 0 else 0) + 1e-9
                       for v, d in vs for h in have):
                bad.append(tok)
    return list(dict.fromkeys(bad))
