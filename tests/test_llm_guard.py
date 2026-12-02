"""Every number the AI writes must come from a tool output (rounding allowed); otherwise it is flagged."""
import llm_guard as G


def test_numbers_must_come_from_tools():
    src = ['{"te_ha_costado_bb": 209, "manos": 992, "pct": 99.6, "why": "Foldeaste 149 veces: Q7o, J9o", '
           '"mano": "HERO: raise a 16.0bb (100bb)"}']
    ok = ["Te ha costado 209 bb en 992 manos", "Foldeas 149 veces (Q7o, J9o, K4o…)", "all-in el 99,6 % de las veces",
          "tus 3 leaks en 6-max NL2 con el 3bet", "con 99 y TT", "subiste a 16 bb con 100 bb", "unas 150 veces"]
    for t in ok:
        assert G.check_numbers([t], src) == [], t
    assert G.check_numbers(["Tienes 1.448 manos"], src) == ["1.448"]           # invented
    assert G.check_numbers(["Farolea un 5 % de las veces"], src) == ["5"]       # small but with a unit: must be checked
    assert G.check_numbers(["Te ha costado 555 bb"], src) == ["555"]
