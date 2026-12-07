"""Pruebas de analisis_output.py (no necesitan el simulador).

  1. El IC coincide con la fórmula del curso y con scipy.stats.t.interval.
  2. Cubrimiento: con datos de media conocida, el IC al 95 % contiene la media
     verdadera cerca del 95 % de las veces (normal, sesgada, y pocas réplicas con
     la t frente a la normal).
  3. Casos límite: NA, muestra constante, media cero, una sola observación.
  4. Con referencia_50.csv (300 jornadas) la media de llegadas es la que documenta
     el plan de trabajo (387,76 con desviación 19,99) y los 50 estimadores se calculan.
  5. Archivos generados.

Ejecución desde la carpeta raíz del proyecto:
    python -m src.validar_analisis_output
    python -m src.validar_analisis_output datos/referencia_50.csv
"""
from __future__ import annotations

import math
import os
import sys
import tempfile
import warnings

import numpy as np
from scipy import stats

try:
    from . import analisis_output as a
    from .validacion import MEDIDAS, leer
except ImportError:  # permite ejecutar desde src/
    import analisis_output as a
    from validacion import MEDIDAS, leer

RUTA_REFERENCIA = "datos/referencia_50.csv"


def validar_formula() -> None:
    rng = np.random.default_rng(1)
    x = rng.gamma(3.0, 2.0, 200)
    r = a.intervalo_confianza(x, 0.05)
    n, media, s2 = len(x), x.mean(), x.var(ddof=1)
    mitad = stats.t.ppf(0.975, n - 1) * math.sqrt(s2 / n)
    assert math.isclose(r["media"], media) and math.isclose(r["sd"], math.sqrt(s2))
    assert math.isclose(r["mitad"], mitad, rel_tol=1e-12)
    inf, sup = stats.t.interval(0.95, n - 1, loc=media, scale=stats.sem(x))
    assert math.isclose(r["ic_inf"], inf, rel_tol=1e-9) and math.isclose(r["ic_sup"], sup, rel_tol=1e-9)
    assert math.isclose(r["error_relativo"], mitad / media, rel_tol=1e-12)
    ancho90 = a.intervalo_confianza(x, 0.10)["mitad"]
    assert ancho90 < r["mitad"]                      # menor confianza, IC más angosto
    print("IC igual a la fórmula del curso y a scipy.stats.t.interval OK")


def _cubrimiento(generador, n, repeticiones, mu, usar_t=True, seed=0):
    rng = np.random.default_rng(seed)
    z = stats.norm.ppf(0.975)
    cubre = 0
    for _ in range(repeticiones):
        x = generador(rng, n)
        if usar_t:
            r = a.intervalo_confianza(x, 0.05)
            cubre += r["ic_inf"] <= mu <= r["ic_sup"]
        else:
            m, e = x.mean(), z * x.std(ddof=1) / math.sqrt(n)
            cubre += m - e <= mu <= m + e
    return cubre / repeticiones


def validar_cubrimiento() -> None:
    normal = lambda rng, n: rng.normal(10, 3, n)
    exponencial = lambda rng, n: rng.exponential(5, n)
    c1 = _cubrimiento(normal, 200, 4000, 10)
    assert 0.94 <= c1 <= 0.96, c1                    # error estándar ~ 0,0035 con 4.000 repeticiones
    c2 = _cubrimiento(exponencial, 100, 4000, 5, seed=1)
    assert 0.93 <= c2 <= 0.965, c2                   # distribución sesgada, n = 100
    # pocas réplicas: la t cubre cerca del 95 %, la normal se queda corta
    ct = _cubrimiento(normal, 10, 6000, 10, usar_t=True, seed=2)
    cz = _cubrimiento(normal, 10, 6000, 10, usar_t=False, seed=2)
    assert 0.94 <= ct <= 0.96 and cz < ct - 0.02, (ct, cz)
    print(f"cubrimiento al 95 %: normal n=200 {c1:.3f}; exponencial n=100 {c2:.3f}; "
          f"n=10 con t {ct:.3f} frente a normal {cz:.3f} OK")


def validar_casos_limite() -> None:
    with warnings.catch_warnings():
        warnings.simplefilter("error")                # no debe emitir advertencias
        r = a.intervalo_confianza([1.0, 2.0, np.nan, 3.0, np.nan], 0.05)
        assert r["n"] == 3 and math.isclose(r["media"], 2.0)

        c = a.intervalo_confianza([4.0] * 20)
        assert c["sd"] == 0 and c["ic_inf"] == c["ic_sup"] == 4.0 and c["error_relativo"] == 0

        cero = a.intervalo_confianza([0.0] * 20)
        assert cero["media"] == 0 and math.isnan(cero["error_relativo"])

        uno = a.intervalo_confianza([5.0])
        assert uno["n"] == 1 and uno["media"] == 5.0 and math.isnan(uno["ic_inf"])
        vacio = a.intervalo_confianza([np.nan, np.nan])
        assert vacio["n"] == 0 and math.isnan(vacio["media"])
    print("casos límite (NA, constante, media cero, una observación) OK")


def validar_con_referencia(ruta: str) -> None:
    sim = leer(ruta)
    res = a.analizar(sim, 0.05)
    assert len(res) == 20 and list(res.medida) == list(MEDIDAS)
    llegadas = res[res.medida == "arrivals"].iloc[0]
    assert llegadas.n == 300
    assert round(llegadas.media, 2) == 387.76 and round(llegadas.sd, 2) == 19.99
    assert ((res.ic_inf <= res.media) & (res.media <= res.ic_sup)).all()
    todas = a.analizar(sim, 0.05, todas=True)
    assert len(todas) == 50
    print(f"con {os.path.basename(ruta)}: llegadas {llegadas.media:.2f} +- {llegadas.sd:.2f} "
          f"(coincide con el plan), 20 y 50 estimadores calculados OK")


def validar_archivos(ruta: str) -> None:
    carpeta = tempfile.mkdtemp()
    res = a.ejecutar(ruta, carpeta, 0.05)
    csv = leer(os.path.join(carpeta, "analisis_estimadores.csv"))
    assert len(csv) == 20 and "ic_inf" in csv.columns
    tex = open(os.path.join(carpeta, "tabla_estimadores_ic.tex"), encoding="utf-8").read()
    assert tex.count("\\\\") == 21 and "IC 95\\%" in tex
    assert "Llegadas por jornada & 300 & 387,76" in tex            # coma decimal
    assert "Medidas" not in a.resumen(res) and "arrivals" in a.resumen(res)
    print("archivos (CSV y tabla LaTeX) generados OK")


if __name__ == "__main__":
    ruta = sys.argv[1] if len(sys.argv) > 1 else RUTA_REFERENCIA
    validar_formula()
    validar_cubrimiento()
    validar_casos_limite()
    validar_con_referencia(ruta)
    validar_archivos(ruta)
    print("TODO OK")