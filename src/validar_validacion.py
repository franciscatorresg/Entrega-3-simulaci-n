"""Pruebas de validacion.py (no necesitan el simulador).

  1. Mann-Whitney propio: ranking promedio (ejemplo de clases) y coincidencia con SciPy,
     con y sin empates.
  2. IC de Welch propio: coincidencia con SciPy (estadístico t, grados de libertad e IC).
  3. Chequeo de cordura con referencia_50.csv como si fuera la salida del simulador:
     contra una copia de sí mismo el p-value es 1 y el IC contiene al 0 en las 20
     medidas; con una copia perturbada los dos procedimientos detectan la diferencia.
  4. Casos límite: valores NA, muestras sin variabilidad, muestras demasiado chicas.
  5. Tabla 30, formato de números y archivos generados (tablas y figuras).

Ejecución desde la carpeta raíz del proyecto:
    python -m src.validar_validacion
    python -m src.validar_validacion datos/referencia_50.csv
"""
from __future__ import annotations

import math
import os
import sys
import tempfile
import warnings

import numpy as np
import pandas as pd
from scipy import stats

try:
    from . import validacion as v
except ImportError:  # permite ejecutar desde src/
    import validacion as v

RUTA_REFERENCIA = "datos/referencia_50.csv"


def validar_mann_whitney() -> None:
    # ejemplo de clases: X = {2, 3, 4}, Y = {3, 5, 7}; el 3 empata y recibe el rango 2,5
    r = v.mann_whitney([2, 3, 4], [3, 5, 7])
    assert r["R_X"] == 7.5 and r["U_X"] == 7.5 - 6, r

    rng = np.random.default_rng(1)
    casos = {
        "continuos": (rng.normal(0, 1, 120), rng.normal(0.2, 1.3, 90)),
        "enteros con empates": (rng.poisson(5, 300).astype(float),
                                rng.poisson(5.4, 280).astype(float)),
        "muchos ceros": (np.where(rng.random(300) < 0.4, 0.0, rng.exponential(5, 300)),
                         np.where(rng.random(300) < 0.5, 0.0, rng.exponential(6, 300))),
    }
    for nombre, (x, y) in casos.items():
        propio = v.mann_whitney(x, y)
        sp = stats.mannwhitneyu(x, y, method="asymptotic", use_continuity=False)
        assert math.isclose(propio["U_X"], sp.statistic, rel_tol=1e-12), nombre
        assert math.isclose(propio["p"], sp.pvalue, rel_tol=1e-9, abs_tol=1e-12), nombre
    print("Mann-Whitney propio: ranking promedio y coincidencia con SciPy (con y sin empates) OK")


def validar_welch() -> None:
    rng = np.random.default_rng(2)
    x, y = rng.normal(10, 2, 300), rng.normal(10.3, 3.5, 50)
    propio = v.intervalo_welch(x, y, 0.05)
    sp = stats.ttest_ind(x, y, equal_var=False)
    ic = sp.confidence_interval(0.95)
    assert math.isclose(propio["t"], sp.statistic, rel_tol=1e-10)
    assert math.isclose(propio["gl"], sp.df, rel_tol=1e-10)
    assert math.isclose(propio["inf"], ic.low, rel_tol=1e-9)
    assert math.isclose(propio["sup"], ic.high, rel_tol=1e-9)
    print("IC de Welch propio: t, grados de libertad e intervalo iguales a SciPy OK")


def validar_cordura(ruta_ref: str) -> None:
    ref = v.leer(ruta_ref)
    res = v.validar(ref, ref.copy())
    assert len(res) == 20 and res.n_real.eq(len(ref)).all()
    assert np.allclose(res.p_mw, 1.0), res.p_mw.tolist()
    assert (res.ic_inf <= 0).all() and (res.ic_sup >= 0).all()
    assert res.validada.all() and not res.rechaza_mw.any() and not res.rechaza_ic.any()

    # copia perturbada: +50 % en todas las medidas -> ambos procedimientos deben detectarlo
    pert = ref.copy()
    for c in v.MEDIDAS:
        pert[c] = ref[c] * 1.5
    r2 = v.validar(ref, pert)
    detectan = int((r2.rechaza_mw & r2.rechaza_ic).sum())
    assert detectan >= 18, f"solo {detectan} de 20 medidas detectadas con +50 %"
    assert (r2.dif < 0).all() or (r2.dif <= 0).all()    # real - perturbada < 0
    print(f"cordura con {os.path.basename(ruta_ref)}: contra sí mismo p = 1 e IC con el 0 en las 20; "
          f"con +50 % ambos procedimientos rechazan en {detectan} de 20 OK")


def validar_casos_limite() -> None:
    rng = np.random.default_rng(3)
    x = rng.normal(5, 1, 100)
    y = np.concatenate([rng.normal(5, 1, 40), [np.nan] * 10])
    with warnings.catch_warnings():
        warnings.simplefilter("error")                    # no debe emitir advertencias
        f = v.validar_medida(x, y)
        assert (f["n_real"], f["n_sim"]) == (100, 40)     # los NA se descartan por muestra

        cero = v.validar_medida(np.zeros(30), np.zeros(30))
        assert cero["p_mw"] == 1.0 and cero["ic_inf"] == cero["ic_sup"] == 0.0
        assert cero["validada"] and not cero["rechaza_ic"]

        dif = v.validar_medida(np.zeros(30), np.ones(30))
        assert dif["rechaza_mw"] and dif["rechaza_ic"] and not dif["validada"]

        chica = v.validar_medida(x, [1.0, np.nan])
        assert chica["validada"] is False and chica["rechaza_mw"] is None
        vacia = v.validar_medida(x, [np.nan, np.nan, np.nan])
        assert vacia["n_sim"] == 0 and vacia["validada"] is False
    print("casos límite (NA, sin variabilidad, muestras chicas) OK")


def validar_formato_y_tabla30() -> None:
    assert v.es(1234.5, 2) == "1.234,50" and v.es(0.5, 4) == "0,5000"
    assert v.es(float("nan")) == "NA"
    assert v.es_p(0.00001) == "<0,0001" and v.es_p(0.04321) == "0,0432"
    esperado = {20: 60, 17: 60, 16: 50, 13: 50, 12: 40, 9: 40, 8: 20, 5: 20, 4: 0, 0: 0}
    assert all(v.puntaje_maximo(n) == p for n, p in esperado.items())
    print("formato de números (. miles, , decimales) y Tabla 30 OK")


def validar_archivos(ruta_ref: str) -> None:
    carpeta = tempfile.mkdtemp()
    ref = v.leer(ruta_ref)
    real = os.path.join(carpeta, "real.csv")
    sim = os.path.join(carpeta, "sim.csv")
    for ruta, df in ((real, ref), (sim, ref)):
        df.to_csv(ruta, sep=";", decimal=",", index=False, encoding="utf-8-sig")
    res = v.ejecutar(real, sim, os.path.join(carpeta, "salida"), 0.05, figuras=True)
    sal = os.path.join(carpeta, "salida")
    for archivo in ("validacion_resultados.csv", "tabla_mann_whitney.tex",
                    "tabla_ic_welch.tex", "validacion_figura_1.png", "validacion_figura_2.png"):
        ruta = os.path.join(sal, archivo)
        assert os.path.getsize(ruta) > 0, archivo
    tex = open(os.path.join(sal, "tabla_mann_whitney.tex"), encoding="utf-8").read()
    assert tex.count("\\\\") == 21 and "No rechaza" in tex       # encabezado + 20 filas
    leido = v.leer(os.path.join(sal, "validacion_resultados.csv"))
    assert len(leido) == 20 and leido.validada.all()
    assert "Medidas validadas: 20 de 20" in v.resumen(res)
    print("archivos (CSV, tablas LaTeX y 2 figuras) generados OK")


if __name__ == "__main__":
    ruta = sys.argv[1] if len(sys.argv) > 1 else RUTA_REFERENCIA
    validar_mann_whitney()
    validar_welch()
    validar_cordura(ruta)
    validar_casos_limite()
    validar_formato_y_tabla30()
    validar_archivos(ruta)
    print("TODO OK")