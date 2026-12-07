"""Parte 3 a): estimadores puntuales e intervalos de confianza al 95 %.

Cada réplica simula una jornada completa con una semilla distinta, así que los
valores de una medida en las n réplicas, X_1, ..., X_n, son independientes e
idénticamente distribuidos (análisis terminal: la jornada tiene un término
natural, el cierre y la salida del último trabajador). Para cada medida:

    estimador puntual   X_barra(n) = (1/n) sum X_i
    varianza muestral   S2(n)      = (1/(n-1)) sum (X_i - X_barra)^2
    IC al 100 (1 - alpha) %   X_barra(n) +- t_{n-1, 1-alpha/2} sqrt(S2(n) / n)
    error relativo      gamma_hat = (mitad del IC) / |X_barra(n)|

Se usa la t de Student con n - 1 grados de libertad, que con 100 o 200 réplicas
es casi igual a la normal y es la regla del curso para pocas réplicas. El error
relativo sigue la definición del capítulo 5; vale NA si la media es 0.

Los valores NA (vacíos en el CSV, por ejemplo una espera de reparación en una
jornada sin fallas) se descartan por medida y el n efectivo se informa en la tabla.
Por defecto se analizan las 20 medidas de la Parte 2; con --todas, las 50.

Uso desde la carpeta raíz del proyecto:
    python -m src.analisis_output
    python -m src.analisis_output --sim resultados_replicas.csv --todas
"""
from __future__ import annotations

import argparse
import math
import os

import numpy as np
import pandas as pd
from scipy import stats

try:
    from .validacion import MEDIDAS, a_latex, es, leer
except ImportError:  # permite ejecutar desde src/
    from validacion import MEDIDAS, a_latex, es, leer


def intervalo_confianza(valores, alpha: float = 0.05) -> dict:
    """Estimador puntual e IC t de una muestra de réplicas (descarta los NA)."""
    x = np.asarray(valores, dtype=float)
    x = x[~np.isnan(x)]
    n = len(x)
    vacio = {"n": n, "media": float("nan"), "sd": float("nan"), "ic_inf": float("nan"),
             "ic_sup": float("nan"), "mitad": float("nan"),
             "error_relativo": float("nan"), "minimo": float("nan"), "maximo": float("nan")}
    if n < 2:
        if n == 1:
            vacio.update({"media": float(x[0]), "minimo": float(x[0]), "maximo": float(x[0])})
        return vacio
    media = float(x.mean())
    sd = float(x.std(ddof=1))
    mitad = float(stats.t.ppf(1 - alpha / 2, df=n - 1) * sd / math.sqrt(n))
    return {"n": n, "media": media, "sd": sd, "ic_inf": media - mitad,
            "ic_sup": media + mitad, "mitad": mitad,
            "error_relativo": mitad / abs(media) if media != 0 else float("nan"),
            "minimo": float(x.min()), "maximo": float(x.max())}


def analizar(sim: pd.DataFrame, alpha: float = 0.05, todas: bool = False) -> pd.DataFrame:
    """Tabla con una fila por medida: las 20 de la Parte 2 o las 50."""
    if todas:
        nombres = [c for c in sim.columns if c != "replication"]
    else:
        faltan = [c for c in MEDIDAS if c not in sim.columns]
        if faltan:
            raise KeyError(f"Faltan columnas en los datos simulados: {faltan}")
        nombres = list(MEDIDAS)
    filas = []
    for nombre in nombres:
        filas.append({"medida": nombre, "etiqueta": MEDIDAS.get(nombre, nombre),
                      **intervalo_confianza(sim[nombre], alpha)})
    return pd.DataFrame(filas)


def _decimales(x: float) -> int:
    return 2 if abs(x) >= 10 else 4


def tabla_estimadores(res: pd.DataFrame, alpha: float = 0.05) -> list[list[str]]:
    nivel = es(100 * (1 - alpha), 0)
    filas = [["Medida", "$n$", "Media", "Desv. est.", f"IC {nivel}\\%", "Error rel. [\\%]"]]
    for r in res.itertuples():
        d = _decimales(r.media) if not math.isnan(r.media) else 4
        er = "NA" if math.isnan(r.error_relativo) else es(100 * r.error_relativo, 2)
        filas.append([r.etiqueta, str(r.n), es(r.media, d), es(r.sd, d),
                      f"[{es(r.ic_inf, d)}; {es(r.ic_sup, d)}]", er])
    return filas


def ejecutar(ruta_sim: str, carpeta: str, alpha: float = 0.05,
             todas: bool = False) -> pd.DataFrame:
    sim = leer(ruta_sim)
    res = analizar(sim, alpha, todas)
    os.makedirs(carpeta, exist_ok=True)
    res.to_csv(os.path.join(carpeta, "analisis_estimadores.csv"), sep=";", decimal=",",
               index=False, encoding="utf-8-sig")
    with open(os.path.join(carpeta, "tabla_estimadores_ic.tex"), "w", encoding="utf-8") as f:
        f.write(a_latex(tabla_estimadores(res, alpha), "lrrrcr"))
    return res


def resumen(res: pd.DataFrame, alpha: float = 0.05) -> str:
    nivel = int(round(100 * (1 - alpha)))
    lineas = [f"Estimadores e IC al {nivel} % ({int(res.n.max())} réplicas como máximo)"]
    for r in res.itertuples():
        er = "NA" if math.isnan(r.error_relativo) else f"{100 * r.error_relativo:.2f} %"
        lineas.append(f"  {r.medida:36s} n={r.n:4d}  media={es(r.media, 4):>14s}  "
                      f"IC=[{es(r.ic_inf, 4)}; {es(r.ic_sup, 4)}]  error rel.={er}")
    return "\n".join(lineas)


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description="Estimadores e IC de las réplicas (Parte 3 a)")
    p.add_argument("--sim", default="resultados_replicas.csv")
    p.add_argument("--salida", default="resultados_analisis")
    p.add_argument("--alpha", type=float, default=0.05)
    p.add_argument("--todas", action="store_true", help="las 50 medidas en vez de las 20")
    args = p.parse_args(argv)
    res = ejecutar(args.sim, args.salida, args.alpha, args.todas)
    print(resumen(res, args.alpha))
    print(f"\nTabla en {args.salida}/")


if __name__ == "__main__":
    main()