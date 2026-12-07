"""Evaluador común de la Parte 2 (estrategia final de reducción de varianza de la Parte 1).

El problema de la Parte 2 solo involucra C_tot y D_adm, por lo que se usa la
post-estratificación por N (E2 de la Parte 1): no estima coeficientes, solo usa los
pesos exactos de la Poisson de llegadas, válidos para cualquier configuración x.

Interfaz (todas las jornadas son independientes: una semilla por jornada)
    simular(x, semillas)            -> DataFrame con una fila por jornada:
                                       semilla, C_tot, D_adm, N
    estimar(registros)              -> estimador, varianza e IC 95 % de C_tot y D_adm
                                       sobre TODOS los registros entregados
    evaluar(x, semillas)            -> estimar(simular(x, semillas)) + registros
    diferencia(reg_a, reg_b, ind)   -> estimador, varianza e IC de mu_a - mu_b con
                                       muestras independientes (para la factibilidad)

Reglas de uso
    * Cada semilla se usa una sola vez en todo el proyecto: usar rangos de semillas
      disjuntos para validación, búsqueda, verificación y R&S.
    * Presupuesto = número de filas de los registros (jornadas físicas); este
      evaluador no usa pilotos ni jornadas auxiliares.
    * Para acumular observaciones de una misma configuración (SA), concatenar los
      registros y volver a llamar a estimar().
"""
from __future__ import annotations

from multiprocessing import Pool

import numpy as np
import pandas as pd
from scipy import stats

import varianza as v
from src.configuraciones import X0

INDICADORES = {"C_tot": "C_tot", "D_adm": "D_adm"}
L_ESTRATOS = 5


def _una(args):
    semilla, x = args
    f = v.jornada(semilla, x)
    return {"semilla": semilla, "C_tot": f["C_tot"], "D_adm": f["D_adm"],
            "N": sum(f[f"N_{k}"] for k in v.PERFILES)}


def simular(x=X0, semillas=(), procesos: int = 1) -> pd.DataFrame:
    """Simula una jornada por semilla con la configuración x (6 componentes)."""
    semillas = list(semillas)
    trabajos = [(s, tuple(x)) for s in semillas]
    if procesos > 1:
        with Pool(procesos) as pool:
            filas = pool.map(_una, trabajos)
    else:
        filas = [_una(t) for t in trabajos]
    return pd.DataFrame(filas)


def _grupos(N: np.ndarray, L: int = L_ESTRATOS):
    """Estratos por quintiles de Poisson; se fusionan vecinos con menos de 2 datos."""
    lim, p = v.estratos_poisson(L)
    grupos = [dict(p=p[i], idx=np.where((N > lim[i]) & (N <= lim[i + 1]))[0]) for i in range(L)]
    while len(grupos) > 1:
        malos = [i for i, g in enumerate(grupos) if len(g["idx"]) < 2]
        if not malos:
            break
        i = malos[0]
        vecinos = [j for j in (i - 1, i + 1) if 0 <= j < len(grupos)]
        j = min(vecinos, key=lambda k: len(grupos[k]["idx"]))
        a, b = sorted((i, j))
        grupos[a] = dict(p=grupos[a]["p"] + grupos[b]["p"],
                         idx=np.concatenate([grupos[a]["idx"], grupos[b]["idx"]]))
        del grupos[b]
    return grupos


def estimar(registros: pd.DataFrame) -> dict:
    """E2 sobre todos los registros. Con menos de 2 datos por estrato se fusionan
    estratos vecinos; con un único estrato resulta la media muestral (E0)."""
    n = len(registros)
    if n < 2:
        raise ValueError("Se necesitan al menos 2 jornadas para estimar la varianza.")
    N = registros["N"].to_numpy()
    grupos = _grupos(N)
    L = len(grupos)
    sal = {"n_jornadas": n, "n_estratos": L}
    for ind in INDICADORES:
        x = registros[ind].to_numpy(float)
        est = var = 0.0
        for g in grupos:
            xi = x[g["idx"]]
            est += g["p"] * xi.mean()
            var += g["p"] ** 2 * xi.var(ddof=1) / len(xi)
        sal[ind] = dict(est=est, var=var, ic=v._ic(est, var, n - L))
    return sal


def evaluar(x=X0, semillas=(), procesos: int = 1) -> dict:
    reg = simular(x, semillas, procesos)
    sal = estimar(reg)
    sal["registros"] = reg
    return sal


def diferencia(reg_a: pd.DataFrame, reg_b: pd.DataFrame, ind: str = "D_adm",
               alfa: float = 0.05) -> dict:
    """mu_a - mu_b con muestras independientes (no usar con jornadas compartidas).
    Devuelve el estimador, su varianza, los grados de libertad de Welch y el IC
    bilateral y el límite superior de nivel 1 - alfa (para IC simultáneos de
    Bonferroni, pasar alfa dividido por el número de alternativas)."""
    ea, eb = estimar(reg_a)[ind], estimar(reg_b)[ind]
    d = ea["est"] - eb["est"]
    var = ea["var"] + eb["var"]
    # Welch-Satterthwaite con los gl de cada estimador
    gla = len(reg_a) - estimar(reg_a)["n_estratos"]
    glb = len(reg_b) - estimar(reg_b)["n_estratos"]
    gl = var ** 2 / (ea["var"] ** 2 / gla + eb["var"] ** 2 / glb)
    t2 = stats.t.ppf(1 - alfa / 2, gl)
    t1 = stats.t.ppf(1 - alfa, gl)
    return dict(est=d, var=var, gl=gl,
                ic=(d - t2 * np.sqrt(var), d + t2 * np.sqrt(var)),
                limite_superior=d + t1 * np.sqrt(var))