"""Parte 1b: reducción de varianza (variables de control y post-estratificación).

Uso (desde la raíz del repositorio):
    python varianza.py --B 500 --npiloto 50 --semilla 20261207

Una jornada es una réplica de src.runner.simular_replica con semilla semilla_base + i.
El simulador no se modifica: las variables de control Y se calculan al terminar la
jornada a partir de sistema.usuarios (todas las llegadas, incluidos los rechazados).
"""
from __future__ import annotations

import argparse
import itertools

import numpy as np
import pandas as pd
from scipy import stats

from src import config
from src.configuraciones import X0
from src.runner import simular_replica, ensamblar_simulador

PERFILES = config.PERFILES                     # standard, express, flexible, intense
INDICADORES = {"C_tot": "total_cost", "D_adm": "mean_dissatisfaction",
               "rho_PT": "trainer_utilization"}
CONTROLES = {"C_tot": ["N_standard", "N_express", "N_flexible", "N_intense"],
             "D_adm": ["N_standard", "N_express", "N_flexible", "N_intense"],
             "rho_PT": ["A_plan"]}


# ---------------------------------------------------------------------------
# Esperanzas conocidas de las variables de control
# ---------------------------------------------------------------------------
def lambda_perfil() -> dict:
    """E[N_k] = integral de la tasa del NHPP (tasas constantes por bloque)."""
    return {k: sum(t * (fin - ini) / 60
                   for t, (ini, fin) in zip(config.TASAS_LLEGADA[k], config.BLOQUES_LLEGADA))
            for k in PERFILES}


def _composiciones(tipo: str):
    """Itera (probabilidad, máquinas) de la rutina de fuerza de un tipo (Tablas 4, 5, 12, 13)."""
    from src.rutinas import EJERCICIOS_CATEGORIA
    if tipo in EJERCICIOS_CATEGORIA:
        yield 1.0, list(EJERCICIOS_CATEGORIA[tipo])
    elif tipo == "upper_body":
        for (ep, pe), (jp, pj) in itertools.product(config.PROB_EMPUJE_PRINCIPAL.items(),
                                                    config.PROB_JALON_PRINCIPAL.items()):
            es = "shoulder_press" if ep != "shoulder_press" else "chest_fly"
            js = "seated_row" if jp != "seated_row" else "biceps_curl"
            yield pe * pj, [ep, es, jp, js]
    elif tipo == "full_body":
        for (p, pp), (e, pe), (j, pj), (cat, pc) in itertools.product(
                config.PROB_FULL_PIERNAS.items(), config.PROB_FULL_EMPUJE.items(),
                config.PROB_FULL_JALON.items(), config.PROB_FULL_CATEGORIA_COMPLEMENTO.items()):
            elegibles = [m for m in EJERCICIOS_CATEGORIA[cat] if m not in (p, e, j)]
            for c in elegibles:
                yield pp * pe * pj * pc / len(elegibles), [p, e, j, c]


def asistencias_por_usuario(perfil: str) -> float:
    """E[A_i | perfil] = sum_tipo P(tipo) ( sum_m p^PT_m + P(polea) p^PT_cable )."""
    total = 0.0
    for tipo, p_tipo in config.PROB_TIPO_RUTINA[perfil].items():
        e_fuerza = sum(pc * sum(config.PROB_ASISTENCIA[m][perfil] for m in maqs)
                       for pc, maqs in _composiciones(tipo))
        e_polea = config.PROB_POLEA[tipo][perfil] * config.PROB_ASISTENCIA["cable"][perfil]
        total += p_tipo * (e_fuerza + e_polea)
    return total


def medias_controles() -> dict:
    lam = lambda_perfil()
    mu = {f"N_{k}": lam[k] for k in PERFILES}
    mu["A_plan"] = sum(lam[k] * asistencias_por_usuario(k) for k in PERFILES)
    return mu


# ---------------------------------------------------------------------------
# Una jornada: indicadores y variables de control
# ---------------------------------------------------------------------------
def jornada(semilla: int, x=X0) -> dict:
    capturado = {}

    def ensamblar(env, rng, jor, log):
        capturado["s"] = ensamblar_simulador(env, rng, jor, log, x=x)
        return capturado["s"]

    medidas = simular_replica(semilla, ensamblar=ensamblar, x=x)
    us = capturado["s"].usuarios
    fila = {"semilla": semilla, **{k: medidas[v] for k, v in INDICADORES.items()}}
    for k in PERFILES:
        fila[f"N_{k}"] = sum(1 for u in us if u.perfil == k)
    fila["A_plan"] = sum(e.asistencia for u in us for e in u.rutina.ejercicios)
    return fila


def lote(B: int, semilla_base: int, x=X0) -> pd.DataFrame:
    return pd.DataFrame([jornada(semilla_base + i, x) for i in range(B)])


# ---------------------------------------------------------------------------
# Estimadores
# ---------------------------------------------------------------------------
def _ic(media, var_est, gl):
    h = stats.t.ppf(0.975, gl) * np.sqrt(var_est)
    return media - h, media + h


def estimador_E0(x: np.ndarray) -> dict:
    n = len(x)
    s2 = x.var(ddof=1)
    return dict(est=x.mean(), S2=s2, var=s2 / n, ic=_ic(x.mean(), s2 / n, n - 1), n_jorn=n)


def estimador_E1(df: pd.DataFrame, ind: str, npiloto: int, mu: dict) -> dict:
    """Control: c* se estima en el piloto (primeras npiloto jornadas) y se congela."""
    cols = CONTROLES[ind]
    pil, prod = df.iloc[:npiloto], df.iloc[npiloto:]
    Yp = pil[cols].to_numpy(float)
    S = np.atleast_2d(np.cov(Yp, rowvar=False))
    cov_xy = np.array([np.cov(pil[ind], Yp[:, j])[0, 1] for j in range(len(cols))])
    c = -np.linalg.solve(S, cov_xy)                       # c = -Var(Y)^-1 Cov(Y, X)
    mu_y = np.array([mu[k] for k in cols])
    Z = prod[ind].to_numpy(float) + (prod[cols].to_numpy(float) - mu_y) @ c
    n = len(Z)
    s2 = Z.var(ddof=1)
    return dict(est=Z.mean(), S2=s2, var=s2 / n, ic=_ic(Z.mean(), s2 / n, n - 1),
                n_jorn=n + npiloto, c=c)


def estratos_poisson(L: int = 5):
    """Cortes en los quintiles de Poisson(E[N]) y probabilidades exactas p_i."""
    lam = sum(lambda_perfil().values())
    cortes = [int(stats.poisson.ppf(i / L, lam)) for i in range(1, L)]
    lim = [-1] + cortes + [10**9]
    p = [stats.poisson.cdf(lim[i + 1], lam) - stats.poisson.cdf(lim[i], lam) for i in range(L)]
    return lim, np.array(p)


def estimador_E2(df: pd.DataFrame, ind: str, L: int = 5) -> dict:
    lim, p = estratos_poisson(L)
    N = df[[f"N_{k}" for k in PERFILES]].sum(axis=1).to_numpy()
    x = df[ind].to_numpy(float)
    est = var = within = 0.0
    for i in range(L):
        xi = x[(N > lim[i]) & (N <= lim[i + 1])]
        est += p[i] * xi.mean()
        var += p[i] ** 2 * xi.var(ddof=1) / len(xi)
        within += p[i] * xi.var(ddof=1)
    return dict(est=est, S2=within, var=var, ic=_ic(est, var, len(x) - L), n_jorn=len(x))


def comparar(df: pd.DataFrame, npiloto: int) -> pd.DataFrame:
    mu = medias_controles()
    filas = []
    for ind in INDICADORES:
        res = {"E0 réplicas indep.": estimador_E0(df[ind].to_numpy(float)),
               "E1 control": estimador_E1(df, ind, npiloto, mu),
               "E2 post-estrat.": estimador_E2(df, ind)}
        v0 = res["E0 réplicas indep."]["var"]
        for nombre, r in res.items():
            filas.append(dict(indicador=ind, estrategia=nombre, estimador=r["est"],
                              S2_obs=r["S2"], var_estimador=r["var"],
                              IC95_inf=r["ic"][0], IC95_sup=r["ic"][1],
                              jornadas=r["n_jorn"], reduccion_pct=100 * (1 - r["var"] / v0)))
    return pd.DataFrame(filas)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--B", type=int, default=500)
    ap.add_argument("--npiloto", type=int, default=50)
    ap.add_argument("--semilla", type=int, default=20261207)
    ap.add_argument("--salida", default="resultados_1b")
    a = ap.parse_args()
    df = lote(a.B, a.semilla)
    df.to_csv(f"{a.salida}_lote.csv", index=False)
    tabla = comparar(df, a.npiloto)
    tabla.to_csv(f"{a.salida}_tabla.csv", index=False)
    print("mu_Y =", {k: round(v, 3) for k, v in medias_controles().items()})
    print(tabla.round(4).to_string(index=False))