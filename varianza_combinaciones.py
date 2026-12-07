"""Parte 1c: combinaciones de técnicas de reducción de varianza.

Requiere varianza.py (Parte 1b) en la misma carpeta. Estimadores comparados con
el mismo presupuesto de B = 500 jornadas (el piloto de 50 jornadas cuenta dentro):

    E0  réplicas independientes (500 jornadas)
    E1  variables de control (piloto 50 + producción 450)
    E2  post-estratificación por N (500 jornadas)
    E3  control + post-estratificación: se estratifica por N la variable ajustada Z_j
        (c estimado en el piloto y congelado; estratos y pesos p_i exactos)
    E4  control ampliado con Q = (N - E[N])^2, cuya esperanza E[N] es exacta
        porque N es Poisson (Var(N) = E[N])

Uso (desde la raíz del repositorio):
    python varianza_combinaciones.py                    # usa resultados_1b_lote.csv
    python varianza_combinaciones.py --lotes 8          # repite con 8 lotes nuevos
"""
from __future__ import annotations

import argparse
import os
from multiprocessing import Pool

import numpy as np
import pandas as pd

import varianza as v

NOMBRES = ["E0", "E1", "E2", "E3", "E4"]


def _preparar(df: pd.DataFrame) -> pd.DataFrame:
    """Agrega N (llegadas totales) y Q = (N - E[N])^2."""
    df = df.copy()
    lam = sum(v.lambda_perfil().values())
    df["N"] = df[[f"N_{k}" for k in v.PERFILES]].sum(axis=1)
    df["Q"] = (df["N"] - lam) ** 2
    return df


def _controles(ind: str, ampliado: bool) -> list[str]:
    return v.CONTROLES[ind] + (["Q"] if ampliado else [])


def _Z(df: pd.DataFrame, ind: str, npiloto: int, mu: dict, ampliado: bool):
    """Observaciones ajustadas de producción y c congelado (estimado en el piloto)."""
    cols = _controles(ind, ampliado)
    pil, prod = df.iloc[:npiloto], df.iloc[npiloto:]
    Yp = pil[cols].to_numpy(float)
    S = np.atleast_2d(np.cov(Yp, rowvar=False))
    cxy = np.array([np.cov(pil[ind], Yp[:, j])[0, 1] for j in range(len(cols))])
    c = -np.linalg.solve(S, cxy)
    mu_y = np.array([mu[k] for k in cols])
    Z = prod[ind].to_numpy(float) + (prod[cols].to_numpy(float) - mu_y) @ c
    return Z, prod["N"].to_numpy()


def estimador_E3(df, ind, npiloto, mu, L: int = 5) -> dict:
    """Control (c del piloto) y post-estratificación por N sobre la producción."""
    Z, N = _Z(df, ind, npiloto, mu, ampliado=False)
    lim, p = v.estratos_poisson(L)
    est = var = within = 0.0
    for i in range(L):
        zi = Z[(N > lim[i]) & (N <= lim[i + 1])]
        est += p[i] * zi.mean()
        var += p[i] ** 2 * zi.var(ddof=1) / len(zi)
        within += p[i] * zi.var(ddof=1)
    return dict(est=est, S2=within, var=var, ic=v._ic(est, var, len(Z) - L),
                n_jorn=len(Z) + npiloto)


def estimador_E4(df, ind, npiloto, mu) -> dict:
    Z, _ = _Z(df, ind, npiloto, mu, ampliado=True)
    n = len(Z)
    s2 = Z.var(ddof=1)
    return dict(est=Z.mean(), S2=s2, var=s2 / n, ic=v._ic(Z.mean(), s2 / n, n - 1),
                n_jorn=n + npiloto)


def comparar_todo(df: pd.DataFrame, npiloto: int = 50) -> pd.DataFrame:
    df = _preparar(df)
    mu = v.medias_controles()
    mu["Q"] = sum(v.lambda_perfil().values())          # E[(N - E[N])^2] = E[N]
    filas = []
    for ind in v.INDICADORES:
        res = {"E0": v.estimador_E0(df[ind].to_numpy(float)),
               "E1": v.estimador_E1(df, ind, npiloto, mu),
               "E2": v.estimador_E2(df, ind),
               "E3": estimador_E3(df, ind, npiloto, mu),
               "E4": estimador_E4(df, ind, npiloto, mu)}
        v0 = res["E0"]["var"]
        for nombre, r in res.items():
            filas.append(dict(indicador=ind, estrategia=nombre, estimador=r["est"],
                              S2_obs=r["S2"], var_estimador=r["var"],
                              IC95_inf=r["ic"][0], IC95_sup=r["ic"][1],
                              jornadas=r["n_jorn"], reduccion_pct=100 * (1 - r["var"] / v0)))
    return pd.DataFrame(filas)


def _un_lote(base: int) -> pd.DataFrame:
    return v.lote(500, base)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--lote_csv", default="resultados_1b_lote.csv")
    ap.add_argument("--lotes", type=int, default=0, help="lotes adicionales de 500 jornadas")
    ap.add_argument("--base_extra", type=int, default=20271207)
    ap.add_argument("--procesos", type=int, default=2)
    a = ap.parse_args()

    if os.path.exists(a.lote_csv):
        df = pd.read_csv(a.lote_csv)
    else:
        df = v.lote(500, 20261207)
        df.to_csv(a.lote_csv, index=False)
    tabla = comparar_todo(df)
    tabla.to_csv("resultados_1c_tabla.csv", index=False)
    print("Lote principal (semillas 20261207 a 20261706):")
    print(tabla.round(4).to_string(index=False))

    if a.lotes > 0:
        bases = [a.base_extra + 1000 * r for r in range(a.lotes)]
        with Pool(a.procesos) as pool:
            lotes = pool.map(_un_lote, bases)
        rep = pd.concat([comparar_todo(d).assign(lote=r) for r, d in enumerate(lotes)])
        rep.to_csv("resultados_1c_lotes_repetidos.csv", index=False)
        resumen = (rep.groupby(["indicador", "estrategia"])["reduccion_pct"]
                   .agg(["mean", "std", "min", "max"]).round(1))
        print(f"\nReducción de varianza (%) en {a.lotes} lotes adicionales:")
        print(resumen.to_string())