"""Indicadores por perfil y franja de llegada (respaldo de la Hipótesis 1, Parte 3 b).

Uso:  python3 -m src.analisis_perfiles --replicas 200 --semilla 3000
"""
import argparse
import numpy as np
import pandas as pd
from scipy import stats

from . import runner
from .rutinas import OMITIDO

MAQ_TREN_SUPERIOR = {"seated_row", "shoulder_press", "chest_press", "lat_pulldown", "chest_fly"}


def ic95(x):
    x = np.asarray(x, dtype=float)
    m = x.mean()
    h = stats.t.ppf(0.975, len(x) - 1) * x.std(ddof=1) / np.sqrt(len(x))
    return f"{m:.3f} [{m - h:.3f}; {m + h:.3f}]"


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--replicas", type=int, default=200)
    p.add_argument("--semilla", type=int, default=3000)
    args = p.parse_args(argv)

    capturado = {}

    def ensamblar(env, rng, jornada, log):
        sistema = runner.ensamblar_simulador(env, rng, jornada, log)
        capturado["sistema"] = sistema
        return sistema

    filas, omitidos = [], []
    for r in range(args.replicas):
        runner.simular_replica(args.semilla + r, r + 1, ensamblar=ensamblar)
        for u in capturado["sistema"].usuarios:
            if not u.registrado or u.insatisfaccion is None:
                continue
            filas.append(dict(rep=r, perfil=u.perfil,
                              franja=min(int(u.t_llegada // 180), 4) + 1,
                              completa=int(u.n_completados == u.n_ejercicios),
                              omitidos=u.n_omitidos, D=u.insatisfaccion))
            omitidos += [(u.perfil, e.maquina) for e in u.rutina.con_estado(OMITIDO)]

    d = pd.DataFrame(filas)
    print("Finalización de rutina por perfil y franja:")
    print(d.pivot_table(index="perfil", columns="franja", values="completa").round(3))
    print("\nInsatisfacción por perfil y franja:")
    print(d.pivot_table(index="perfil", columns="franja", values="D").round(3))

    ex = d[d.perfil == "express"]
    for f in (1, 5):
        g = ex[ex.franja == f].groupby("rep")
        print(f"\nExpress franja {f}: finalización {ic95(g.completa.mean())}, "
              f"insatisfacción {ic95(g.D.mean())}")
    share = d.groupby("rep").apply(
        lambda x: x[x.perfil == "express"].omitidos.sum() / max(1, x.omitidos.sum()))
    print("Proporción de omitidos que son de express:", ic95(share))
    om = pd.DataFrame(omitidos, columns=["perfil", "maquina"])
    om_ex = om[om.perfil == "express"]
    print("Omitidos express en tren superior:",
          round(om_ex.maquina.isin(MAQ_TREN_SUPERIOR).mean(), 3))
    print("Usuarios express admitidos por día:", round(len(ex) / args.replicas, 1))


if __name__ == "__main__":
    main()