from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt

import evaluador as ev
from src.configuraciones import X0
from src.simulated_annealing import (
    ejecutar_sa,
    exportar_resultados,
)


def main():

    archivo_base = Path("referencia_base.csv")

    if archivo_base.exists():
        registros = pd.read_csv(archivo_base)
    else:
        registros = ev.simular(
            X0,
            range(1900000, 1900500),
            procesos=1,
        )
        registros.to_csv(archivo_base, index=False)

    estimacion = ev.estimar(registros)
    d_base = float(estimacion["D_adm"]["est"])
    c_base = float(estimacion["C_tot"]["est"])

    experimentos = [
        ("exploracion", 10, 2000000, 1),
        ("precision", 50, 2010000, 4),
    ]

    for nombre, n, semilla, procesos in experimentos:

        carpeta = Path("resultados/SA") / nombre

        parametros = {
            "d_base": d_base,
            "presupuesto": 4000,
            "temperatura": 30000,
            "penalizacion": 10000000,
            "n_jornadas": n,
            "semilla_inicio": semilla,
            "semilla_sa": 123,
            "procesos": procesos,
        }

        archivos = [
            "historial.csv",
            "configuraciones.csv",
            "candidatos.csv",
            "jornadas.csv",
            "parametros.json",
        ]

        if all((carpeta / a).exists() for a in archivos):
            print(f"Resultados existentes: {nombre}")
            continue

        if carpeta.exists():
            raise RuntimeError(
                f"Carpeta incompleta: {carpeta}"
            )

        resultado = ejecutar_sa(**parametros)

        exportar_resultados(
            resultado,
            d_base,
            carpeta,
            parametros,
        )

    fig, ax = plt.subplots(figsize=(8, 6))

    for nombre, _, _, _ in experimentos:

        historial = pd.read_csv(
            Path("resultados/SA") / nombre / "historial.csv"
        )

        ax.plot(
            historial["jornadas"] + 500,
            historial["mejor_costo_factible"],
            label=nombre.capitalize(),
        )

    ax.axhline(
        c_base,
        linestyle="--",
        label="Referencia base",
    )

    ax.set_xlabel(
        "Jornadas contabilizadas (incluye 500 auxiliares)"
    )
    ax.set_ylabel("Mejor costo factible estimado (CLP)")
    ax.legend()
    ax.grid(alpha=0.25)

    fig.tight_layout()
    fig.savefig(
        "resultados/SA/evolucion_SA.png",
        dpi=300,
        bbox_inches="tight",
    )
    plt.close(fig)

    print("Resultados y figura de SA disponibles.")


if __name__ == "__main__":
    main()