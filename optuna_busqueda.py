"""
Optuna (TPE) para la Parte 2b de la Entrega 3.

Ejecutar desde la carpeta raíz del proyecto:
    python3 optuna_busqueda.py

Realiza dos corridas independientes:
    1) Exploración: 400 evaluaciones x 10 jornadas = 4.000 jornadas.
    2) Precisión:    80 evaluaciones x 50 jornadas = 4.000 jornadas.

La referencia d_base se toma del parametros.json definitivo de SA de Fran.
Las jornadas de búsqueda usan semillas nuevas, disjuntas entre ambas corridas.
Todos los resultados se guardan dentro de:
    resultados/Optuna/exploracion/
    resultados/Optuna/precision/

Requisitos:
    pip install optuna

Se asume la estructura del proyecto:
    evaluador.py
    varianza.py
    src/
        __init__.py
        configuraciones.py
        config.py
        runner.py
        rutinas.py
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd

try:
    import optuna
except ImportError as exc:
    raise SystemExit(
        "\nNo se encontró Optuna. Instálalo desde la carpeta del proyecto con:\n"
        "    python3 -m pip install optuna\n"
        "Luego vuelve a ejecutar:\n"
        "    python3 optuna_busqueda.py\n"
    ) from exc

import evaluador as ev
from src.configuraciones import X0, ESPACIO


# ---------------------------------------------------------------------
# Parámetros comunes: deben coincidir con el experimento de SA de Fran
# ---------------------------------------------------------------------

D_BASE = 0.12048064783849688
PRESUPUESTO_BUSQUEDA = 4000
PENALIZACION = 10_000_000
SEMILLA_TPE = 123

# Rangos disjuntos entre las dos corridas de Optuna y el SA de Fran:
# SA exploración: 2.000.000 a 2.003.999
# Optuna exploración: 3.000.000 a 3.003.999
# Optuna precisión: 4.000.000 a 4.003.999
SEMILLA_EXPLORACION = 3_000_000
SEMILLA_PRECISION = 4_000_000

DOMINIOS = {
    "h_R": list(range(2)),
    "h_PT": list(range(2)),
    "h_M": list(range(2)),
    "z_ap": list(range(6)),
    "z_re": list(range(6)),
    "z_pr": list(range(6)),
}

NOMBRES = tuple(DOMINIOS)


def estimar_objetivo(x: tuple, registros: dict) -> dict:
    """Estima C_tot y D_adm usando todos los registros acumulados de x."""
    est = ev.estimar(registros[x])
    c = float(est["C_tot"]["est"])
    d = float(est["D_adm"]["est"])

    # Misma función penalizada que el SA de Fran.
    if tuple(x) == tuple(X0):
        f = c
    else:
        f = c + PENALIZACION * max(0.0, d - D_BASE)

    # La base es factible por definición.
    factible = (tuple(x) == tuple(X0)) or (d <= D_BASE)

    return {
        "C_tot": c,
        "D_adm": d,
        "var_C": float(est["C_tot"]["var"]),
        "var_D": float(est["D_adm"]["var"]),
        "n_jornadas": int(len(registros[x])),
        "factible": bool(factible),
        "objetivo_penalizado": float(f),
    }


def ejecutar_corrida(
    nombre: str,
    n_jornadas: int,
    presupuesto: int,
    semilla_inicio: int,
    carpeta_salida: str,
    procesos: int = 1,
) -> dict:
    """Ejecuta un estudio TPE respetando un presupuesto de jornadas físicas."""

    if presupuesto % n_jornadas != 0:
        raise ValueError(
            f"El presupuesto ({presupuesto}) debe ser divisible por "
            f"n_jornadas ({n_jornadas})."
        )

    n_trials = presupuesto // n_jornadas
    if n_trials < 2:
        raise ValueError("Se requieren al menos dos evaluaciones.")

    print("\n" + "=" * 68)
    print(f"OPTUNA TPE — {nombre.upper()}")
    print("=" * 68)
    print(f"Jornadas por evaluación: {n_jornadas}")
    print(f"Número de evaluaciones:  {n_trials}")
    print(f"Presupuesto de búsqueda: {presupuesto} jornadas")
    print(f"Semillas: {semilla_inicio} a {semilla_inicio + presupuesto - 1}")
    print(f"d_base: {D_BASE:.12f}")
    print(f"Penalización: {PENALIZACION:,.0f}")
    print(f"Procesos: {procesos}")

    # Acumuladores: todas las jornadas de una misma configuración se conservan.
    registros: dict[tuple, pd.DataFrame] = {}
    historial: list[dict] = []
    siguiente_semilla = semilla_inicio
    jornadas_consumidas = 0

    sampler = optuna.samplers.TPESampler(
        seed=SEMILLA_TPE,
        n_startup_trials=10,
        multivariate=False,
    )
    study = optuna.create_study(
        direction="minimize",
        sampler=sampler,
        study_name=f"optuna_{nombre}",
    )

    def objetivo(trial: "optuna.trial.Trial") -> float:
        nonlocal siguiente_semilla, jornadas_consumidas

        x = tuple(
            trial.suggest_categorical(nombre_var, DOMINIOS[nombre_var])
            for nombre_var in NOMBRES
        )

        # Una semilla por jornada física. Ninguna se reutiliza.
        semillas = range(
            siguiente_semilla,
            siguiente_semilla + n_jornadas,
        )
        siguiente_semilla += n_jornadas

        nuevas = ev.simular(
            x,
            semillas=semillas,
            procesos=procesos,
        )

        if x in registros:
            registros[x] = pd.concat(
                [registros[x], nuevas],
                ignore_index=True,
            )
        else:
            registros[x] = nuevas

        jornadas_consumidas += len(nuevas)

        resultado = estimar_objetivo(x, registros)

        # Guardamos resultados de cada evaluación para auditar el recorrido.
        fila = {
            "trial": trial.number,
            "x": x,
            **dict(zip(NOMBRES, x)),
            **resultado,
            "jornadas_acumuladas_busqueda": jornadas_consumidas,
            "semilla_inicial": int(nuevas["semilla"].min()),
            "semilla_final": int(nuevas["semilla"].max()),
        }
        historial.append(fila)

        trial.set_user_attr("x", list(x))
        trial.set_user_attr("C_tot", resultado["C_tot"])
        trial.set_user_attr("D_adm", resultado["D_adm"])
        trial.set_user_attr("factible", resultado["factible"])
        trial.set_user_attr("n_jornadas_acumuladas", resultado["n_jornadas"])

        if (trial.number + 1) % 10 == 0 or trial.number + 1 == n_trials:
            print(
                f"Evaluaciones: {trial.number + 1}/{n_trials} | "
                f"Jornadas: {jornadas_consumidas}/{presupuesto} | "
                f"Configuraciones distintas: {len(registros)}"
            )

        return resultado["objetivo_penalizado"]

    study.optimize(
        objetivo,
        n_trials=n_trials,
        n_jobs=1,  # secuencial para que TPE use el historial de forma reproducible
        show_progress_bar=False,
    )

    if jornadas_consumidas != presupuesto:
        raise RuntimeError(
            f"Presupuesto inconsistente: se consumieron {jornadas_consumidas} "
            f"jornadas, pero se esperaban {presupuesto}."
        )

    # Resumen final: reestima cada configuración con TODOS sus registros.
    filas_config = []
    for x, datos in registros.items():
        resultado = estimar_objetivo(x, registros)
        filas_config.append({
            "x": x,
            **dict(zip(NOMBRES, x)),
            **resultado,
            "es_base": bool(tuple(x) == tuple(X0)),
        })

    resumen = pd.DataFrame(filas_config).sort_values(
        ["factible", "C_tot"],
        ascending=[False, True],
    ).reset_index(drop=True)

    candidatos = resumen[
        resumen["factible"] & (~resumen["es_base"])
    ].head(3).copy()

    historial_df = pd.DataFrame(historial)

    # Carpeta de salida. Se crea automáticamente dentro de resultados/Optuna/.
    carpeta = Path(carpeta_salida)
    carpeta.mkdir(parents=True, exist_ok=True)

    historial_df.to_csv(carpeta / "historial.csv", index=False)
    resumen.to_csv(carpeta / "configuraciones.csv", index=False)
    candidatos.to_csv(carpeta / "candidatos.csv", index=False)

    # Una fila por jornada física, con su configuración.
    observaciones = []
    for x, datos in registros.items():
        copia = datos.copy()
        for nombre_var, valor in zip(NOMBRES, x):
            copia[nombre_var] = valor
        observaciones.append(copia)

    pd.concat(observaciones, ignore_index=True).to_csv(
        carpeta / "jornadas.csv",
        index=False,
    )

    parametros = {
        "metodo": "Optuna TPE",
        "nombre_corrida": nombre,
        "d_base": D_BASE,
        "presupuesto_busqueda": presupuesto,
        "n_jornadas_por_evaluacion": n_jornadas,
        "n_evaluaciones": n_trials,
        "temperatura": None,
        "penalizacion": PENALIZACION,
        "semilla_inicio": semilla_inicio,
        "semilla_final": siguiente_semilla - 1,
        "semilla_tpe": SEMILLA_TPE,
        "n_startup_trials": 10,
        "procesos": procesos,
        "jornadas_consumidas": jornadas_consumidas,
        "configuraciones_distintas": len(registros),
        "candidatos_factibles": len(candidatos),
        "mejor_configuracion_factible": (
            list(candidatos.iloc[0][list(NOMBRES)].astype(int))
            if len(candidatos) else None
        ),
        "mejor_costo_factible": (
            float(candidatos.iloc[0]["C_tot"])
            if len(candidatos) else None
        ),
    }

    with open(carpeta / "parametros.json", "w", encoding="utf-8") as f:
        json.dump(parametros, f, indent=4, ensure_ascii=False)

    # Gráfico opcional: mejor costo factible acumulado tras cada evaluación.
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        mejores = []
        mejor = math.inf
        for fila in historial:
            if fila["factible"]:
                mejor = min(mejor, fila["C_tot"])
            mejores.append(mejor if math.isfinite(mejor) else np.nan)

        fig, ax = plt.subplots(figsize=(9, 4.8))
        ax.plot(
            np.arange(1, len(mejores) + 1),
            mejores,
            linewidth=1.6,
        )
        ax.set_title(f"Optuna TPE — mejor costo factible acumulado ({nombre})")
        ax.set_xlabel("Evaluación")
        ax.set_ylabel("Costo estimado [CLP/jornada]")
        ax.grid(True, alpha=0.25)
        fig.tight_layout()
        fig.savefig(carpeta / "evolucion_optuna.png", dpi=180)
        plt.close(fig)
    except ImportError:
        print(
            "Aviso: matplotlib no está instalado; se omitió el gráfico. "
            "Los CSV se guardaron correctamente."
        )

    print("\nRESULTADOS")
    print("-" * 68)
    print(f"Jornadas consumidas: {jornadas_consumidas}")
    print(f"Configuraciones distintas: {len(registros)}")
    print(f"Configuraciones factibles: {int(resumen['factible'].sum())}")
    if len(candidatos):
        print("\nTres mejores alternativas factibles:")
        print(
            candidatos[
                ["x", "n_jornadas", "C_tot", "D_adm"]
            ].to_string(index=False)
        )
    else:
        print("No se encontraron alternativas factibles distintas de la base.")
    print(f"\nArchivos guardados en: {carpeta.resolve()}")

    return {
        "study": study,
        "historial": historial_df,
        "configuraciones": resumen,
        "candidatos": candidatos,
        "jornadas": jornadas_consumidas,
        "carpeta": str(carpeta),
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Búsqueda de configuraciones con Optuna TPE."
    )
    parser.add_argument(
        "--procesos",
        type=int,
        default=1,
        help="Procesos para simular jornadas (por defecto: 1).",
    )
    parser.add_argument(
        "--solo",
        choices=["ambas", "exploracion", "precision"],
        default="ambas",
        help="Qué experimento ejecutar.",
    )
    args = parser.parse_args()

    if args.procesos < 1:
        parser.error("--procesos debe ser al menos 1.")

    if args.solo in ("ambas", "exploracion"):
        ejecutar_corrida(
            nombre="exploracion",
            n_jornadas=10,
            presupuesto=PRESUPUESTO_BUSQUEDA,
            semilla_inicio=SEMILLA_EXPLORACION,
            carpeta_salida=str(Path("resultados") / "Optuna" / "exploracion"),
            procesos=args.procesos,
        )

    if args.solo in ("ambas", "precision"):
        ejecutar_corrida(
            nombre="precision",
            n_jornadas=50,
            presupuesto=PRESUPUESTO_BUSQUEDA,
            semilla_inicio=SEMILLA_PRECISION,
            carpeta_salida=str(Path("resultados") / "Optuna" / "precision"),
            procesos=args.procesos,
        )


if __name__ == "__main__":
    main()
