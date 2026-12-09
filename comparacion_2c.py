"""Parte 2c - Comparación de SA y Optuna TPE."""

from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt

RESULTADOS = Path("resultados")
SALIDA = RESULTADOS / "2c_verificacion"
SALIDA.mkdir(parents=True, exist_ok=True)

B0 = 500
C_BASE = 986760.8521550817

corridas = [
    ("SA", "exploracion"),
    ("SA", "precision"),
    ("Optuna", "exploracion"),
    ("Optuna", "precision"),
]

filas = []
trayectorias = []

fig, ax = plt.subplots(figsize=(9, 5))

colores = {
    "SA": "tab:blue",
    "Optuna": "tab:orange",
}

estilos = {
    "exploracion": "-",
    "precision": "--",
}

for metodo, fase in corridas:

    carpeta = RESULTADOS / metodo / fase

    hist = pd.read_csv(carpeta / "historial.csv")
    conf = pd.read_csv(carpeta / "configuraciones.csv")

    factibles = conf[conf["factible"] == True]
    mejor = factibles.sort_values("C_tot").iloc[0]

    if metodo == "SA":

        jornadas = hist["jornadas"]
        evolucion = hist["mejor_costo_factible"]

        iteraciones = len(hist)
        evaluaciones = 2 * iteraciones

    else:

        jornadas = hist["jornadas_acumuladas_busqueda"]

        # Conservar la estimación vigente de cada configuración.
        # No utilizar el mínimo histórico de estimaciones antiguas.
        estimaciones = {}
        evolucion = []

        for fila in hist.itertuples():

            estimaciones[fila.x] = (
                fila.C_tot,
                fila.factible,
            )

            costos_factibles = [
                costo
                for costo, factible in estimaciones.values()
                if factible
            ]

            evolucion.append(
                min(costos_factibles)
                if costos_factibles
                else float("nan")
            )

        iteraciones = len(hist)
        evaluaciones = len(hist)

    jornadas_totales = jornadas + B0

    # Comprobar coherencia entre historial y resultado final.
    ultimo_costo = float(list(evolucion)[-1])

    assert abs(ultimo_costo - mejor["C_tot"]) < 0.01, (
        f"Inconsistencia en {metodo} {fase}"
    )

    filas.append({
        "metodo": metodo,
        "fase": fase,
        "iteraciones": iteraciones,
        "evaluaciones": evaluaciones,
        "jornadas_busqueda": int(jornadas.iloc[-1]),
        "jornadas_auxiliares": B0,
        "jornadas_totales": int(jornadas_totales.iloc[-1]),
        "configuraciones_distintas": len(conf),
        "configuraciones_factibles": len(factibles),
        "mejor_x": mejor["x"],
        "mejor_costo": mejor["C_tot"],
        "insatisfaccion": mejor["D_adm"],
        "jornadas_mejor_x": mejor["n_jornadas"],
        "reduccion_costo_pct": (
            100 * (C_BASE - mejor["C_tot"]) / C_BASE
        ),
    })

    trayectorias.append(pd.DataFrame({
        "metodo": metodo,
        "fase": fase,
        "jornadas_totales": jornadas_totales,
        "mejor_costo_factible": evolucion,
    }))

    ax.plot(
        jornadas_totales,
        evolucion,
        color=colores[metodo],
        linestyle=estilos[fase],
        linewidth=1.5,
        label=f"{metodo} - {fase}",
    )

ax.axhline(
    C_BASE,
    color="gray",
    linestyle=":",
    linewidth=1.5,
    label="Referencia base",
)

ax.set_xlabel("Jornadas contabilizadas")
ax.set_ylabel("Mejor costo factible estimado (CLP)")
ax.legend()
ax.grid(alpha=0.25)

fig.tight_layout()

fig.savefig(
    SALIDA / "comparacion_trayectorias.png",
    dpi=300,
    bbox_inches="tight",
)

plt.close(fig)

# Tabla comparativa de las cuatro búsquedas.
comparacion = pd.DataFrame(filas)

comparacion.to_csv(
    SALIDA / "comparacion_busquedas_corregida.csv",
    index=False,
)

pd.concat(trayectorias, ignore_index=True).to_csv(
    SALIDA / "trayectorias_comparadas.csv",
    index=False,
)

# Comparar estimaciones de búsqueda con verificación independiente.
intervalos = pd.read_csv(
    SALIDA / "intervalos_simultaneos_2c.csv"
)

verificacion = pd.read_csv(
    SALIDA / "resumen_muestras_2c.csv"
)

tabla = intervalos.merge(
    verificacion[
        [
            "etiqueta",
            "C_tot_estimado",
            "D_adm_estimado",
        ]
    ],
    on="etiqueta",
)

tabla["diferencia_costo"] = (
    tabla["C_tot_estimado"] - tabla["C_busqueda"]
)

tabla.to_csv(
    SALIDA / "comparacion_busqueda_verificacion.csv",
    index=False,
)

print("\nCOMPARACIÓN DE ALGORITMOS\n")
print(comparacion.to_string(index=False))

print("\nCOMPARACIÓN CON VERIFICACIÓN INDEPENDIENTE\n")

print(tabla[
    [
        "etiqueta",
        "origenes",
        "C_busqueda",
        "C_tot_estimado",
        "diferencia_costo",
        "factibilidad_respaldada",
    ]
].to_string(index=False))

print(f"\nResultados guardados en {SALIDA}")