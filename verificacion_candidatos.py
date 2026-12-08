#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Verificación de candidatos para la Parte 2.c.

Ejecutar desde la carpeta raíz del proyecto:
    python3 verificacion_candidatos.py

Lee directamente:
    resultados/SA/exploracion/
    resultados/SA/precision/
    resultados/Optuna/exploracion/
    resultados/Optuna/precision/

Simula jornadas nuevas para la base y para el pool deduplicado de candidatos,
estima con E2 (evaluador.py) y calcula intervalos simultáneos Bonferroni-Welch
para mu_D(x) - mu_D(x0), con alfa familiar 0.05.

Los resultados se guardan en:
    resultados/2c_verificacion/

Antes de ejecutar, confirmar que el rango de semillas elegido no se haya usado
en ninguna otra etapa del proyecto.
"""

from __future__ import annotations

import argparse
import ast
import math
from pathlib import Path

import pandas as pd

import evaluador as ev
from src.configuraciones import X0, ESPACIO


RAIZ = Path(__file__).resolve().parent
CARPETAS = {
    "SA_exploracion": (Path("resultados/SA/exploracion"), "SA", "exploracion"),
    "SA_precision": (Path("resultados/SA/precision"), "SA", "precision"),
    "Optuna_exploracion": (Path("resultados/Optuna/exploracion"), "Optuna TPE", "exploracion"),
    "Optuna_precision": (Path("resultados/Optuna/precision"), "Optuna TPE", "precision"),
}
X_COLS = ["h_R", "h_PT", "h_M", "z_ap", "z_re", "z_pr"]


def resolver(ruta: str | Path) -> Path:
    """Resuelve rutas relativas desde la carpeta del proyecto."""
    p = Path(ruta)
    return p if p.is_absolute() else RAIZ / p


def interpretar_x(valor, fila: pd.Series) -> tuple[int, ...]:
    """Lee x desde su representación textual o desde las seis columnas."""
    x = None
    if pd.notna(valor):
        try:
            parsed = ast.literal_eval(str(valor))
            x = tuple(int(v) for v in parsed)
        except (ValueError, SyntaxError, TypeError):
            x = None

    if x is None or len(x) != 6:
        if all(col in fila.index and pd.notna(fila[col]) for col in X_COLS):
            x = tuple(int(fila[col]) for col in X_COLS)
        else:
            raise ValueError(
                "No pude reconstruir la configuración x. "
                "Se necesita la columna 'x' o las seis columnas de decisión."
            )

    x = tuple(x)
    if x not in ESPACIO:
        raise ValueError(f"Configuración fuera del espacio permitido: {x}")
    return x


def cargar_pool() -> pd.DataFrame:
    """Lee los tres candidatos de cada corrida y elimina configuraciones repetidas."""
    filas = []

    for corrida, (carpeta_rel, metodo, fase) in CARPETAS.items():
        carpeta = resolver(carpeta_rel)
        archivo = carpeta / "candidatos.csv"
        if not archivo.exists():
            raise FileNotFoundError(
                f"No encuentro {archivo}. Comprueba que SA y Optuna hayan terminado "
                "y que Optuna haya guardado sus resultados dentro de resultados/Optuna/."
            )

        df = pd.read_csv(archivo)
        if df.empty:
            print(f"Aviso: {archivo} no contiene candidatos.")
            continue

        for _, row in df.iterrows():
            x = interpretar_x(row.get("x", None), row)
            c = float(row["C_tot"])
            d = float(row["D_adm"])
            n = int(row["n_jornadas"]) if "n_jornadas" in row and pd.notna(row["n_jornadas"]) else 0

            filas.append({
                "corrida_origen": corrida,
                "metodo": metodo,
                "fase": fase,
                "x": x,
                **dict(zip(X_COLS, x)),
                "C_busqueda": c,
                "D_busqueda": d,
                "n_busqueda": n,
            })

    if not filas:
        raise ValueError("No se encontraron candidatos en las cuatro carpetas.")

    todos = pd.DataFrame(filas)

    # Mantener un registro de todas las corridas donde apareció cada x.
    dedup = []
    for x, grupo in todos.groupby("x", sort=False):
        mejor = grupo.sort_values(["C_busqueda", "n_busqueda"], ascending=[True, False]).iloc[0]
        dedup.append({
            **mejor.to_dict(),
            "origenes": "; ".join(grupo["corrida_origen"].astype(str).unique()),
            "metodos_origen": "; ".join(grupo["metodo"].astype(str).unique()),
            "fases_origen": "; ".join(grupo["fase"].astype(str).unique()),
        })

    return pd.DataFrame(dedup).sort_values("C_busqueda").reset_index(drop=True)


def a_bool(serie: pd.Series) -> pd.Series:
    """Convierte columnas booleanas guardadas como texto o números."""
    if serie.dtype == bool:
        return serie
    return serie.astype(str).str.strip().str.lower().isin(
        ["true", "1", "1.0", "si", "sí", "yes"]
    )


def resumen_corridas() -> pd.DataFrame:
    """Resume presupuesto, exploración y mejor resultado de cada corrida."""
    filas = []

    for corrida, (carpeta_rel, metodo, fase) in CARPETAS.items():
        carpeta = resolver(carpeta_rel)
        archivo_params = carpeta / "parametros.json"
        archivo_conf = carpeta / "configuraciones.csv"
        archivo_hist = carpeta / "historial.csv"

        if not archivo_params.exists() or not archivo_conf.exists():
            raise FileNotFoundError(
                f"Faltan parametros.json o configuraciones.csv en {carpeta}"
            )

        import json
        with open(archivo_params, "r", encoding="utf-8") as f:
            params = json.load(f)
        conf = pd.read_csv(archivo_conf)

        if "factible" in conf.columns:
            factibles = conf[a_bool(conf["factible"])]
        else:
            # Respaldo por si el CSV no guardó la columna booleana.
            factibles = conf.iloc[0:0]

        if not factibles.empty:
            mejor = factibles.sort_values("C_tot").iloc[0]
            mejor_costo = float(mejor["C_tot"])
            mejor_x = str(mejor.get("x", ""))
        else:
            mejor_costo = math.nan
            mejor_x = ""

        n_hist = 0
        mejor_final_hist = math.nan
        evaluaciones_hist = 0
        if archivo_hist.exists():
            hist = pd.read_csv(archivo_hist)
            n_hist = len(hist)
            evaluaciones_hist = len(hist)
            if {"factible", "C_tot"}.issubset(hist.columns):
                h_ok = hist[a_bool(hist["factible"])]
                if not h_ok.empty:
                    mejor_final_hist = float(h_ok["C_tot"].min())

        presupuesto = params.get("presupuesto", params.get("presupuesto_busqueda", 0))
        jornadas = params.get("jornadas_consumidas", 0)
        evaluaciones = params.get(
            "iteraciones",
            params.get("n_evaluaciones", evaluaciones_hist)
        )

        filas.append({
            "corrida": corrida,
            "metodo": metodo,
            "fase": fase,
            "presupuesto_jornadas": int(presupuesto or 0),
            "jornadas_consumidas": int(jornadas or 0),
            "evaluaciones": int(evaluaciones or 0),
            "configuraciones_distintas": int(
                params.get("configuraciones_distintas", conf["x"].nunique() if "x" in conf else len(conf))
            ),
            "configuraciones_factibles": int(a_bool(conf["factible"]).sum()) if "factible" in conf else 0,
            "mejor_costo_factible": mejor_costo,
            "mejor_x_factible": mejor_x,
            "evaluaciones_con_historial": n_hist,
            "mejor_costo_factible_observado_en_historial": mejor_final_hist,
        })

    return pd.DataFrame(filas)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Verifica estadísticamente los candidatos de SA y Optuna para la Parte 2.c."
    )
    parser.add_argument("--n-jornadas", type=int, default=500,
                        help="Jornadas nuevas por configuración, incluida la base (default: 500).")
    parser.add_argument("--semilla-inicio", type=int, default=5_000_000,
                        help="Primera semilla nueva; debe ser inédita en todo el proyecto.")
    parser.add_argument("--procesos", type=int, default=1,
                        help="Procesos paralelos para simular cada configuración.")
    parser.add_argument("--salida", default="resultados/2c_verificacion",
                        help="Carpeta de salida, relativa a la raíz del proyecto.")
    args = parser.parse_args()

    if args.n_jornadas < 2:
        parser.error("--n-jornadas debe ser al menos 2.")
    if args.procesos < 1:
        parser.error("--procesos debe ser al menos 1.")

    salida = resolver(args.salida)
    salida.mkdir(parents=True, exist_ok=True)

    print("Leyendo candidatos directamente desde resultados/ ...", flush=True)
    candidatos = cargar_pool()
    x0 = tuple(X0)

    candidatos = candidatos[candidatos["x"] != x0].reset_index(drop=True)
    m = len(candidatos)
    if m == 0:
        raise ValueError("No hay candidatos alternativos para comparar con la base.")

    print(f"Candidatos únicos: {m}; comparaciones simultáneas: {m}.", flush=True)
    print(f"Jornadas nuevas por configuración: {args.n_jornadas}.", flush=True)
    print(f"Jornadas físicas totales: {(m + 1) * args.n_jornadas}.", flush=True)

    # Una muestra independiente y semillas exclusivas para cada configuración.
    registros = {}
    resumen_muestras = []
    semilla = args.semilla_inicio
    orden = [("BASE", x0)] + [
        (f"C{i + 1:02d}", tuple(row["x"]))
        for i, row in candidatos.iterrows()
    ]

    for etiqueta, x in orden:
        semillas = list(range(semilla, semilla + args.n_jornadas))
        semilla += args.n_jornadas

        print(
            f"[2.c] {etiqueta}: x={x} | {len(semillas)} jornadas "
            f"| semillas {semillas[0]}–{semillas[-1]}",
            flush=True,
        )
        reg = ev.simular(x=x, semillas=semillas, procesos=args.procesos)
        registros[etiqueta] = reg

        reg_guardar = reg.copy()
        reg_guardar.insert(0, "etiqueta", etiqueta)
        reg_guardar.insert(1, "x", str(x))
        reg_guardar.to_csv(salida / f"jornadas_{etiqueta}.csv", index=False)

        estimacion = ev.estimar(reg)
        resumen_muestras.append({
            "etiqueta": etiqueta,
            "x": str(x),
            "n_jornadas": len(reg),
            "semilla_inicial": semillas[0],
            "semilla_final": semillas[-1],
            "n_estratos_E2": estimacion["n_estratos"],
            "C_tot_estimado": estimacion["C_tot"]["est"],
            "D_adm_estimado": estimacion["D_adm"]["est"],
            "var_C_tot": estimacion["C_tot"]["var"],
            "var_D_adm": estimacion["D_adm"]["var"],
        })

    # Bonferroni: IC bilaterales simultáneos con cobertura familiar >= 95%.
    alfa_familiar = 0.05
    alfa_individual = alfa_familiar / m
    base = registros["BASE"]
    resultados = []

    for i, row in candidatos.iterrows():
        etiqueta = f"C{i + 1:02d}"
        dif = ev.diferencia(
            registros[etiqueta],
            base,
            ind="D_adm",
            alfa=alfa_individual,
        )

        resultados.append({
            "etiqueta": etiqueta,
            "x": str(tuple(row["x"])),
            "origenes": row["origenes"],
            "metodos_origen": row["metodos_origen"],
            "fases_origen": row["fases_origen"],
            "C_busqueda": row["C_busqueda"],
            "D_busqueda": row["D_busqueda"],
            "n_busqueda": row["n_busqueda"],
            "delta_D_estimado": dif["est"],
            "error_estandar": math.sqrt(dif["var"]),
            "grados_libertad_Welch": dif["gl"],
            "IC_simultaneo_inferior": dif["ic"][0],
            "IC_simultaneo_superior": dif["ic"][1],
            "factibilidad_respaldada": bool(dif["ic"][1] <= 0),
            "alfa_individual_Bonferroni": alfa_individual,
            "n_jornadas_verificacion": args.n_jornadas,
        })

    resultados_df = pd.DataFrame(resultados).sort_values(
        ["factibilidad_respaldada", "C_busqueda"],
        ascending=[False, True],
    ).reset_index(drop=True)

    muestras_df = pd.DataFrame(resumen_muestras)
    busquedas_df = resumen_corridas()

    candidatos.to_csv(salida / "pool_candidatos_deduplicados.csv", index=False)
    resultados_df.to_csv(salida / "intervalos_simultaneos_2c.csv", index=False)
    muestras_df.to_csv(salida / "resumen_muestras_2c.csv", index=False)
    busquedas_df.to_csv(salida / "comparacion_busquedas.csv", index=False)

    with open(salida / "resumen_2c.txt", "w", encoding="utf-8") as f:
        f.write("PARTE 2.c - VERIFICACIÓN ESTADÍSTICA DE CANDIDATOS\n")
        f.write(f"Configuración base: {x0}\n")
        f.write(f"Alternativas únicas: {m}\n")
        f.write(f"Jornadas nuevas por configuración: {args.n_jornadas}\n")
        f.write(f"Jornadas físicas totales: {(m + 1) * args.n_jornadas}\n")
        f.write(f"Alfa familiar: {alfa_familiar}\n")
        f.write(f"Alfa individual Bonferroni: {alfa_individual:.10f}\n")
        f.write("Estimador: post-estratificación E2 por N.\n")
        f.write("Comparaciones: muestras independientes; Welch-Satterthwaite.\n")
        f.write("Factibilidad respaldada si el extremo superior del IC simultáneo "
                "de mu_D(x)-mu_D(x0) es <= 0.\n\n")
        f.write("INTERVALOS Y FACTIBILIDAD:\n")
        f.write(resultados_df[[
            "etiqueta", "x", "delta_D_estimado",
            "IC_simultaneo_inferior", "IC_simultaneo_superior",
            "factibilidad_respaldada"
        ]].to_string(index=False))
        f.write("\n\nCOMPARACIÓN DE LAS BÚSQUEDAS:\n")
        f.write(busquedas_df.to_string(index=False))

    print("\n=== Intervalos simultáneos y factibilidad ===")
    print(resultados_df[[
        "etiqueta", "x", "delta_D_estimado",
        "IC_simultaneo_inferior", "IC_simultaneo_superior",
        "factibilidad_respaldada"
    ]].to_string(index=False))

    print("\n=== Comparación de las cuatro búsquedas ===")
    print(busquedas_df.to_string(index=False))

    n_factibles = int(resultados_df["factibilidad_respaldada"].sum())
    print(f"\nConfiguraciones con factibilidad respaldada: {n_factibles}/{m}")
    print(f"Resultados guardados en: {salida}")


if __name__ == "__main__":
    main()
