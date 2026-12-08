#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Ranking & Selection de la Parte 2.d mediante el procedimiento de Rinott.

- Selecciona automaticamente los tres candidatos factibles con menor costo
  reestimado en la verificacion de 2.c, mas la configuracion base.
- Usa observaciones nuevas e independientes de busqueda y verificacion.
- Usa el evaluador comun y el estimador E2 (post-estratificacion por N).
- No utiliza CRN: Rinott requiere sistemas independientes.

Ejecutar desde la raiz del proyecto:
    python3 ranking_seleccion.py
"""

from __future__ import annotations

import ast
import sys
from pathlib import Path

import numpy as np
import pandas as pd


# ---------------------------------------------------------------------
# PARAMETROS DEL EXPERIMENTO
# ---------------------------------------------------------------------

ALFA = 0.05
DELTA_CLP = 10_000.0       # Zona de indiferencia: aprox. 1% del costo base
N0 = 50                    # Tamano piloto; n0 >= 10 segun el capitulo 8
K_SISTEMAS = 4             # Base + tres candidatos
H_RINOTT = 3.074           # Tabla 8.3 Bank (1998), alfa=0.05, n0=50, k=4
SEMILLA_INICIAL = 6_000_000
PROCESOS = 1

NOMBRE_CARPETA_2C = "2c_verificacion"
NOMBRE_CARPETA_SALIDA = "2d_ranking_seleccion"


# ---------------------------------------------------------------------
# RUTAS E IMPORTACION DEL EVALUADOR
# ---------------------------------------------------------------------

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

try:
    import evaluador as ev
    from src.configuraciones import X0
except Exception as exc:
    raise RuntimeError(
        "No pude importar evaluador.py o src/configuraciones.py. "
        "Deja ranking_seleccion.py en la raiz del proyecto, junto a "
        "evaluador.py y la carpeta src."
    ) from exc


def buscar_archivo(nombre: str) -> Path:
    """Busca un CSV de 2.c en las ubicaciones habituales del proyecto."""
    candidatos = [
        ROOT / "resultados" / NOMBRE_CARPETA_2C / nombre,
        ROOT / "resultados_2c" / nombre,
        ROOT / NOMBRE_CARPETA_2C / nombre,
    ]
    for ruta in candidatos:
        if ruta.exists():
            return ruta

    # Respaldo: buscar recursivamente, excluyendo carpetas de entorno.
    encontrados = []
    for ruta in ROOT.rglob(nombre):
        partes = set(ruta.parts)
        if ".venv" in partes or "venv" in partes or "__pycache__" in partes:
            continue
        encontrados.append(ruta)

    if encontrados:
        # Preferir una ruta dentro de "resultados".
        encontrados.sort(
            key=lambda p: (0 if "resultados" in p.parts else 1, len(p.parts))
        )
        return encontrados[0]

    raise FileNotFoundError(
        f"No encuentro {nombre}. Debe estar en resultados/2c_verificacion "
        "o resultados_2c."
    )


def carpeta_salida() -> Path:
    ruta = ROOT / "resultados" / NOMBRE_CARPETA_SALIDA
    ruta.mkdir(parents=True, exist_ok=True)
    return ruta


# ---------------------------------------------------------------------
# CONTROL DE SEMILLAS
# ---------------------------------------------------------------------

def semillas_ya_utilizadas() -> set[int]:
    """Lee columnas 'semilla' existentes en CSV del proyecto para no repetirlas."""
    usadas: set[int] = set()
    carpetas = [ROOT / "resultados", ROOT / "resultados_2c"]
    vistos: set[Path] = set()

    for carpeta in carpetas:
        if not carpeta.exists():
            continue
        for archivo in carpeta.rglob("*.csv"):
            if archivo in vistos:
                continue
            vistos.add(archivo)
            try:
                df = pd.read_csv(archivo, usecols=lambda c: c == "semilla")
                if "semilla" in df.columns:
                    vals = pd.to_numeric(df["semilla"], errors="coerce").dropna()
                    usadas.update(vals.astype("int64").tolist())
            except (ValueError, pd.errors.EmptyDataError, UnicodeDecodeError):
                continue
            except Exception:
                # Un CSV ajeno o mal formado no debe impedir el procedimiento.
                continue
    return usadas


def siguiente_rango_libre(usadas: set[int], inicio: int, cantidad: int) -> int:
    """Devuelve el primer inicio de rango consecutivo que no colisiona."""
    candidato = inicio
    while any(s in usadas for s in range(candidato, candidato + cantidad)):
        candidato += cantidad
    return candidato


# ---------------------------------------------------------------------
# SELECCION DEL CONJUNTO DE SISTEMAS
# ---------------------------------------------------------------------

def cargar_sistemas() -> tuple[list[dict], pd.DataFrame]:
    ruta_ic = buscar_archivo("intervalos_simultaneos_2c.csv")
    ruta_muestras = buscar_archivo("resumen_muestras_2c.csv")

    ic = pd.read_csv(ruta_ic)
    muestras = pd.read_csv(ruta_muestras)

    requeridas_ic = {"etiqueta", "x", "factibilidad_respaldada"}
    requeridas_m = {"etiqueta", "x", "C_tot_estimado"}
    if not requeridas_ic.issubset(ic.columns):
        raise ValueError(
            f"{ruta_ic} no contiene las columnas requeridas: {requeridas_ic}"
        )
    if not requeridas_m.issubset(muestras.columns):
        raise ValueError(
            f"{ruta_muestras} no contiene las columnas requeridas: {requeridas_m}"
        )

    ic["factibilidad_respaldada"] = (
        ic["factibilidad_respaldada"]
        .astype(str).str.strip().str.lower()
        .map({"true": True, "1": True, "yes": True, "false": False, "0": False})
    )
    if ic["factibilidad_respaldada"].isna().any():
        raise ValueError("No pude interpretar la columna factibilidad_respaldada.")

    # Solo candidatos (no BASE) cuya factibilidad quedó respaldada en 2.c.
    factibles = ic[ic["factibilidad_respaldada"] & (ic["etiqueta"] != "BASE")].copy()
    verificados = muestras[muestras["etiqueta"] != "BASE"].copy()

    tabla = factibles.merge(
        verificados[["etiqueta", "x", "C_tot_estimado"]],
        on=["etiqueta", "x"],
        how="inner",
        validate="one_to_one",
    )
    if len(tabla) < 3:
        raise ValueError(
            f"Solo hay {len(tabla)} candidatos con factibilidad respaldada "
            "y costo verificado; se necesitan al menos tres para este diseño."
        )

    # Los tres mejores se determinan con el costo de la verificacion independiente
    # de 2.c, no con el costo optimista observado durante la busqueda.
    mejores = tabla.sort_values("C_tot_estimado").head(3).copy()

    sistemas = [{
        "etiqueta": "BASE",
        "x": tuple(X0),
        "origen": "Configuracion base",
        "C_verificacion_2c": float(
            muestras.loc[muestras["etiqueta"] == "BASE", "C_tot_estimado"].iloc[0]
        ),
    }]

    for _, fila in mejores.iterrows():
        sistemas.append({
            "etiqueta": str(fila["etiqueta"]),
            "x": tuple(ast.literal_eval(str(fila["x"]))),
            "origen": str(fila.get("origenes", fila.get("metodos_origen", "Candidato 2.c"))),
            "C_verificacion_2c": float(fila["C_tot_estimado"]),
        })

    if len({s["x"] for s in sistemas}) != K_SISTEMAS:
        raise ValueError("La base y los tres candidatos no son configuraciones distintas.")

    return sistemas, mejores


# ---------------------------------------------------------------------
# RINOTT + EVALUADOR E2
# ---------------------------------------------------------------------

def estimar_costo(registros: pd.DataFrame) -> dict:
    resultado = ev.estimar(registros)
    return resultado["C_tot"]


def simular_sistema(x: tuple, semillas: list[int]) -> pd.DataFrame:
    return ev.simular(x=x, semillas=semillas, procesos=PROCESOS)


def ejecutar() -> None:
    salida = carpeta_salida()
    sistemas, mejores = cargar_sistemas()

    print("\n" + "=" * 72)
    print("PARTE 2.d — RANKING & SELECTION: PROCEDIMIENTO DE RINOTT")
    print("=" * 72)
    print(f"Alfa: {ALFA}")
    print(f"Zona de indiferencia delta: ${DELTA_CLP:,.0f} CLP/jornada")
    print(f"Piloto n0: {N0} jornadas por sistema")
    print(f"Numero de sistemas k: {K_SISTEMAS}")
    print(f"Constante h de Rinott: {H_RINOTT}")
    print("\nSistemas que se compararan:")
    for s in sistemas:
        print(
            f"  {s['etiqueta']}: x={s['x']} | "
            f"costo verificacion 2.c=${s['C_verificacion_2c']:,.2f}"
        )

    # Asegurar semillas nuevas respecto de busqueda, validacion y 2.c.
    usadas = semillas_ya_utilizadas()
    total_piloto = K_SISTEMAS * N0
    semilla = siguiente_rango_libre(usadas, SEMILLA_INICIAL, total_piloto)

    registros: dict[str, pd.DataFrame] = {}
    resumen_piloto = []
    semilla_actual = semilla

    print("\nETAPA 1: simulacion piloto")
    for sistema in sistemas:
        semillas = list(range(semilla_actual, semilla_actual + N0))
        semilla_actual += N0
        nuevas = simular_sistema(sistema["x"], semillas)
        registros[sistema["etiqueta"]] = nuevas

        est = estimar_costo(nuevas)
        # E2 entrega Var(media estratificada). Se convierte a desviacion
        # equivalente de una observacion: S_i = sqrt(n0 * Var(E2)).
        s_equiv = float(np.sqrt(max(0.0, N0 * est["var"])))

        resumen_piloto.append({
            "etiqueta": sistema["etiqueta"],
            "x": str(sistema["x"]),
            "n0": N0,
            "semilla_inicial": semillas[0],
            "semilla_final": semillas[-1],
            "n_estratos_E2": int(ev.estimar(nuevas)["n_estratos"]),
            "C_tot_piloto_E2": float(est["est"]),
            "var_C_tot_E2": float(est["var"]),
            "S_i_equivalente": s_equiv,
            "n_jornadas_verificacion_2c": 500,
            "C_verificacion_2c": sistema["C_verificacion_2c"],
        })
        print(
            f"  {sistema['etiqueta']}: C_E2=${est['est']:,.2f}, "
            f"S_i equivalente=${s_equiv:,.2f}"
        )

    # Etapa 2: n_i total de Rinott. h corresponde exactamente a
    # alpha=.05, n0=50 y k=4 en la tabla mostrada en el Cap. 8.
    df_piloto = pd.DataFrame(resumen_piloto)
    tamanos = []
    for fila in resumen_piloto:
        n_objetivo = max(
            N0,
            int(np.ceil((H_RINOTT * fila["S_i_equivalente"] / DELTA_CLP) ** 2)),
        )
        tamanos.append({
            "etiqueta": fila["etiqueta"],
            "x": fila["x"],
            "n0": N0,
            "S_i_equivalente": fila["S_i_equivalente"],
            "h_Rinott": H_RINOTT,
            "delta_CLP": DELTA_CLP,
            "n_total_Rinott": n_objetivo,
            "n_adicionales": n_objetivo - N0,
        })

    df_tamanos = pd.DataFrame(tamanos)
    print("\nETAPA 2: tamanos muestrales y simulaciones adicionales")
    for fila in tamanos:
        etiqueta = fila["etiqueta"]
        n_extra = int(fila["n_adicionales"])
        print(f"  {etiqueta}: n_i={fila['n_total_Rinott']} (adicionales={n_extra})")
        if n_extra > 0:
            semillas = list(range(semilla_actual, semilla_actual + n_extra))
            semilla_actual += n_extra
            adicionales = simular_sistema(
                next(s["x"] for s in sistemas if s["etiqueta"] == etiqueta),
                semillas,
            )
            registros[etiqueta] = pd.concat(
                [registros[etiqueta], adicionales], ignore_index=True
            )

    # Estimacion final E2 con piloto + adicionales.
    resumen_final = []
    medias = {}
    for sistema in sistemas:
        etiqueta = sistema["etiqueta"]
        reg = registros[etiqueta]
        est = estimar_costo(reg)
        medias[etiqueta] = float(est["est"])
        resumen_final.append({
            "etiqueta": etiqueta,
            "x": str(sistema["x"]),
            "origen": sistema["origen"],
            "n_jornadas_finales": len(reg),
            "n_estratos_E2": int(ev.estimar(reg)["n_estratos"]),
            "C_tot_E2_final": float(est["est"]),
            "var_C_tot_E2": float(est["var"]),
            "error_estandar_E2": float(np.sqrt(est["var"])),
            "IC95_inferior_E2": float(est["ic"][0]),
            "IC95_superior_E2": float(est["ic"][1]),
            "C_verificacion_2c": sistema["C_verificacion_2c"],
        })

    ganador = min(resumen_final, key=lambda r: r["C_tot_E2_final"])
    mejor_media = float(ganador["C_tot_E2_final"])

    # Intervalos MCB para minimizacion, segun el paso 6 de Rinott del Cap. 8:
    # [min{0, Xi - min_{l != i} Xl - delta},
    #  max{0, Xi - min_{l != i} Xl + delta}].
    for fila in resumen_final:
        otros = [medias[e] for e in medias if e != fila["etiqueta"]]
        min_otros = min(otros)
        diferencia = fila["C_tot_E2_final"] - min_otros
        fila["mejor_costo_otras_configuraciones"] = min_otros
        fila["diferencia_vs_mejor_otra"] = diferencia
        fila["MCB_inferior_Rinott"] = min(0.0, diferencia - DELTA_CLP)
        fila["MCB_superior_Rinott"] = max(0.0, diferencia + DELTA_CLP)
        fila["seleccionada"] = fila["etiqueta"] == ganador["etiqueta"]

    df_final = pd.DataFrame(resumen_final).sort_values("C_tot_E2_final")
    jornadas_totales = sum(len(df) for df in registros.values())

    # Guardar archivos y registros por sistema.
    df_piloto.to_csv(salida / "resultados_piloto.csv", index=False)
    df_tamanos.to_csv(salida / "tamanos_muestrales.csv", index=False)
    df_final.to_csv(salida / "resultados_finales.csv", index=False)

    carpeta_jornadas = salida / "jornadas"
    carpeta_jornadas.mkdir(exist_ok=True)
    for etiqueta, reg in registros.items():
        reg.to_csv(carpeta_jornadas / f"jornadas_{etiqueta}.csv", index=False)

    semillas_usadas = []
    for etiqueta, reg in registros.items():
        if "semilla" in reg.columns:
            semillas_usadas.extend(
                {"etiqueta": etiqueta, "semilla": int(s)}
                for s in reg["semilla"].tolist()
            )
    pd.DataFrame(semillas_usadas).to_csv(
        salida / "semillas_utilizadas.csv", index=False
    )

    texto = [
        "PARTE 2.d — RANKING & SELECTION (RINOTT)",
        "=" * 58,
        f"Alfa: {ALFA}",
        f"Zona de indiferencia: ${DELTA_CLP:,.0f} CLP por jornada",
        f"Piloto: n0={N0} por sistema",
        f"Sistemas: k={K_SISTEMAS}",
        f"Constante h: {H_RINOTT} (tabla de Rinott, alfa=0.05, n0=50, k=4)",
        "Estimador de costo: E2, post-estratificacion por N.",
        "Muestras independientes entre sistemas; no se utilizaron CRN.",
        "Semillas nuevas y disjuntas de las etapas anteriores.",
        f"Jornadas fisicas totales R&S: {jornadas_totales}",
        "",
        "CONFIGURACIONES COMPARADAS:",
    ]
    for fila in resumen_final:
        texto.append(
            f"{fila['etiqueta']}: x={fila['x']}, "
            f"n={fila['n_jornadas_finales']}, "
            f"C_E2=${fila['C_tot_E2_final']:,.2f}"
        )
    texto += [
        "",
        f"CONFIGURACION SELECCIONADA: {ganador['etiqueta']}",
        f"x={ganador['x']}",
        f"Costo E2 final=${ganador['C_tot_E2_final']:,.2f} CLP/jornada",
        "",
        "La seleccion se realiza minimizando el costo promedio final.",
        "Los intervalos MCB se incluyen en resultados_finales.csv.",
        "La zona delta define diferencias de costo menores a ese umbral como",
        "practicamente despreciables para el procedimiento de seleccion.",
    ]
    (salida / "resumen_2d.txt").write_text("\n".join(texto), encoding="utf-8")

    print("\n" + "=" * 72)
    print("RESULTADO FINAL")
    print("=" * 72)
    print(df_final[[
        "etiqueta", "C_tot_E2_final", "n_jornadas_finales",
        "MCB_inferior_Rinott", "MCB_superior_Rinott", "seleccionada"
    ]].to_string(index=False))
    print(
        f"\nSeleccion: {ganador['etiqueta']} — x={ganador['x']} "
        f"— costo=${ganador['C_tot_E2_final']:,.2f} CLP/jornada"
    )
    print(f"Jornadas fisicas totales: {jornadas_totales}")
    print(f"Resultados guardados en: {salida}")


if __name__ == "__main__":
    ejecutar()
