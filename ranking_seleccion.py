#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Parte 2.d — Ranking & Selection mediante Rinott, conservando el estimador E2.

Unidad experimental de Rinott:
    Una observación = estimación E2 de C_tot obtenida sobre un bloque
    independiente de 50 jornadas simuladas.

Diseño:
    - 4 sistemas: base + 3 candidatos factibles de menor costo en 2.c.
    - n0 = 10 bloques piloto por sistema.
    - 50 jornadas por bloque.
    - alpha = 0.05, delta = $10.000 CLP/jornada.
    - h = 3.476, tabla 8.3 de Bank (1998), para n0=10, k=4, alpha=0.05.
    - Sin CRN; semillas independientes y disjuntas entre sistemas y etapas.

Ejecutar desde la raíz del proyecto:
    python3 ranking_seleccion.py
"""

from __future__ import annotations

import ast
import sys
from pathlib import Path

import numpy as np
import pandas as pd


# ---------------------------------------------------------------------
# PARÁMETROS DEL DISEÑO
# ---------------------------------------------------------------------

ALFA = 0.05
DELTA_CLP = 10_000.0
N0_BLOQUES = 10
JORNADAS_POR_BLOQUE = 50
K_SISTEMAS = 4

# Tabla 8.3 de Bank (1998), Capítulo 8:
# alpha=0.05, n0=10, k=4.
H_RINOTT = 3.476

SEMILLA_INICIAL = 7_000_000
PROCESOS = 1

CARPETA_2C = "2c_verificacion"
CARPETA_SALIDA = "2d_ranking_seleccion"


# ---------------------------------------------------------------------
# RUTAS E IMPORTACIONES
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
        "Deja este archivo en la raíz del proyecto, junto a evaluador.py "
        "y la carpeta src."
    ) from exc


def buscar_csv_2c(nombre: str) -> Path:
    rutas = [
        ROOT / "resultados" / CARPETA_2C / nombre,
        ROOT / CARPETA_2C / nombre,
        ROOT / "resultados_2c" / nombre,
    ]
    for ruta in rutas:
        if ruta.exists():
            return ruta

    encontrados = []
    for ruta in ROOT.rglob(nombre):
        if any(p in {".venv", "venv", "__pycache__"} for p in ruta.parts):
            continue
        encontrados.append(ruta)

    if encontrados:
        encontrados.sort(
            key=lambda p: (0 if "resultados" in p.parts else 1, len(p.parts))
        )
        return encontrados[0]

    raise FileNotFoundError(
        f"No encuentro {nombre}. Revisa que los resultados de 2.c estén "
        "en resultados/2c_verificacion/."
    )


def crear_carpeta_salida() -> Path:
    salida = ROOT / "resultados" / CARPETA_SALIDA
    salida.mkdir(parents=True, exist_ok=True)
    return salida


# ---------------------------------------------------------------------
# SEMILLAS: EVITAR REUTILIZAR CUALQUIER SEMILLA REGISTRADA
# ---------------------------------------------------------------------

def semillas_ya_utilizadas() -> set[int]:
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
                    valores = pd.to_numeric(
                        df["semilla"], errors="coerce"
                    ).dropna()
                    usadas.update(valores.astype("int64").tolist())
            except Exception:
                continue
    return usadas


def primer_rango_libre(usadas: set[int], inicio: int, cantidad: int) -> int:
    candidato = inicio
    while any(s in usadas for s in range(candidato, candidato + cantidad)):
        candidato += cantidad
    return candidato


def cargar_plan_semillas_guardado(ruta: Path, sistemas: list[dict]) -> dict[str, dict[int, list[int]]] | None:
    """
    Si existe el registro de semillas de una ejecución anterior, lo carga para
    reproducir exactamente los mismos bloques en lugar de generar semillas nuevas.
    Devuelve None si no existe un plan completo y compatible.
    """
    if not ruta.exists():
        return None

    try:
        df = pd.read_csv(ruta)
        requeridas = {"etiqueta", "bloque", "semilla"}
        if not requeridas.issubset(df.columns):
            return None

        etiquetas = {s["etiqueta"] for s in sistemas}
        if set(df["etiqueta"].astype(str).unique()) != etiquetas:
            return None

        plan: dict[str, dict[int, list[int]]] = {}
        for etiqueta, grupo in df.groupby("etiqueta"):
            plan[str(etiqueta)] = {}
            for bloque, filas in grupo.groupby("bloque"):
                semillas = pd.to_numeric(filas["semilla"], errors="raise").astype(int).tolist()
                if len(semillas) != JORNADAS_POR_BLOQUE or len(set(semillas)) != JORNADAS_POR_BLOQUE:
                    return None
                plan[str(etiqueta)][int(bloque)] = semillas

        for etiqueta in etiquetas:
            if etiqueta not in plan or any(b not in plan[etiqueta] for b in range(1, N0_BLOQUES + 1)):
                return None
        return plan
    except Exception:
        return None


# ---------------------------------------------------------------------
# SELECCIÓN DE SISTEMAS A PARTIR DE LA VERIFICACIÓN 2.c
# ---------------------------------------------------------------------

def cargar_sistemas() -> list[dict]:
    ruta_ic = buscar_csv_2c("intervalos_simultaneos_2c.csv")
    ruta_resumen = buscar_csv_2c("resumen_muestras_2c.csv")

    ic = pd.read_csv(ruta_ic)
    resumen = pd.read_csv(ruta_resumen)

    columnas_ic = {"etiqueta", "x", "factibilidad_respaldada"}
    columnas_resumen = {"etiqueta", "x", "C_tot_estimado"}

    if not columnas_ic.issubset(ic.columns):
        raise ValueError(
            f"Faltan columnas en {ruta_ic}: {columnas_ic - set(ic.columns)}"
        )
    if not columnas_resumen.issubset(resumen.columns):
        raise ValueError(
            f"Faltan columnas en {ruta_resumen}: "
            f"{columnas_resumen - set(resumen.columns)}"
        )

    mapa_bool = {
        "true": True, "1": True, "yes": True,
        "false": False, "0": False,
    }
    ic["factibilidad_respaldada"] = (
        ic["factibilidad_respaldada"]
        .astype(str).str.strip().str.lower().map(mapa_bool)
    )
    if ic["factibilidad_respaldada"].isna().any():
        raise ValueError("No se pudo interpretar factibilidad_respaldada.")

    factibles = ic[
        ic["factibilidad_respaldada"] & (ic["etiqueta"] != "BASE")
    ].copy()
    candidatos = resumen[resumen["etiqueta"] != "BASE"].copy()

    tabla = factibles.merge(
        candidatos[["etiqueta", "x", "C_tot_estimado"]],
        on=["etiqueta", "x"],
        how="inner",
        validate="one_to_one",
    )

    if len(tabla) < 3:
        raise ValueError(
            f"Solo hay {len(tabla)} candidatos con factibilidad respaldada "
            "y costo de verificación. Se requieren al menos tres."
        )

    mejores = tabla.sort_values("C_tot_estimado").head(3)

    base = resumen[resumen["etiqueta"] == "BASE"]
    if base.empty:
        raise ValueError("No encuentro la configuración BASE en resumen_muestras_2c.csv.")

    sistemas = [{
        "etiqueta": "BASE",
        "x": tuple(X0),
        "origen": "Configuración base",
        "costo_2c": float(base.iloc[0]["C_tot_estimado"]),
    }]

    for _, fila in mejores.iterrows():
        sistemas.append({
            "etiqueta": str(fila["etiqueta"]),
            "x": tuple(ast.literal_eval(str(fila["x"]))),
            "origen": str(fila.get("origenes", fila.get("metodos_origen", "Candidato 2.c"))),
            "costo_2c": float(fila["C_tot_estimado"]),
        })

    if len({s["x"] for s in sistemas}) != K_SISTEMAS:
        raise ValueError("La base y los tres candidatos no son configuraciones distintas.")

    return sistemas


# ---------------------------------------------------------------------
# OBSERVACIONES PARA RINOTT: BLOQUES E2 INDEPENDIENTES
# ---------------------------------------------------------------------

def estimar_bloque_e2(registros: pd.DataFrame) -> dict:
    """Devuelve la estimación E2 de costo para un bloque de jornadas."""
    salida = ev.estimar(registros)
    costo = salida["C_tot"]
    return {
        "estimacion": float(costo["est"]),
        "varianza_e2": float(costo["var"]),
        "error_estandar_e2": float(np.sqrt(costo["var"])),
        "n_estratos": int(salida["n_estratos"]),
        "n_jornadas": int(len(registros)),
    }


def simular_bloque(x: tuple, semillas: list[int]) -> pd.DataFrame:
    if len(semillas) != JORNADAS_POR_BLOQUE:
        raise ValueError("Cada bloque debe contener exactamente 50 jornadas.")
    registros = ev.simular(x=x, semillas=semillas, procesos=PROCESOS)
    if len(registros) != JORNADAS_POR_BLOQUE:
        raise RuntimeError("El simulador no devolvió las 50 jornadas esperadas.")
    return registros


def ejecutar() -> None:
    salida = crear_carpeta_salida()
    sistemas = cargar_sistemas()

    print("\n" + "=" * 76)
    print("PARTE 2.d — RANKING & SELECTION CON RINOTT Y BLOQUES E2")
    print("=" * 76)
    print(f"alpha = {ALFA}")
    print(f"delta = ${DELTA_CLP:,.0f} CLP/jornada")
    print(f"Sistemas k = {K_SISTEMAS}")
    print(f"Bloques piloto n0 = {N0_BLOQUES}")
    print(f"Jornadas por bloque = {JORNADAS_POR_BLOQUE}")
    print(f"h de Rinott = {H_RINOTT}")
    print("\nSistemas seleccionados desde la verificación 2.c:")
    for s in sistemas:
        print(
            f"  {s['etiqueta']}: x={s['x']} | "
            f"Costo 2.c=${s['costo_2c']:,.2f}"
        )

    # Si existe el registro de semillas de la entrega, se reutiliza para que
    # una nueva ejecución reproduzca los mismos resultados del informe.
    ruta_semillas_guardadas = salida / "semillas_utilizadas.csv"
    plan_semillas = cargar_plan_semillas_guardado(ruta_semillas_guardadas, sistemas)
    usadas = semillas_ya_utilizadas()

    if plan_semillas is not None:
        semillas_plan = {
            semilla
            for por_bloque in plan_semillas.values()
            for lista in por_bloque.values()
            for semilla in lista
        }
        semilla_actual = max(usadas | semillas_plan, default=SEMILLA_INICIAL - 1) + 1
        print("\nSe reutilizará semillas_utilizadas.csv para reproducir la ejecución guardada.")
    else:
        max_bloques_estimado = 20_000
        cantidad_reserva = (
            K_SISTEMAS * max_bloques_estimado * JORNADAS_POR_BLOQUE
        )
        semilla_actual = primer_rango_libre(
            usadas, SEMILLA_INICIAL, cantidad_reserva
        )
        print("\nNo hay un registro completo de semillas; se generará una ejecución nueva.")

    bloques_por_sistema: dict[str, list[dict]] = {
        s["etiqueta"]: [] for s in sistemas
    }
    jornadas_por_sistema: dict[str, list[pd.DataFrame]] = {
        s["etiqueta"]: [] for s in sistemas
    }
    filas_piloto = []

    print("\nETAPA 1: generación de bloques piloto")
    for sistema in sistemas:
        etiqueta = sistema["etiqueta"]
        for b in range(1, N0_BLOQUES + 1):
            if plan_semillas is not None:
                semillas = plan_semillas[etiqueta][b]
            else:
                semillas = list(
                    range(
                        semilla_actual,
                        semilla_actual + JORNADAS_POR_BLOQUE,
                    )
                )
                semilla_actual += JORNADAS_POR_BLOQUE

            registros = simular_bloque(sistema["x"], semillas)
            estimacion = estimar_bloque_e2(registros)

            bloque = {
                "etiqueta": etiqueta,
                "bloque": b,
                "semilla_inicial": semillas[0],
                "semilla_final": semillas[-1],
                **estimacion,
            }
            bloques_por_sistema[etiqueta].append(bloque)
            jornadas_por_sistema[etiqueta].append(registros)

            filas_piloto.append(bloque)
            print(
                f"  {etiqueta} — bloque {b:02d}/{N0_BLOQUES}: "
                f"E2=${estimacion['estimacion']:,.2f}, "
                f"estratos={estimacion['n_estratos']}"
            )

    # Calcular S_i entre las n0 estimaciones E2 independientes por sistema.
    resumen_piloto = []
    tamanos = []

    for sistema in sistemas:
        etiqueta = sistema["etiqueta"]
        valores = np.array(
            [b["estimacion"] for b in bloques_por_sistema[etiqueta]],
            dtype=float,
        )
        if len(valores) != N0_BLOQUES:
            raise RuntimeError(f"Faltan bloques piloto para {etiqueta}.")

        s_i = float(np.std(valores, ddof=1))
        media_piloto = float(np.mean(valores))
        n_objetivo = max(
            N0_BLOQUES,
            int(np.ceil((H_RINOTT * s_i / DELTA_CLP) ** 2)),
        )

        resumen_piloto.append({
            "etiqueta": etiqueta,
            "x": str(sistema["x"]),
            "n0_bloques": N0_BLOQUES,
            "jornadas_por_bloque": JORNADAS_POR_BLOQUE,
            "jornadas_piloto": N0_BLOQUES * JORNADAS_POR_BLOQUE,
            "media_bloques_E2": media_piloto,
            "S_i_bloques_E2": s_i,
            "min_estratos_bloques": min(
                b["n_estratos"] for b in bloques_por_sistema[etiqueta]
            ),
            "max_estratos_bloques": max(
                b["n_estratos"] for b in bloques_por_sistema[etiqueta]
            ),
            "costo_verificacion_2c": sistema["costo_2c"],
        })

        tamanos.append({
            "etiqueta": etiqueta,
            "x": str(sistema["x"]),
            "n0_bloques": N0_BLOQUES,
            "S_i_bloques_E2": s_i,
            "h_Rinott": H_RINOTT,
            "delta_CLP": DELTA_CLP,
            "n_total_bloques": n_objetivo,
            "bloques_adicionales": n_objetivo - N0_BLOQUES,
            "jornadas_totales_objetivo": n_objetivo * JORNADAS_POR_BLOQUE,
        })

    print("\nETAPA 2: tamaños muestrales")
    for fila in tamanos:
        print(
            f"  {fila['etiqueta']}: S_i=${fila['S_i_bloques_E2']:,.2f}; "
            f"n_i={fila['n_total_bloques']} bloques "
            f"({fila['jornadas_totales_objetivo']} jornadas)"
        )

    # Completar bloques adicionales requeridos por Rinott.
    print("\nETAPA 3: simulaciones adicionales")
    for sistema in sistemas:
        etiqueta = sistema["etiqueta"]
        objetivo = next(
            t["n_total_bloques"] for t in tamanos
            if t["etiqueta"] == etiqueta
        )
        actuales = len(bloques_por_sistema[etiqueta])

        for b in range(actuales + 1, objetivo + 1):
            semillas = list(
                range(
                    semilla_actual,
                    semilla_actual + JORNADAS_POR_BLOQUE,
                )
            )
            semilla_actual += JORNADAS_POR_BLOQUE

            registros = simular_bloque(sistema["x"], semillas)
            estimacion = estimar_bloque_e2(registros)
            bloque = {
                "etiqueta": etiqueta,
                "bloque": b,
                "semilla_inicial": semillas[0],
                "semilla_final": semillas[-1],
                **estimacion,
            }
            bloques_por_sistema[etiqueta].append(bloque)
            jornadas_por_sistema[etiqueta].append(registros)
            print(
                f"  {etiqueta} — bloque adicional {b}: "
                f"E2=${estimacion['estimacion']:,.2f}"
            )

    # Resultados finales: promedio de las observaciones-bloque E2.
    # Esta es la media que corresponde al procedimiento de Rinott aplicado
    # a las observaciones independientes definidas en el diseño.
    resultados_finales = []

    for sistema in sistemas:
        etiqueta = sistema["etiqueta"]
        bloques = bloques_por_sistema[etiqueta]
        valores = np.array([b["estimacion"] for b in bloques], dtype=float)

        media = float(np.mean(valores))
        s_final = float(np.std(valores, ddof=1)) if len(valores) > 1 else np.nan
        se = float(s_final / np.sqrt(len(valores)))

        resultados_finales.append({
            "etiqueta": etiqueta,
            "x": str(sistema["x"]),
            "origen": sistema["origen"],
            "n_bloques_finales": len(bloques),
            "jornadas_por_bloque": JORNADAS_POR_BLOQUE,
            "n_jornadas_fisicas": len(bloques) * JORNADAS_POR_BLOQUE,
            "C_tot_promedio_bloques_E2": media,
            "S_final_bloques": s_final,
            "error_estandar_media_bloques": se,
            "C_verificacion_2c": sistema["costo_2c"],
        })

    ganador = min(
        resultados_finales,
        key=lambda r: r["C_tot_promedio_bloques_E2"],
    )
    for fila in resultados_finales:
        fila["seleccionada"] = fila["etiqueta"] == ganador["etiqueta"]

    df_bloques = pd.DataFrame(
        [b for lista in bloques_por_sistema.values() for b in lista]
    )
    df_piloto = pd.DataFrame(resumen_piloto)
    df_tamanos = pd.DataFrame(tamanos)
    df_final = pd.DataFrame(resultados_finales).sort_values(
        "C_tot_promedio_bloques_E2"
    )

    # Guardar jornadas físicas por sistema y bloque.
    carpeta_jornadas = salida / "jornadas"
    carpeta_jornadas.mkdir(parents=True, exist_ok=True)
    for etiqueta, lista in jornadas_por_sistema.items():
        partes = []
        for i, registros in enumerate(lista, start=1):
            copia = registros.copy()
            copia.insert(0, "bloque", i)
            copia.insert(0, "etiqueta", etiqueta)
            partes.append(copia)
        pd.concat(partes, ignore_index=True).to_csv(
            carpeta_jornadas / f"jornadas_{etiqueta}.csv",
            index=False,
        )

    df_bloques.to_csv(salida / "estimaciones_por_bloque.csv", index=False)
    df_piloto.to_csv(salida / "resultados_piloto.csv", index=False)
    df_tamanos.to_csv(salida / "tamanos_muestrales.csv", index=False)
    df_final.to_csv(salida / "resultados_finales.csv", index=False)

    # Registro de semillas utilizadas.
    semillas_registro = []
    for etiqueta, lista in jornadas_por_sistema.items():
        for bloque_num, registros in enumerate(lista, start=1):
            for semilla in registros["semilla"].astype(int):
                semillas_registro.append({
                    "etiqueta": etiqueta,
                    "bloque": bloque_num,
                    "semilla": semilla,
                })
    pd.DataFrame(semillas_registro).to_csv(
        salida / "semillas_utilizadas.csv", index=False
    )

    total_jornadas = sum(
        len(df) for lista in jornadas_por_sistema.values() for df in lista
    )

    lineas = [
        "PARTE 2.d — RANKING & SELECTION CON RINOTT Y BLOQUES E2",
        "=" * 68,
        f"alpha = {ALFA}",
        f"Zona de indiferencia delta = ${DELTA_CLP:,.0f} CLP/jornada",
        f"Sistemas k = {K_SISTEMAS}",
        f"Bloques piloto n0 = {N0_BLOQUES}",
        f"Jornadas por bloque = {JORNADAS_POR_BLOQUE}",
        f"h = {H_RINOTT} (Bank 1998, tabla 8.3; alpha=0.05, n0=10, k=4)",
        "Una observacion de Rinott = una estimacion E2 sobre 50 jornadas.",
        "Los bloques usan semillas disjuntas; no se utilizaron CRN.",
        f"Total de jornadas fisicas simuladas = {total_jornadas}",
        "",
        "RESULTADOS FINALES:",
    ]
    for fila in df_final.to_dict("records"):
        lineas.append(
            f"{fila['etiqueta']}: x={fila['x']}; "
            f"bloques={fila['n_bloques_finales']}; "
            f"jornadas={fila['n_jornadas_fisicas']}; "
            f"C_E2=${fila['C_tot_promedio_bloques_E2']:,.2f}"
        )
    lineas += [
        "",
        f"CONFIGURACION SELECCIONADA: {ganador['etiqueta']}",
        f"x = {ganador['x']}",
        f"Costo promedio de bloques E2 = "
        f"${ganador['C_tot_promedio_bloques_E2']:,.2f} CLP/jornada",
        "",
        "La seleccion minimiza el promedio de las estimaciones E2 por bloque.",
    ]
    (salida / "resumen_2d.txt").write_text(
        "\n".join(lineas), encoding="utf-8"
    )

    print("\n" + "=" * 76)
    print("RESULTADO FINAL")
    print("=" * 76)
    print(df_final[[
        "etiqueta",
        "n_bloques_finales",
        "n_jornadas_fisicas",
        "C_tot_promedio_bloques_E2",
        "seleccionada",
    ]].to_string(index=False))
    print(f"\nJornadas físicas simuladas: {total_jornadas}")
    print(f"Resultados guardados en: {salida}")


if __name__ == "__main__":
    ejecutar()
