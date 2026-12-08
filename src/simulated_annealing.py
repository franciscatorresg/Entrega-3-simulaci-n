
"""Parte 2a - Simulated Annealing."""

import math
import numpy as np
import pandas as pd
import evaluador as ev
from pathlib import Path
import json

from .configuraciones import X0, ESPACIO


# Dominios de las variables de decisión
DOMINIOS = (
    range(2),
    range(2),
    range(2),
    range(6),
    range(6),
    range(6),
)


def vecinos(x):
    """Genera todos los vecinos de una configuración."""

    resultado = []

    for i, dominio in enumerate(DOMINIOS):

        for valor in dominio:

            if valor != x[i]:

                y = list(x)
                y[i] = valor

                resultado.append(tuple(y))

    return resultado


def generar_vecino(x, rng):
    """Selecciona uniformemente un vecino."""

    candidatos = vecinos(x)

    indice = rng.integers(len(candidatos))

    return candidatos[indice]


def acumular_jornadas(x, semillas, registros, procesos=1):
    """Simula jornadas nuevas y acumula observaciones por configuración."""

    x = tuple(x)

    # Simular jornadas nuevas
    nuevas = ev.simular(x, semillas, procesos=procesos)

    # Acumular registros de la configuración
    if x in registros:
        registros[x] = pd.concat(
            [registros[x], nuevas],
            ignore_index=True
        )
    else:
        registros[x] = nuevas

    # Estimar utilizando las nuevas jornadas de la iteración
    return ev.estimar(nuevas)


class GestorSemillas:
    """Administra semillas únicas y contabiliza jornadas."""

    def __init__(self, inicio=2000000, limite=2900000):
        self.inicio = inicio
        self.siguiente = inicio
        self.limite = limite
        self.jornadas = 0

    def obtener(self, n):
        """Entrega n semillas nuevas y consecutivas."""

        if n <= 0:
            raise ValueError("n debe ser positivo")

        if self.siguiente + n > self.limite:
            raise ValueError("Rango de semillas agotado")

        semillas = range(
            self.siguiente,
            self.siguiente + n
        )

        self.siguiente += n
        self.jornadas += n

        return semillas


def es_factible(x, estimacion, d_base):
    """Determina la factibilidad estimada."""

    # La configuración base es factible por definición
    if tuple(x) == X0:
        return True

    return estimacion["D_adm"]["est"] <= d_base


def costo_penalizado(x, estimacion, d_base, penalizacion):
    """Calcula la función objetivo penalizada."""

    costo = estimacion["C_tot"]["est"]
    insatisfaccion = estimacion["D_adm"]["est"]

    if tuple(x) == X0:
        return costo

    exceso = max(0.0, insatisfaccion - d_base)

    return costo + penalizacion * exceso


def probabilidad_aceptacion(delta, temperatura):
    """Calcula la probabilidad de aceptación de Metropolis."""

    if temperatura <= 0:
        raise ValueError("La temperatura debe ser positiva")

    if delta <= 0:
        return 1.0

    return math.exp(-delta / temperatura)


def aceptar_vecino(f_actual, f_vecino, temperatura, rng):
    """Decide si se acepta la configuración candidata."""

    delta = f_vecino - f_actual

    probabilidad = probabilidad_aceptacion(
        delta, temperatura
    )

    u = rng.random()

    aceptado = u <= probabilidad

    return aceptado, delta, probabilidad, u


def ejecutar_sa(
    d_base,
    presupuesto=2000,
    temperatura=30000,
    penalizacion=10000000,
    n_jornadas=10,
    semilla_inicio=2000000,
    semilla_sa=123,
    procesos=1
):
    """Ejecuta Simulated Annealing con temperatura constante."""

    if n_jornadas < 2:
        raise ValueError("Se requieren al menos 2 jornadas")

    if presupuesto < 2 * n_jornadas:
        raise ValueError("Presupuesto insuficiente")

    if temperatura <= 0 or penalizacion < 0:
        raise ValueError("Parametros invalidos")

    rng = np.random.default_rng(semilla_sa)

    gestor = GestorSemillas(
        inicio=semilla_inicio,
        limite=semilla_inicio + presupuesto
    )

    registros = {}
    historial = []

    actual = X0
    iteracion = 0

    while gestor.jornadas + 2 * n_jornadas <= presupuesto:

        iteracion += 1

        # 1. Generar configuración candidata
        vecino = generar_vecino(actual, rng)

        # 2. Evaluar configuración actual
        est_actual = acumular_jornadas(
            actual,
            gestor.obtener(n_jornadas),
            registros,
            procesos=procesos
        )

        # 3. Evaluar configuración candidata
        est_vecino = acumular_jornadas(
            vecino,
            gestor.obtener(n_jornadas),
            registros,
            procesos=procesos
        )

        # 4. Calcular costos penalizados
        f_actual = costo_penalizado(
            actual, est_actual, d_base, penalizacion
        )

        f_vecino = costo_penalizado(
            vecino, est_vecino, d_base, penalizacion
        )

        # 5. Aplicar regla de aceptación
        aceptado, delta, p, u = aceptar_vecino(
            f_actual,
            f_vecino,
            temperatura,
            rng
        )

        # 6. Guardar configuración anterior
        anterior = actual

        # 7. Actualizar configuración actual
        if aceptado:
            actual = vecino
        resumen = resumir_configuraciones(registros, d_base)
        mejor = resumen[resumen["factible"]].iloc[0]
        # 8. Registrar resultados de la iteración
        historial.append({
            "iteracion": iteracion,
            "jornadas": gestor.jornadas,
            "x_anterior": anterior,
            "x_vecino": vecino,
            "x_actual": actual,
            "C_anterior": est_actual["C_tot"]["est"],
            "D_anterior": est_actual["D_adm"]["est"],
            "C_vecino": est_vecino["C_tot"]["est"],
            "D_vecino": est_vecino["D_adm"]["est"],
            "F_actual": f_actual,
            "F_vecino": f_vecino,
            "delta": delta,
            "probabilidad": p,
            "u": u,
            "aceptado": aceptado,
            "vecino_factible": es_factible(
                vecino, est_vecino, d_base
            ),
            "configuraciones_evaluadas": len(registros),
            "mejor_x": mejor["x"],
            "mejor_costo_factible": mejor["C_tot"],
        })

    return {
        "x_final": actual,
        "registros": registros,
        "historial": pd.DataFrame(historial),
        "jornadas": gestor.jornadas,
        "iteraciones": iteracion
    }


def resumir_configuraciones(registros, d_base):
    """Resume todas las configuraciones evaluadas."""

    filas = []

    for x, datos in registros.items():

        estimacion = ev.estimar(datos)

        filas.append({
            "x": x,
            "h_R": x[0],
            "h_PT": x[1],
            "h_M": x[2],
            "z_ap": x[3],
            "z_re": x[4],
            "z_pr": x[5],
            "n_jornadas": len(datos),
            "C_tot": estimacion["C_tot"]["est"],
            "D_adm": estimacion["D_adm"]["est"],
            "var_C": estimacion["C_tot"]["var"],
            "var_D": estimacion["D_adm"]["var"],
            "factible": es_factible(
                x, estimacion, d_base
            ),
            "es_base": x == X0
        })

    return pd.DataFrame(filas).sort_values(
        "C_tot"
    ).reset_index(drop=True)


def seleccionar_candidatos(registros, d_base, n=3):
    """Selecciona hasta n alternativas factibles."""

    resumen = resumir_configuraciones(
        registros, d_base
    )

    candidatos = resumen[
        (resumen["factible"]) &
        (~resumen["es_base"])
    ]

    return candidatos.head(n).reset_index(drop=True)


def exportar_resultados(resultado, d_base, carpeta, parametros):
    """Exporta los resultados de una ejecución de SA."""

    carpeta = Path(carpeta)
    carpeta.mkdir(parents=True, exist_ok=False)

    registros = resultado["registros"]

    # 1. Historial de búsqueda
    resultado["historial"].to_csv(
        carpeta / "historial.csv",
        index=False
    )

    # 2. Configuraciones evaluadas
    resumen = resumir_configuraciones(
        registros, d_base
    )

    resumen.to_csv(
        carpeta / "configuraciones.csv",
        index=False
    )

    # 3. Mejores candidatos
    candidatos = seleccionar_candidatos(
        registros, d_base
    )

    candidatos.to_csv(
        carpeta / "candidatos.csv",
        index=False
    )

    # 4. Observaciones individuales
    observaciones = []

    for x, datos in registros.items():

        datos = datos.copy()

        datos["h_R"] = x[0]
        datos["h_PT"] = x[1]
        datos["h_M"] = x[2]
        datos["z_ap"] = x[3]
        datos["z_re"] = x[4]
        datos["z_pr"] = x[5]

        observaciones.append(datos)

    pd.concat(
        observaciones,
        ignore_index=True
    ).to_csv(
        carpeta / "jornadas.csv",
        index=False
    )

    # 5. Parámetros y resumen de la ejecución
    metadata = {
        **parametros,
        "d_base": float(d_base),
        "x_final": [
            int(v) for v in resultado["x_final"]
        ],
        "jornadas_consumidas": resultado["jornadas"],
        "iteraciones": resultado["iteraciones"],
        "configuraciones_distintas": len(registros),
        "candidatos_factibles": len(candidatos)
    }

    with open(
        carpeta / "parametros.json",
        "w",
        encoding="utf-8"
    ) as archivo:

        json.dump(
            metadata,
            archivo,
            indent=4,
            ensure_ascii=False
        )

    print(f"Resultados guardados en: {carpeta}")

