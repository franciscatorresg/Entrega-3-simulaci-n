"""Geometría del recinto: distancias y tiempos de desplazamiento.

Las celdas se numeran de 1 a 49 por filas (la celda 1 es el acceso, la 7 la
recepción). Las ubicaciones son los centros de las celdas, separados por
LADO_CELDA_M metros. La distancia entre dos celdas a y b es

    d_ab = OMEGA_MANHATTAN * d^M_ab + OMEGA_EUCLIDIANA * d^E_ab   [m]

y el tiempo de traslado con velocidad v [m/min] es d_ab / v [min].

El módulo se puede pasar directamente como objeto `geometria` a los demás
módulos: expone distancia(a, b) y tiempo_desplazamiento(a, b, v).
"""
from __future__ import annotations

import math

try:
    from . import config
except ImportError:  # permite ejecutar desde src/
    import config

N_CELDAS = config.N_FILAS * config.N_COLUMNAS


def _coordenadas(celda: int) -> tuple[float, float]:
    """Coordenadas (x, y) en metros del centro de una celda."""
    fila, columna = divmod(celda - 1, config.N_COLUMNAS)
    return columna * config.LADO_CELDA_M, fila * config.LADO_CELDA_M


def _calcular_distancia(a: int, b: int) -> float:
    xa, ya = _coordenadas(a)
    xb, yb = _coordenadas(b)
    manhattan = abs(xa - xb) + abs(ya - yb)
    euclidiana = math.hypot(xa - xb, ya - yb)
    return config.OMEGA_MANHATTAN * manhattan + config.OMEGA_EUCLIDIANA * euclidiana


# Matriz de distancias precalculada: _DISTANCIAS[a][b], con a y b en 1..49
_DISTANCIAS = [[0.0] * (N_CELDAS + 1) for _ in range(N_CELDAS + 1)]
for _a in range(1, N_CELDAS + 1):
    for _b in range(1, N_CELDAS + 1):
        _DISTANCIAS[_a][_b] = _calcular_distancia(_a, _b)


def _validar_celda(celda: int) -> int:
    celda = int(celda)
    if not 1 <= celda <= N_CELDAS:
        raise ValueError(f"Celda fuera de la grilla (1 a {N_CELDAS}): {celda}")
    return celda


def distancia(origen: int, destino: int) -> float:
    """Distancia ponderada entre dos celdas [m]."""
    return _DISTANCIAS[_validar_celda(origen)][_validar_celda(destino)]


def tiempo_desplazamiento(origen: int, destino: int, velocidad: float) -> float:
    """Minutos para ir de origen a destino con velocidad [m/min]."""
    if velocidad <= 0:
        raise ValueError("La velocidad debe ser positiva.")
    return distancia(origen, destino) / velocidad


def tiempo_ruta(celdas, velocidad: float) -> float:
    """Minutos para recorrer en orden una secuencia de celdas."""
    celdas = list(celdas)
    return sum(
        tiempo_desplazamiento(a, b, velocidad)
        for a, b in zip(celdas[:-1], celdas[1:])
    )