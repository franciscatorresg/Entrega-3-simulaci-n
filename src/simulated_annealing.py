
"""Parte 2a - Simulated Annealing."""

import math
import numpy as np

from .configuraciones import X0, ESPACIO
from .runner import simular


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
