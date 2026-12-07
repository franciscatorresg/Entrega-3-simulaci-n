
"""Configuraciones alternativas del gimnasio - Entrega 3."""

from itertools import product
from copy import deepcopy
from . import config


# Configuración base: sin contrataciones ni compras
X0 = (0, 0, 0, 0, 0, 0)


# Costos diarios ordinarios del personal adicional
COSTOS_PERSONAL = {
    "R": 67500,
    "PT": 120000,
    "M": 150000,
}


# Ubicaciones permitidas para las máquinas adicionales
CELDAS_ADICIONALES = {
    "chest_fly": [37, 38, 39, 40, 41],
    "seated_row": [16, 17, 18, 19, 20],
    "leg_press": [9, 23, 27, 30, 34],
}


# Cargos diarios por adquisición de máquinas
COSTOS_MAQUINAS = {
    "chest_fly": 12000,
    "seated_row": 7000,
    "leg_press": 9000,
}


# Espacio de decisiones: 1728 configuraciones
ESPACIO = list(product(
    range(2),
    range(2),
    range(2),
    range(6),
    range(6),
    range(6)
))


def construir_configuracion(x):
    """Traduce un vector de decisiones a una configuración."""

    x = tuple(x)

    if x not in ESPACIO:
        raise ValueError("Configuración no válida")

    h_R, h_PT, h_M, z_ap, z_re, z_pr = x

    # Dotación de personal
    dotacion = {
        "R": 2 + h_R,
        "PT": 2 + h_PT,
        "M": 1 + h_M,
    }

    # Copia de las máquinas originales
    celdas = deepcopy(config.CELDAS_POR_TIPO)

    decisiones = {
        "chest_fly": z_ap,
        "seated_row": z_re,
        "leg_press": z_pr,
    }

    costo_compra = 0

    for tipo, z in decisiones.items():
        if z > 0:
            celda = CELDAS_ADICIONALES[tipo][z - 1]
            celdas[tipo].append(celda)
            costo_compra += COSTOS_MAQUINAS[tipo]

    # Identificadores de todas las máquinas
    unidades = {
        f"{tipo}-{i:02d}": (tipo, celda)
        for tipo, lista in celdas.items()
        for i, celda in enumerate(lista, start=1)
    }

    return {
        "dotacion": dotacion,
        "celdas": celdas,
        "unidades": unidades,
        "costo_compra": costo_compra,
    }
