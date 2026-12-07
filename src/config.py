"""Parámetros del modelo de Markov Fitness Club (fuente única de constantes).

Todos los valores vienen del enunciado (Tablas 2, 3 y 7 a 23). Ningún otro
módulo debe definir constantes propias: las importa desde aquí.

Unidades: tiempo en minutos desde la apertura (07:00), distancias en metros,
velocidades en m/min, agua en litros, costos en CLP.

Las distribuciones se guardan como datos (tuplas) y las interpreta
distribuciones.py:
    ("triangular", a, m, b)          mínimo, moda, máximo
    ("gamma", k, theta)              forma y escala
    ("lognormal", mu, sigma)         media y desviación del logaritmo
    ("mix", ((w1, spec1), (w2, spec2)))   mezcla con pesos
    ("weibull", k, lam)              forma y escala
    ("loglogistic", alpha, beta)     forma y escala
    ("betaesc", alpha, beta, a, b)   Beta escalada al intervalo [a, b]
    ("min", c, spec)                 min{c, X}: limita X superiormente en c

Las Tablas 21 a 23 (llegadas, rutina, ejercicio, cardio y reparación) están al
final del archivo.
"""
from __future__ import annotations

import math

# ---------------------------------------------------------------------------
# Tabla 7: jornada, capacidad y grilla
# ---------------------------------------------------------------------------
HORA_APERTURA = "07:00"
T_ULTIMA_ADMISION = 840      # 21:00; desde aquí no se admiten llegadas
T_CIERRE = 900               # 22:00; dejan de iniciarse actividades
CAPACIDAD_MAXIMA = 30        # X, personas dentro del recinto
HORAS_ORDINARIAS = 15        # H_ord [h/trabajador]

N_FILAS = 7
N_COLUMNAS = 7
LADO_CELDA_M = 2.5
OMEGA_MANHATTAN = 0.7        # d_ab = 0,7 d^M + 0,3 d^E
OMEGA_EUCLIDIANA = 0.3

# ---------------------------------------------------------------------------
# Tabla 2: puntos operacionales (celdas numeradas 1..49 por filas)
# ---------------------------------------------------------------------------
CELDA_SALIDA = 1             # acceso principal
CELDA_SALON = 6              # paso obligatorio del salón
CELDA_RECEPCION = 7
CELDA_INICIO_ENTRENAMIENTO = 13
CELDA_ENTRENADORES = 25      # base inicial de los entrenadores
CELDA_TOALLAS = 44           # dispensador
CELDA_AGUA = 48              # bidón

RUTA_SALIDA_SALA = (13, 6, 1)    # salida desde el salón
RUTA_INGRESO = (1, 6, 7)         # acceso, salón, recepción
RUTA_POST_REGISTRO = (7, 6, 13)  # recepción, salón, inicio de entrenamiento

# ---------------------------------------------------------------------------
# Perfiles
# ---------------------------------------------------------------------------
PERFILES = ("standard", "express", "flexible", "intense")
SIGLA_PERFIL = {"standard": "E", "express": "X", "flexible": "F", "intense": "I"}

# Tabla 8: parámetros conocidos por perfil
PERMANENCIA_MAXIMA = {"standard": 72, "express": 50, "flexible": 52, "intense": 70}
TOLERANCIA_ESPERA = {
    "standard": 8, "express": 5, "flexible": 7, "intense": math.inf,
}
CAPACIDAD_BOTELLA = {
    "standard": 1.25, "express": 1.00, "flexible": 1.25, "intense": 1.50,
}
PROB_CARDIO = {"standard": 0.40, "express": 0.15, "flexible": 0.35, "intense": 0.28}

# Velocidad de desplazamiento de usuarios por perfil [m/min]
VELOCIDAD_USUARIO = {
    "standard": ("triangular", 55, 70, 85),
    "express": ("triangular", 70, 85, 100),
    "flexible": ("triangular", 55, 70, 85),
    "intense": ("triangular", 48, 62, 76),
}

# Registro de ingreso por perfil [min]
_REGISTRO_BASE = (
    (0.85, ("gamma", 10, 0.16)),
    (0.15, ("lognormal", 1.05, 0.22)),
)
DURACION_REGISTRO = {
    "standard": ("mix", _REGISTRO_BASE),
    "express": ("min", 2.2, ("lognormal", 0.05, 0.28)),
    "flexible": ("mix", _REGISTRO_BASE),
    "intense": (
        "mix",
        ((0.75, ("gamma", 9, 0.25)), (0.25, ("lognormal", 1.25, 0.20))),
    ),
}

# Tabla 17: ponderaciones de la insatisfacción (rutina, espera, cardio, insumos)
PESOS_INSATISFACCION = {
    "standard": (0.45, 0.35, 0.10, 0.10),
    "express": (0.30, 0.55, 0.05, 0.10),
    "flexible": (0.35, 0.40, 0.10, 0.15),
    "intense": (0.60, 0.20, 0.05, 0.15),
}

# Tabla 19: costos de rechazo y de experiencia [CLP/usuario]
COSTO_RECHAZO = {"standard": 3000, "express": 2000, "flexible": 3000, "intense": 5000}
COSTO_EXPERIENCIA = {
    "standard": 2500, "express": 1500, "flexible": 2500, "intense": 4000,
}

# ---------------------------------------------------------------------------
# Rutinas (Tablas 12, 13 y 14)
# ---------------------------------------------------------------------------
TIPOS_RUTINA = ("push", "pull", "legs", "upper_body", "full_body")

# Tabla 12: composición de tren superior
PROB_EMPUJE_PRINCIPAL = {"chest_press": 0.65, "shoulder_press": 0.35}
PROB_JALON_PRINCIPAL = {"lat_pulldown": 0.55, "seated_row": 0.45}

# Tabla 13: composición de cuerpo completo
PROB_FULL_PIERNAS = {"leg_press": 0.70, "leg_extension": 0.20, "leg_curl": 0.10}
PROB_FULL_EMPUJE = {"chest_press": 0.60, "shoulder_press": 0.30, "chest_fly": 0.10}
PROB_FULL_JALON = {"lat_pulldown": 0.50, "seated_row": 0.40, "biceps_curl": 0.10}
PROB_FULL_CATEGORIA_COMPLEMENTO = {"legs": 0.40, "push": 0.30, "pull": 0.30}

# Tabla 14: probabilidad de incorporar polea, por tipo de rutina y perfil
PROB_POLEA = {
    "push": {"standard": 0.18, "express": 0.18, "flexible": 0.40, "intense": 0.40},
    "pull": {"standard": 0.22, "express": 0.22, "flexible": 0.44, "intense": 0.44},
    "legs": {"standard": 0.12, "express": 0.12, "flexible": 0.28, "intense": 0.28},
    "upper_body": {"standard": 0.20, "express": 0.20, "flexible": 0.38, "intense": 0.38},
    "full_body": {"standard": 0.15, "express": 0.15, "flexible": 0.32, "intense": 0.32},
}

# ---------------------------------------------------------------------------
# Máquinas (Tablas 3, 15, 16 y 18)
# ---------------------------------------------------------------------------
# El orden de las celdas define la unidad: la primera es tipo-01, la segunda
# tipo-02, etc. (por ejemplo shoulder_press-01 está en la celda 49).
CELDAS_POR_TIPO = {
    "treadmill": [14, 21, 28, 35],
    "chest_press": [42, 47],
    "shoulder_press": [49, 45],
    "chest_fly": [46],
    "lat_pulldown": [36, 22],
    "seated_row": [15, 29],
    "biceps_curl": [11, 33],
    "leg_press": [26, 32],
    "leg_curl": [31, 24],
    "leg_extension": [12, 10],
    "cable": [8, 43],
}

# Identificador de cada unidad física: {"press de pecho-01": ("chest_press", 42), ...}
UNIDADES = {
    f"{tipo}-{i:02d}": (tipo, celda)
    for tipo, celdas in CELDAS_POR_TIPO.items()
    for i, celda in enumerate(celdas, start=1)
}

CATEGORIA_MAQUINA = {
    "treadmill": "cardio",
    "chest_press": "push",
    "shoulder_press": "push",
    "chest_fly": "push",
    "lat_pulldown": "pull",
    "seated_row": "pull",
    "biceps_curl": "pull",
    "leg_press": "legs",
    "leg_curl": "legs",
    "leg_extension": "legs",
    "cable": "multifunction",
}

# Tabla 16: probabilidad de falla al terminar un uso efectivo
PROB_FALLA = {
    "treadmill": 0.005,
    "chest_press": 0.004,
    "shoulder_press": 0.004,
    "chest_fly": 0.004,
    "lat_pulldown": 0.004,
    "seated_row": 0.004,
    "biceps_curl": 0.004,
    "leg_press": 0.005,
    "leg_curl": 0.005,
    "leg_extension": 0.005,
    "cable": 0.006,
}

# Tabla 15: probabilidad de requerir entrenador, por máquina y perfil
PROB_ASISTENCIA = {
    "chest_press": {"standard": 0.10, "express": 0.06, "flexible": 0.12, "intense": 0.06},
    "shoulder_press": {"standard": 0.12, "express": 0.07, "flexible": 0.14, "intense": 0.08},
    "chest_fly": {"standard": 0.06, "express": 0.04, "flexible": 0.08, "intense": 0.05},
    "lat_pulldown": {"standard": 0.10, "express": 0.06, "flexible": 0.12, "intense": 0.06},
    "seated_row": {"standard": 0.10, "express": 0.06, "flexible": 0.12, "intense": 0.06},
    "biceps_curl": {"standard": 0.05, "express": 0.03, "flexible": 0.06, "intense": 0.03},
    "leg_press": {"standard": 0.14, "express": 0.09, "flexible": 0.18, "intense": 0.09},
    "leg_curl": {"standard": 0.08, "express": 0.05, "flexible": 0.10, "intense": 0.05},
    "leg_extension": {"standard": 0.06, "express": 0.04, "flexible": 0.08, "intense": 0.05},
    "cable": {"standard": 0.15, "express": 0.09, "flexible": 0.18, "intense": 0.10},
}

# Tabla 18: costos por tipo de máquina
COSTO_USO_MIN = {          # [CLP/min de uso efectivo]
    "treadmill": 18, "chest_press": 4, "shoulder_press": 4, "chest_fly": 3,
    "lat_pulldown": 5, "seated_row": 5, "biceps_curl": 3, "leg_press": 6,
    "leg_curl": 4, "leg_extension": 4, "cable": 6,
}
COSTO_REPARACION = {       # [CLP/falla]
    "treadmill": 35000, "chest_press": 10000, "shoulder_press": 10000,
    "chest_fly": 8000, "lat_pulldown": 12000, "seated_row": 12000,
    "biceps_curl": 6000, "leg_press": 20000, "leg_curl": 10000,
    "leg_extension": 10000, "cable": 18000,
}
COSTO_INDISPONIBILIDAD_MIN = {   # [CLP/min fuera de servicio]
    "treadmill": 120, "chest_press": 45, "shoulder_press": 45, "chest_fly": 35,
    "lat_pulldown": 55, "seated_row": 55, "biceps_curl": 30, "leg_press": 80,
    "leg_curl": 45, "leg_extension": 45, "cable": 75,
}

# ---------------------------------------------------------------------------
# Personal (Tabla 9 y velocidades de la sección 3)
# ---------------------------------------------------------------------------
GRUPOS_PERSONAL = ("R", "PT", "M")   # recepcionistas, entrenadores, técnicos
DOTACION = {"R": 2, "PT": 2, "M": 1}
COSTO_ORDINARIO_H = {"R": 4500, "PT": 8000, "M": 10000}
COSTO_EXTRA_H = {"R": 6750, "PT": 12000, "M": 15000}
PREFIJO_PERSONAL = {"R": "R", "PT": "PT", "M": "M"}   # R-01, PT-01, M-01

VELOCIDAD_PERSONAL = {
    "R": ("triangular", 55, 70, 85),
    "PT": ("triangular", 65, 85, 105),
    "M": ("triangular", 45, 60, 75),
}

# ---------------------------------------------------------------------------
# Agua y toallas (Tablas 10 y 11)
# ---------------------------------------------------------------------------
TOALLAS_INICIALES = 2            # n^T_0, entregadas en recepción
TOALLAS_MIN_INICIAR = 1          # n^T_min
TOALLAS_POR_EJERCICIO = 1        # n^T_ej
TOALLAS_MAX_RETIRO = 2           # n^T_max por visita al dispensador
TIEMPO_RETIRO_AGUA = 0.75        # s^A_ret [min]
TIEMPO_RETIRO_TOALLAS = 0.75     # s^T_ret [min]

CAPACIDAD_BIDON = 20             # Z^A [L]
STOCK_INICIAL_AGUA = 20
UMBRAL_AGUA = 5                  # K^A [L]
INTERVALO_REVISION_AGUA = 35     # Delta^A [min]

CAPACIDAD_DISPENSADOR = 100      # Z^T [toallas]
STOCK_INICIAL_TOALLAS = 100
UMBRAL_TOALLAS = 30              # K^T [toallas]
INTERVALO_REVISION_TOALLAS = 45  # Delta^T [min]

COSTO_AGUA_L = 15                # [CLP/L]
COSTO_TOALLA = 35                # [CLP/toalla]

# Tiempos de reposición [min]
DURACION_REPOSICION = {
    "agua": (
        "mix",
        ((0.75, ("gamma", 16, 0.35)), (0.25, ("lognormal", 2.45, 0.30))),
    ),
    "toallas": ("gamma", 16, 0.25),
}

# Tabla 11: consumo de agua tras cada ejercicio [L], por perfil y categoría
_CONSUMO_NORMAL = {
    "push": ("gamma", 9, 0.03),
    "pull": ("gamma", 9, 0.03),
    "legs": ("gamma", 9, 0.04),
    "multifunction": ("gamma", 9, 0.03),
}
_CONSUMO_INTENSO = {
    "push": ("gamma", 9, 0.045),
    "pull": ("gamma", 9, 0.045),
    "legs": ("gamma", 9, 0.06),
    "multifunction": ("gamma", 9, 0.045),
}
CONSUMO_AGUA = {
    "standard": _CONSUMO_NORMAL,
    "express": _CONSUMO_NORMAL,
    "flexible": _CONSUMO_NORMAL,
    "intense": _CONSUMO_INTENSO,
}

# ---------------------------------------------------------------------------
# Entrega 2: Tablas 21 a 23 (fuentes de aleatoriedad especificadas)
# Se usan exclusivamente estas especificaciones, no los ajustes de la Entrega 1.
# ---------------------------------------------------------------------------
# Tabla 21: tasas del NHPP por perfil [usuarios/h], constantes por bloque
BLOQUES_LLEGADA = ((0, 180), (180, 360), (360, 540), (540, 720), (720, 840))
# bloques: 07:00-10:00, 10:00-13:00, 13:00-16:00, 16:00-19:00, 19:00-21:00
TASAS_LLEGADA = {
    "standard": (5.80, 7.48, 6.61, 9.98, 11.60),
    "express": (2.50, 3.31, 3.31, 4.99, 5.80),
    "flexible": (5.80, 7.48, 6.61, 9.98, 11.60),
    "intense": (5.00, 6.62, 6.62, 9.98, 11.60),
}

# Tabla 22: probabilidad del tipo de rutina según el perfil
PROB_TIPO_RUTINA = {
    "standard": {"push": 0.20, "pull": 0.20, "legs": 0.20, "upper_body": 0.25, "full_body": 0.15},
    "express": {"push": 0.20, "pull": 0.20, "legs": 0.20, "upper_body": 0.25, "full_body": 0.15},
    "flexible": {"push": 0.15, "pull": 0.15, "legs": 0.15, "upper_body": 0.30, "full_body": 0.25},
    "intense": {"push": 0.25, "pull": 0.25, "legs": 0.25, "upper_body": 0.15, "full_body": 0.10},
}

# Duración del ejercicio de fuerza [min]: grupos de máquinas G1 a G4
GRUPO_EJERCICIO = {
    "chest_press": "G1", "shoulder_press": "G1", "lat_pulldown": "G1",
    "seated_row": "G1", "cable": "G1",
    "chest_fly": "G2", "biceps_curl": "G2",
    "leg_press": "G3",
    "leg_curl": "G4", "leg_extension": "G4",
}
DURACION_EJERCICIO = {
    "G1": {
        "standard": ("gamma", 16, 0.50),
        "express": ("betaesc", 3, 3, 3, 6),
        "flexible": ("gamma", 16, 0.50),
        "intense": ("gamma", 16, 0.725),
    },
    "G2": {
        "standard": ("gamma", 16, 0.375),
        "express": ("betaesc", 3, 3, 2.5, 5),
        "flexible": ("gamma", 16, 0.375),
        "intense": ("gamma", 16, 0.54375),
    },
    "G3": {
        "standard": ("gamma", 16, 0.625),
        "express": ("betaesc", 3, 3, 4, 7),
        "flexible": ("gamma", 16, 0.625),
        "intense": ("gamma", 16, 0.90625),
    },
    "G4": {
        "standard": ("gamma", 16, 0.4375),
        "express": ("betaesc", 3, 3, 3, 5.5),
        "flexible": ("gamma", 16, 0.4375),
        "intense": ("gamma", 16, 0.634375),
    },
}

# Duración de la sesión de cardio [min]
DURACION_CARDIO = {
    "standard": ("min", 28, ("gamma", 9, 2.0)),
    "express": ("betaesc", 3, 3, 6, 12),
    "flexible": (
        "mix",
        ((0.75, ("gamma", 12, 1.2)), (0.25, ("lognormal", 3.0, 0.18))),
    ),
    "intense": (
        "mix",
        ((0.70, ("gamma", 10, 2.3)), (0.30, ("lognormal", 3.55, 0.20))),
    ),
}

# Tabla 23: tiempo de reparación por tipo de máquina [min]
_REP_EMPUJE = (
    "mix",
    ((0.75, ("gamma", 12, 1.35)), (0.25, ("lognormal", 3.55, 0.18))),
)
_REP_JALON = ("min", 48, ("loglogistic", 4.2, 20.5))
_REP_PIERNAS = (
    "mix",
    ((0.65, ("gamma", 12, 2.1)), (0.35, ("lognormal", 3.7, 0.16))),
)
DURACION_REPARACION = {
    "treadmill": ("min", 50, ("gamma", 7, 5)),
    "chest_press": _REP_EMPUJE,
    "shoulder_press": _REP_EMPUJE,
    "chest_fly": _REP_EMPUJE,
    "lat_pulldown": _REP_JALON,
    "seated_row": _REP_JALON,
    "biceps_curl": _REP_JALON,
    "leg_press": _REP_PIERNAS,
    "leg_curl": _REP_PIERNAS,
    "leg_extension": _REP_PIERNAS,
    "cable": (
        "min",
        55,
        (
            "mix",
            ((0.70, ("weibull", 4, 21)), (0.30, ("lognormal", 3.55, 0.20))),
        ),
    ),
}

# ---------------------------------------------------------------------------
# Ejecución: réplicas, semillas y log (editables sin tocar la lógica)
# ---------------------------------------------------------------------------
N_REPLICAS_VALIDACION = 300      # Parte 2
N_REPLICAS_ANALISIS = 200        # Parte 3 (100 o 200)
SEMILLA_BASE = 2026              # la réplica i usa la semilla SEMILLA_BASE + i
LOG_ACTIVO = False               # parámetro único que activa el log de eventos
REPLICA_LOG = 1                  # réplica que se registra cuando LOG_ACTIVO
ARCHIVO_LOG = "log_eventos.csv"
ARCHIVO_RESULTADOS = "resultados_replicas.csv"
T_MAX_REPLICA = 2 * T_CIERRE      # guarda: error si una réplica no termina antes


def validar_config() -> None:
    """Chequea consistencia interna de los parámetros."""
    assert abs(OMEGA_MANHATTAN + OMEGA_EUCLIDIANA - 1) < 1e-12
    assert T_ULTIMA_ADMISION <= T_CIERRE
    assert N_FILAS * N_COLUMNAS == 49
    celdas = [c for lst in CELDAS_POR_TIPO.values() for c in lst]
    assert len(celdas) == len(set(celdas)), "dos unidades en la misma celda"
    assert all(1 <= c <= N_FILAS * N_COLUMNAS for c in celdas)
    assert set(CELDAS_POR_TIPO) == set(PROB_FALLA) == set(CATEGORIA_MAQUINA)
    assert set(CELDAS_POR_TIPO) == set(COSTO_USO_MIN) == set(COSTO_REPARACION)
    assert set(CELDAS_POR_TIPO) == set(COSTO_INDISPONIBILIDAD_MIN)
    assert set(PROB_ASISTENCIA) == set(CELDAS_POR_TIPO) - {"treadmill"}
    for pesos in PESOS_INSATISFACCION.values():
        assert abs(sum(pesos) - 1) < 1e-12
    for dist in (PROB_EMPUJE_PRINCIPAL, PROB_JALON_PRINCIPAL, PROB_FULL_PIERNAS,
                 PROB_FULL_EMPUJE, PROB_FULL_JALON, PROB_FULL_CATEGORIA_COMPLEMENTO):
        assert abs(sum(dist.values()) - 1) < 1e-12
    for perfil in PERFILES:
        assert perfil in PERMANENCIA_MAXIMA and perfil in VELOCIDAD_USUARIO
        assert perfil in DURACION_REGISTRO and perfil in CONSUMO_AGUA
    assert set(PROB_POLEA) == set(TIPOS_RUTINA)
    for tasas in TASAS_LLEGADA.values():
        assert len(tasas) == len(BLOQUES_LLEGADA)
    esperadas = sum(
        t * (fin - ini) / 60
        for tasas in TASAS_LLEGADA.values()
        for t, (ini, fin) in zip(tasas, BLOQUES_LLEGADA)
    )
    assert abs(esperadas - 387.41) < 1e-6, esperadas
    for probs in PROB_TIPO_RUTINA.values():
        assert abs(sum(probs.values()) - 1) < 1e-12
    assert set(GRUPO_EJERCICIO) == set(CELDAS_POR_TIPO) - {"treadmill"}
    assert set(DURACION_REPARACION) == set(CELDAS_POR_TIPO)
    assert STOCK_INICIAL_AGUA <= CAPACIDAD_BIDON
    assert STOCK_INICIAL_TOALLAS <= CAPACIDAD_DISPENSADOR


if __name__ == "__main__":
    validar_config()
    print(f"config OK: {len(UNIDADES)} unidades, {len(CELDAS_POR_TIPO)} tipos de máquina")