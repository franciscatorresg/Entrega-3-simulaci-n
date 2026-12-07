"""Preparación de la visita: rutina de fuerza, polea, asistencia y cardio (sección 2.5).

Se sortea al llegar el usuario, en este orden:
    1. tipo de rutina R_i (Tabla 22)
    2. composición de la rutina (Tablas 4, 5, 12 y 13)
    3. orden de ejecución según el perfil (Tabla 6)
    4. polea adicional B^P_i (Tabla 14), al final de la secuencia
    5. asistencia a_ij de cada ejercicio (Tabla 15)
    6. cardio planificado B^C_i (Tabla 8)
El resultado es la lista L_i = {(e_ij, m_ij, a_ij)}: cada ejercicio indica el
TIPO de máquina, no una unidad física (la unidad se elige al intentarlo).
"""
from __future__ import annotations

from dataclasses import dataclass, field

try:
    from . import config
except ImportError:  # permite ejecutar desde src/
    import config

# Estados de un ejercicio dentro de L_i (sección 2.6)
PENDIENTE, COMPLETADO, OMITIDO = "pendiente", "completado", "omitido"

# Ejercicios de cada categoría (rutinas de empuje, jalón y piernas: los tres)
EJERCICIOS_CATEGORIA = {
    "push": ("chest_press", "shoulder_press", "chest_fly"),
    "pull": ("lat_pulldown", "seated_row", "biceps_curl"),
    "legs": ("leg_press", "leg_extension", "leg_curl"),
}

# Tabla 6: orden de ejecución de las rutinas de una categoría, por perfil.
# El perfil flexible no tiene orden fijo (selección dinámica en usuario.py);
# se le deja la composición en el orden base del perfil estándar.
ORDEN_CATEGORIA = {
    "push": {
        "standard": ("chest_press", "shoulder_press", "chest_fly"),
        "express": ("chest_press", "chest_fly", "shoulder_press"),
        "intense": ("chest_press", "shoulder_press", "chest_fly"),
    },
    "pull": {
        "standard": ("lat_pulldown", "seated_row", "biceps_curl"),
        "express": ("lat_pulldown", "biceps_curl", "seated_row"),
        "intense": ("seated_row", "lat_pulldown", "biceps_curl"),
    },
    "legs": {
        "standard": ("leg_press", "leg_extension", "leg_curl"),
        "express": ("leg_press", "leg_extension", "leg_curl"),
        "intense": ("leg_press", "leg_curl", "leg_extension"),
    },
}

# Tabla 6: orden de los componentes de tren superior y cuerpo completo
# EP/JP = empuje/jalón principal, ES/JS = secundarios (Tabla 4)
# P/E/J/C = piernas, empuje, jalón y complemento (Tabla 5)
ORDEN_COMPONENTES = {
    "upper_body": {
        "standard": ("EP", "JP", "ES", "JS"),
        "express": ("EP", "JP", "JS", "ES"),
        "intense": ("EP", "ES", "JP", "JS"),
    },
    "full_body": {
        "standard": ("P", "E", "J", "C"),
        "express": ("E", "J", "P", "C"),
        "intense": ("P", "E", "J", "C"),
    },
}


@dataclass
class Ejercicio:
    """Un elemento (e_ij, m_ij, a_ij) de L_i, con su estado durante la visita."""
    posicion: int                 # j en J_i = (1, ..., n_i)
    maquina: str                  # tipo de máquina m_ij (p. ej. 'chest_press')
    categoria: str                # g_ij: push, pull, legs o multifunction
    asistencia: bool              # a_ij: requiere entrenador
    estado: str = PENDIENTE
    espera_acumulada: float = 0.0  # espera en cola de este ejercicio (tolerancia)
    intentos: int = 0


@dataclass
class Rutina:
    tipo: str                               # R_i
    ejercicios: list[Ejercicio] = field(default_factory=list)   # en orden de ejecución
    polea: bool = False                     # B^P_i
    cardio_planificado: bool = False        # B^C_i

    @property
    def n_ejercicios(self) -> int:
        return len(self.ejercicios)

    def con_estado(self, estado: str) -> list[Ejercicio]:
        return [e for e in self.ejercicios if e.estado == estado]


# ---------------------------------------------------------------------------
# Sorteos auxiliares
# ---------------------------------------------------------------------------
def _elegir(probs: dict, rng) -> str:
    """Selección categórica según un diccionario {alternativa: probabilidad}."""
    opciones = list(probs)
    return opciones[int(rng.choice(len(opciones), p=[probs[o] for o in opciones]))]


def _bernoulli(p: float, rng) -> bool:
    return bool(rng.random() < p)


# ---------------------------------------------------------------------------
# Composición (Tablas 4, 5, 12 y 13) y orden (Tabla 6)
# ---------------------------------------------------------------------------
def _componentes_tren_superior(rng) -> dict:
    """Tabla 4: empuje y jalón principales (Tabla 12) y sus secundarios."""
    ep = _elegir(config.PROB_EMPUJE_PRINCIPAL, rng)
    jp = _elegir(config.PROB_JALON_PRINCIPAL, rng)
    es = "shoulder_press" if ep != "shoulder_press" else "chest_fly"
    js = "seated_row" if jp != "seated_row" else "biceps_curl"
    return {"EP": ep, "JP": jp, "ES": es, "JS": js}


def _componentes_cuerpo_completo(rng) -> dict:
    """Tabla 5: piernas, empuje, jalón (Tabla 13) y un complemento sin repetir."""
    p = _elegir(config.PROB_FULL_PIERNAS, rng)
    e = _elegir(config.PROB_FULL_EMPUJE, rng)
    j = _elegir(config.PROB_FULL_JALON, rng)
    categoria = _elegir(config.PROB_FULL_CATEGORIA_COMPLEMENTO, rng)
    elegibles = [m for m in EJERCICIOS_CATEGORIA[categoria] if m not in (p, e, j)]
    c = elegibles[int(rng.integers(len(elegibles)))]   # uniforme entre los no usados
    return {"P": p, "E": e, "J": j, "C": c}


def secuencia_base(tipo: str, perfil: str, rng) -> list[str]:
    """Tipos de máquina de la rutina (sin polea), en el orden del perfil."""
    perfil_orden = "standard" if perfil == "flexible" else perfil
    if tipo in EJERCICIOS_CATEGORIA:
        return list(ORDEN_CATEGORIA[tipo][perfil_orden])
    if tipo == "upper_body":
        componentes = _componentes_tren_superior(rng)
    elif tipo == "full_body":
        componentes = _componentes_cuerpo_completo(rng)
    else:
        raise ValueError(f"Tipo de rutina desconocido: {tipo!r}")
    return [componentes[k] for k in ORDEN_COMPONENTES[tipo][perfil_orden]]


# ---------------------------------------------------------------------------
# Construcción completa de la rutina
# ---------------------------------------------------------------------------
def construir_rutina(perfil: str, rng, muestreo) -> Rutina:
    """Sortea R_i, la composición, la polea, la asistencia y el cardio."""
    tipo = muestreo.tipo_rutina(perfil, rng)                     # Tabla 22
    maquinas = secuencia_base(tipo, perfil, rng)                 # Tablas 4-6, 12, 13
    polea = _bernoulli(config.PROB_POLEA[tipo][perfil], rng)     # Tabla 14
    if polea:
        maquinas.append("cable")   # al final (E, X, I); para F queda como pendiente más
    ejercicios = [
        Ejercicio(
            posicion=j,
            maquina=m,
            categoria=config.CATEGORIA_MAQUINA[m],
            asistencia=_bernoulli(config.PROB_ASISTENCIA[m][perfil], rng),   # Tabla 15
        )
        for j, m in enumerate(maquinas, start=1)
    ]
    cardio = _bernoulli(config.PROB_CARDIO[perfil], rng)         # Tabla 8
    return Rutina(tipo=tipo, ejercicios=ejercicios, polea=polea, cardio_planificado=cardio)