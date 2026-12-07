"""Medidas de desempeño de una réplica (Tablas 24 a 28 del enunciado).

Es cálculo puro: recibe los datos que dejó la réplica y devuelve un diccionario
con los mismos nombres de columna que referencia_50.csv. Los indicadores cuyo
denominador es cero valen None (NA), nunca cero; los conteos y duraciones
acumuladas sí pueden valer cero.

Tanda A: demanda, ocupación y tiempos de visita (13 medidas) y cumplimiento de
rutinas y experiencia (14 medidas).
Tanda B: máquinas, personal, insumos, fallas, cierre y costos (23 medidas).

Contrato de datos. Cada usuario (también los rechazados) debe tener estos
atributos:
    perfil                 'standard', 'express', 'flexible' o 'intense'
    t_llegada              instante de llegada al acceso [min]
    admitido               True si cruzó el acceso, False si fue rechazado
    t_salida               instante en que cruzó la celda 1 al salir (None si rechazado)
    espera_recepcion, espera_maquina, espera_asistencia,
    espera_cardio, espera_agua, espera_toallas      [min]
    n_ejercicios           |L_i|, ejercicios de fuerza asignados
    n_completados, n_omitidos, n_pendientes         al instante de salida
    cardio_planificado, cardio_completado           booleanos
    insatisfaccion         D_i en [0, 1]

Contrato de datos de la tanda B (en DatosReplica):
    unidades               una por unidad física, con
                             .tipo              'treadmill', 'chest_fly', ...
                             .historial_estado  lista (t, estado), estado en
                                                'libre' | 'ocupada' | 'fuera_servicio';
                                                'ocupada' va desde que el usuario toma la
                                                unidad hasta que la suelta
                             .tiempo_efectivo   minutos de uso efectivo acumulados
                                                (ejercicio o cardio, sin traslado ni espera
                                                del entrenador)
    colas                  dict tipo -> lista (t, n): usuarios esperando máquinas de ese tipo
    trabajadores           uno por trabajador, con
                             .grupo             'R', 'PT' o 'M'
                             .historial_estado  lista (t, estado), 'ocupado' cuando atiende
                                                (incluye sus desplazamientos de trabajo)
                             .t_salida          instante en que cruzó la celda 1
    esperas_entrenador     lista de minutos entre la solicitud y la llegada del entrenador
    stock_agua, stock_toallas   lista (t, nivel) del stock del punto
    litros_entregados, toallas_entregadas   volumen de agua y toallas entregado a usuarios
    fallas                 una por falla, con .tipo, .t_falla, .t_ini_rep, .t_fin_rep
    n_cierre               usuarios dentro del recinto en t = T
    t_post                 max{0, t_salida_ultimo_trabajador - T}
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import math

import numpy as np

try:
    from . import config
    from .historial import Historial, integral, media, tiempo_donde, episodios_a_cero
except ImportError:  # permite ejecutar desde src/
    import config
    from historial import Historial, integral, media, tiempo_donde, episodios_a_cero

COMPONENTES_ESPERA = (
    "espera_recepcion", "espera_maquina", "espera_asistencia",
    "espera_cardio", "espera_agua", "espera_toallas",
)


@dataclass
class DatosReplica:
    """Datos que deja una réplica y que necesitan las medidas."""
    usuarios: list[Any]
    ocupacion: Historial
    T: float = config.T_CIERRE
    # tanda B (ver contrato en el docstring del módulo)
    unidades: list[Any] = field(default_factory=list)
    colas: dict = field(default_factory=dict)
    trabajadores: list[Any] = field(default_factory=list)
    esperas_entrenador: list[float] = field(default_factory=list)
    stock_agua: list = field(default_factory=lambda: [(0.0, config.STOCK_INICIAL_AGUA)])
    stock_toallas: list = field(default_factory=lambda: [(0.0, config.STOCK_INICIAL_TOALLAS)])
    litros_entregados: float = 0.0
    toallas_entregadas: float = 0.0
    fallas: list[Any] = field(default_factory=list)
    n_cierre: int = 0
    t_post: float = 0.0
    dotacion: dict = field(default_factory=lambda: dict(config.DOTACION))
    costo_compra: float = 0.0


# ---------------------------------------------------------------------------
# Utilidades
# ---------------------------------------------------------------------------
def _media(valores) -> float | None:
    valores = list(valores)
    return float(np.mean(valores)) if valores else None


def _cuantil(valores, p: float) -> float | None:
    valores = list(valores)
    return float(np.quantile(valores, p)) if valores else None   # interpolación lineal


def _razon(numerador, denominador) -> float | None:
    return numerador / denominador if denominador > 0 else None


def espera_total(u) -> float:
    """W^tot_i = W^rec + W^maq + W^asist + W^card + W^A + W^T."""
    return sum(getattr(u, c) for c in COMPONENTES_ESPERA)


def _completo(u) -> bool:
    return u.n_completados == u.n_ejercicios


# ---------------------------------------------------------------------------
# Tabla 24: demanda, ocupación y tiempos de visita (13 medidas)
# ---------------------------------------------------------------------------
def medidas_demanda(d: DatosReplica) -> dict:
    admitidos = [u for u in d.usuarios if u.admitido]
    n_lleg = len(d.usuarios)
    n_rech = n_lleg - len(admitidos)

    estancias = [u.t_salida - u.t_llegada for u in admitidos]
    esperas = [espera_total(u) for u in admitidos]

    m = {
        "arrivals": n_lleg,
        "rejection_rate": _razon(n_rech, n_lleg),
        "mean_occupancy": d.ocupacion.media(d.T),
        "proportion_at_capacity": d.ocupacion.tiempo_donde(
            lambda o: o == config.CAPACIDAD_MAXIMA, d.T) / d.T,
        "mean_stay": _media(estancias),
        "p90_stay": _cuantil(estancias, 0.90),
        "mean_total_wait": _media(esperas),
        "p90_total_wait": _cuantil(esperas, 0.90),
    }
    # espera total media según la franja horaria de llegada (no de la espera)
    for b, (inicio, fin) in enumerate(config.BLOQUES_LLEGADA, start=1):
        m[f"mean_total_wait_block_{b}"] = _media(
            espera_total(u) for u in admitidos if inicio <= u.t_llegada < fin)
    return m


# ---------------------------------------------------------------------------
# Tabla 25: cumplimiento de rutinas, cardio y experiencia (14 medidas)
# ---------------------------------------------------------------------------
def medidas_rutinas(d: DatosReplica) -> dict:
    admitidos = [u for u in d.usuarios if u.admitido]
    planificados = sum(u.n_ejercicios for u in admitidos)
    cardio_plan = sum(1 for u in admitidos if u.cardio_planificado)

    m = {
        "exercise_completion_rate": _razon(
            sum(u.n_completados for u in admitidos), planificados),
        "routine_completion_rate": _razon(
            sum(1 for u in admitidos if _completo(u)), len(admitidos)),
        "cardio_completion_rate": _razon(
            sum(1 for u in admitidos if u.cardio_completado), cardio_plan),
        "omitted_exercises": sum(u.n_omitidos for u in admitidos),
        "pending_exercises": sum(u.n_pendientes for u in admitidos),
        "mean_dissatisfaction": _media(u.insatisfaccion for u in admitidos),
    }
    for perfil in config.PERFILES:
        del_perfil = [u for u in admitidos if u.perfil == perfil]
        m[f"routine_completion_rate_{perfil}"] = _razon(
            sum(1 for u in del_perfil if _completo(u)), len(del_perfil))
    for perfil in config.PERFILES:
        m[f"mean_dissatisfaction_{perfil}"] = _media(
            u.insatisfaccion for u in admitidos if u.perfil == perfil)
    return m


# ---------------------------------------------------------------------------
# Tabla 26: utilización de máquinas, personal y colas (13 medidas)
# ---------------------------------------------------------------------------
TIPOS_UTILIZACION = ("treadmill", "chest_fly", "seated_row", "leg_press", "cable")


def _unidades_de(d: DatosReplica, tipo: str) -> list:
    return [u for u in d.unidades if u.tipo == tipo]


def utilizacion_operativa(d: DatosReplica, tipo: str) -> float | None:
    """U^op_m: tiempo ocupado de las unidades del tipo / (n_unidades * T)."""
    unidades = _unidades_de(d, tipo)
    if not unidades:
        return None
    ocupado = sum(tiempo_donde(u.historial_estado, lambda e: e == "ocupada", d.T)
                  for u in unidades)
    return ocupado / (len(unidades) * d.T)


def utilizacion_efectiva(d: DatosReplica, tipo: str) -> float | None:
    """U^ef_m: uso efectivo acumulado / (n_unidades * T)."""
    unidades = _unidades_de(d, tipo)
    if not unidades:
        return None
    return sum(u.tiempo_efectivo for u in unidades) / (len(unidades) * d.T)


def largo_medio_cola(d: DatosReplica, tipo: str) -> float | None:
    """Largo medio de cola del tipo, por unidad: (1/T) int Q_m dt / n_unidades."""
    unidades = _unidades_de(d, tipo)
    if not unidades or tipo not in d.colas:
        return None
    return media(d.colas[tipo], d.T) / len(unidades)


def utilizacion_personal(d: DatosReplica, grupo: str) -> float | None:
    """Tiempo ocupado del grupo / (N_g * T)."""
    miembros = [w for w in d.trabajadores if w.grupo == grupo]
    if not miembros:
        return None
    ocupado = sum(tiempo_donde(w.historial_estado, lambda e: e == "ocupado", d.T)
                  for w in miembros)
    return ocupado / (len(miembros) * d.T)


def medidas_utilizacion(d: DatosReplica) -> dict:
    m = {f"operational_utilization_{t}": utilizacion_operativa(d, t)
         for t in TIPOS_UTILIZACION}
    m["effective_utilization_chest_fly"] = utilizacion_efectiva(d, "chest_fly")
    m["mean_queue_length_chest_fly"] = largo_medio_cola(d, "chest_fly")
    m["mean_queue_length_seated_row"] = largo_medio_cola(d, "seated_row")
    m["reception_utilization"] = utilizacion_personal(d, "R")
    m["trainer_utilization"] = utilizacion_personal(d, "PT")
    m["technician_utilization"] = utilizacion_personal(d, "M")
    m["mean_trainer_wait"] = _media(d.esperas_entrenador)
    return m


# ---------------------------------------------------------------------------
# Tabla 27: insumos, fallas y mantenimiento (6 medidas)
# ---------------------------------------------------------------------------
def indisponibilidad(f, T: float) -> float:
    """T^down_f = max{0, min{t_fin_rep, T} - t_falla}."""
    return max(0.0, min(f.t_fin_rep, T) - f.t_falla)


def medidas_insumos_fallas(d: DatosReplica) -> dict:
    return {
        "water_stockouts": episodios_a_cero(d.stock_agua, d.T),
        "towel_stockouts": episodios_a_cero(d.stock_toallas, d.T),
        "water_stockout_duration": tiempo_donde(d.stock_agua, lambda s: s == 0, d.T),
        "towel_stockout_duration": tiempo_donde(d.stock_toallas, lambda s: s == 0, d.T),
        "machine_failures": len(d.fallas),
        "machine_downtime": sum(indisponibilidad(f, d.T) for f in d.fallas),
        "mean_repair_wait": _media(f.t_ini_rep - f.t_falla for f in d.fallas),
    }


# ---------------------------------------------------------------------------
# Tabla 28: cierre y costo operacional (4 medidas), sección 2.10 del enunciado
# ---------------------------------------------------------------------------
def costos(d: DatosReplica) -> dict:
    """Componentes del costo operacional diario [CLP/jornada]."""
    # personal: jornada ordinaria de toda la dotación + horas extra por trabajador,
    # redondeadas hacia arriba individualmente
    c_pers = config.HORAS_ORDINARIAS * sum(
        config.COSTO_ORDINARIO_H[g] * n for g, n in d.dotacion.items())
    for w in d.trabajadores:
        h_ext = max(0.0, (w.t_salida - d.T) / 60.0)
        c_pers += config.COSTO_EXTRA_H[w.grupo] * math.ceil(h_ext)
    # insumos: litros de agua y toallas entregados a los usuarios
    c_ins = (config.COSTO_AGUA_L * d.litros_entregados
             + config.COSTO_TOALLA * d.toallas_entregadas)
    # uso de máquinas: minutos de uso efectivo por tipo (se cobra todo el uso)
    c_maq = sum(config.COSTO_USO_MIN[u.tipo] * u.tiempo_efectivo for u in d.unidades)
    # fallas: reparación completa e indisponibilidad hasta T
    c_fallas = sum(config.COSTO_REPARACION[f.tipo]
                   + config.COSTO_INDISPONIBILIDAD_MIN[f.tipo] * indisponibilidad(f, d.T)
                   for f in d.fallas)
    # rechazos y experiencia
    c_rech = sum(config.COSTO_RECHAZO[u.perfil] for u in d.usuarios if not u.admitido)
    c_exp = sum(config.COSTO_EXPERIENCIA[u.perfil] * u.insatisfaccion
                for u in d.usuarios if u.admitido)
    return {"pers": c_pers, "ins": c_ins, "maq": c_maq,
            "fallas": c_fallas, "rech": c_rech, "exp": c_exp,
            "compra": d.costo_compra}


def medidas_cierre_costos(d: DatosReplica) -> dict:
    c = costos(d)
    total = sum(c.values())
    n_adm = sum(1 for u in d.usuarios if u.admitido)
    return {
        "occupancy_at_close": d.n_cierre,
        "post_close_operation_minutes": d.t_post,
        "total_cost": total,
        "cost_per_admitted": _razon(total, n_adm),
    }


# ---------------------------------------------------------------------------
# Interfaz
# ---------------------------------------------------------------------------
def calcular_medidas_desde_datos(d: DatosReplica) -> dict:
    """Las 50 medidas, en el orden y con los nombres de referencia_50.csv."""
    return {**medidas_demanda(d), **medidas_rutinas(d), **medidas_utilizacion(d),
            **medidas_insumos_fallas(d), **medidas_cierre_costos(d)}


def calcular_medidas(sistema) -> dict:
    """Arma los datos desde el simulador y calcula las medidas.

    Los nombres de atributo de `sistema` son los del contrato del módulo; si los
    módulos de máquinas, personal e insumos usan otros, se ajustan solo aquí.
    """
    jornada = sistema.jornada
    datos = DatosReplica(
        usuarios=sistema.usuarios,
        ocupacion=jornada.ocupacion,
        unidades=list(sistema.maquinas.unidades),
        colas=sistema.maquinas.historial_cola,
        trabajadores=list(sistema.personal.trabajadores),
        esperas_entrenador=list(sistema.personal.esperas_entrenador),
        stock_agua=sistema.insumos.historial_stock["agua"],
        stock_toallas=sistema.insumos.historial_stock["toallas"],
        litros_entregados=sistema.insumos.litros_entregados,
        toallas_entregadas=sistema.insumos.toallas_entregadas,
        fallas=list(sistema.maquinas.fallas),
        n_cierre=jornada.usuarios_al_cierre or 0,
        t_post=jornada.t_post,
        dotacion={
            g: sum(1 for w in sistema.personal.trabajadores if w.grupo == g)
            for g in config.DOTACION
        },
        costo_compra=getattr(sistema, "costo_compra", 0.0),
        )
    return calcular_medidas_desde_datos(datos)