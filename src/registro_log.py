"""Archivo de log de eventos de una réplica (Parte 1 b iii del enunciado).

El log se activa o desactiva con un único parámetro: `LOG_ACTIVO` en config.py
(o `--log` en el runner). Desactivado, el runner no crea ningún RegistroLog y
los módulos reciben log = None, con lo que `registrar_evento` no hace nada.

Formato: CSV con las columnas del log de referencia, separador ';', coma
decimal y codificación utf-8-sig:

    replication;event_seq;minute;clock_time;event;entity_type;entity_id;
    profile;location;resource;details

`details` es un JSON con el resto de la información del evento.

Uso desde cualquier módulo (siempre a través de `log.registrar`):

    log.registrar("machine_acquired", user_id="U-0005", profile="express",
                  location=42, resource="chest_press-01",
                  machine_type="chest_press", queue_wait=0.0)

Reglas de las llamadas:
  * El instante es `event_time` si se entrega; si no, `env.now` (el runner
    vincula el entorno SimPy con `vincular`).
  * La entidad sale de `entity_type` y `entity_id` si se entregan; si no, de
    `user_id`, `worker_id` o `unit_id`, en ese orden; si no hay ninguno, es el
    sistema.
  * `profile`, `location` y `resource` van a su columna. Cualquier otro
    argumento va a `details`; los argumentos con valor None se omiten. Un
    diccionario `details=` se escribe tal cual, incluidos sus None (null).
  * El perfil de un usuario se recuerda desde el primer evento que lo
    entregue (por ejemplo `arrival`), así que los eventos siguientes del mismo
    usuario no necesitan repetirlo.

Eventos de máquinas y personal (maquinas.py y personal.py): sus nombres y
campos propios se traducen al esquema del log de referencia con la tabla
REGLAS de este archivo. Un evento sin regla se escribe tal cual llega, y una
llamada que ya trae `entity_id` o `details` se considera en formato de
referencia y tampoco se traduce.
"""
from __future__ import annotations

import csv
import json
import os

try:
    from . import config
except ImportError:  # permite ejecutar desde src/
    import config

COLUMNAS = ("replication", "event_seq", "minute", "clock_time", "event",
            "entity_type", "entity_id", "profile", "location", "resource", "details")

GRUPO_RECURSO = {"R": "receptionists", "PT": "trainers", "M": "technicians"}
PUNTO_INSUMO = {"agua": "water", "toallas": "towels"}

# claves que ya tienen columna propia o que no aportan al detalle
_NO_DETALLE = {"event_time", "entity_type", "entity_id", "user_id", "worker_id",
               "unit_id", "profile", "location", "resource", "outcome", "details"}

_UNIDAD_POR_CELDA = {(tipo, celda): clave
                     for clave, (tipo, celda) in config.UNIDADES.items()}
_UNIDAD_POR_CELDA_SOLA = {celda: clave
                          for clave, (_tipo, celda) in config.UNIDADES.items()}


# ---------------------------------------------------------------------------
# Utilidades de formato
# ---------------------------------------------------------------------------
def hora_del_dia(minuto: float) -> str:
    """Hora del reloj (HH:MM:SS) de un instante en minutos desde la apertura."""
    h0, m0 = (int(x) for x in config.HORA_APERTURA.split(":"))
    segundos = int(round((h0 * 60 + m0 + minuto) * 60))
    return f"{segundos // 3600 % 24:02d}:{segundos // 60 % 60:02d}:{segundos % 60:02d}"


def _numero(x: float) -> str:
    """Decimal con coma y 4 decimales como máximo (como el log de referencia)."""
    return repr(round(float(x), 4)).replace(".", ",")


def _limpiar(valor):
    """Redondea los decimales y deja el valor serializable en JSON."""
    if isinstance(valor, float):
        return round(valor, 4)
    if isinstance(valor, (list, tuple)):
        return [_limpiar(v) for v in valor]
    if isinstance(valor, dict):
        return {k: _limpiar(v) for k, v in valor.items()}
    if hasattr(valor, "item"):          # escalares de numpy
        return _limpiar(valor.item())
    return valor


def id_unidad(unit_id=None, tipo=None, celda=None):
    """Identificador de unidad con la numeración de config.UNIDADES (tipo-NN).

    Acepta el identificador ya numerado ('chest_press-01'), el identificador
    por celda ('chest_press-42') o el par (tipo, celda).
    """
    if unit_id is not None and unit_id in config.UNIDADES:
        return unit_id
    if unit_id is not None:
        tipo_u, _, celda_u = str(unit_id).rpartition("-")
        if celda_u.isdigit() and (tipo_u, int(celda_u)) in _UNIDAD_POR_CELDA:
            return _UNIDAD_POR_CELDA[(tipo_u, int(celda_u))]
        return unit_id
    if tipo is not None and celda is not None:
        return _UNIDAD_POR_CELDA.get((tipo, int(celda)))
    return None


def _grupo(worker_id) -> str | None:
    return None if worker_id is None else str(worker_id).split("-")[0]


# ---------------------------------------------------------------------------
# Traducción de los eventos de maquinas.py y personal.py
# ---------------------------------------------------------------------------
# Cada regla devuelve (evento, tipo_entidad, id_entidad, recurso, ubicación, detalle)
# a partir de los campos de la llamada. Los campos que la llamada no trae quedan
# fuera del detalle (no se inventan).
def _regla_cola_maquina(c):
    return ("machine_queue_enter", "user", c.get("user_id"), id_unidad(c.get("unit_id")),
            c.get("destination"), {"machine_type": c.get("resource")})


def _regla_asignacion(c):
    return ("machine_acquired", "user", c.get("user_id"), id_unidad(c.get("unit_id")),
            c.get("destination"),
            {"machine_type": c.get("resource"), "queue_wait": c.get("wait_min")})


def _regla_falla(c):
    return ("machine_failure", "machine", id_unidad(c.get("unit_id")), c.get("resource"),
            c.get("destination"), {})


def _regla_reasignacion(c):
    nueva = id_unidad(tipo=c.get("resource"), celda=c.get("destination"))
    return ("queue_reassigned_failure", "user", c.get("user_id"), nueva,
            c.get("destination"), {"from_unit": id_unidad(c.get("unit_id"))})


def _regla_inicio_reparacion(c):
    return ("repair_start", "machine", id_unidad(c.get("unit_id")), c.get("worker_id"),
            c.get("destination"),
            {"machine_type": c.get("resource"), "repair_wait": c.get("wait_min")})


def _regla_fin_reparacion(c):
    return ("repair_end", "machine", id_unidad(c.get("unit_id")), c.get("worker_id"),
            c.get("destination"),
            {"machine_type": c.get("resource"), "duration": c.get("duration_min")})


def _regla_viaje_trabajador(c):
    return ("worker_travel_end", "worker", c.get("worker_id"),
            GRUPO_RECURSO.get(_grupo(c.get("worker_id"))), c.get("destination"),
            {"origin": c.get("origin"), "destination": c.get("destination"),
             "duration": c.get("duration_min")})


def _regla_inicio_registro(c):
    return ("registration_start", "user", c.get("user_id"), c.get("worker_id"),
            None, {"queue_wait": c.get("wait_min")})


def _regla_fin_registro(c):
    return ("registration_end", "user", c.get("user_id"), c.get("worker_id"),
            None, {"duration": c.get("duration_min")})


def _regla_fin_reposicion(c):
    punto = PUNTO_INSUMO.get(c.get("resource"), c.get("resource"))
    return (f"{punto}_replenishment_end", "worker", c.get("worker_id"), punto,
            c.get("destination"), {"duration": c.get("duration_min")})


def _regla_llegada_entrenador(c):
    unidad = _UNIDAD_POR_CELDA_SOLA.get(c.get("destination"))
    return ("trainer_arrival", "worker", c.get("worker_id"), unidad,
            c.get("destination"),
            {"user_id": c.get("user_id"), "user_wait": c.get("wait_min")})


def _regla_salida_trabajador(c):
    grupo = GRUPO_RECURSO.get(c.get("resource"), c.get("resource"))
    return ("staff_exit", "worker", c.get("worker_id"), grupo, c.get("destination"),
            {"group": grupo, "overtime_minutes": c.get("overtime_min")})


def _regla_inicio_cierre(c):
    return ("close_started", "system", "system", None, None, {})


REGLAS = {
    "machine_queue_enter": _regla_cola_maquina,
    "machine_assigned": _regla_asignacion,
    "machine_failure": _regla_falla,
    "machine_queue_reassigned": _regla_reasignacion,
    "repair_start": _regla_inicio_reparacion,
    "repair_end": _regla_fin_reparacion,
    "worker_travel": _regla_viaje_trabajador,
    "registration_start": _regla_inicio_registro,
    "registration_end": _regla_fin_registro,
    "restock_end": _regla_fin_reposicion,
    "trainer_service_start": _regla_llegada_entrenador,
    "worker_exit": _regla_salida_trabajador,
    "staff_closing_started": _regla_inicio_cierre,
}

# Eventos de Pauli que no tienen equivalente en el log de referencia: se escriben
# con su nombre y la regla general (entidad por user_id, worker_id o unit_id).
EVENTOS_PROPIOS = ("machine_repaired", "machine_repaired_after_close",
                   "machine_request_cancelled", "trainer_request_cancelled",
                   "trainer_service_end", "repair_queued")

_RENOMBRE_GENERAL = {"wait_min": "wait", "duration_min": "duration"}


class RegistroLog:
    """Escribe el log de una réplica; `registrar` es la única operación de los módulos."""

    def __init__(self, ruta: str, replicacion: int = 1, env=None):
        carpeta = os.path.dirname(os.path.abspath(ruta))
        os.makedirs(carpeta, exist_ok=True)
        self.ruta = ruta
        self.replicacion = replicacion
        self.env = env
        self.n_eventos = 0
        self._perfil: dict[str, str] = {}
        self._archivo = open(ruta, "w", newline="", encoding="utf-8-sig")
        self._escritor = csv.writer(self._archivo, delimiter=";")
        self._escritor.writerow(COLUMNAS)

    def vincular(self, env) -> None:
        """Entrega el entorno SimPy para fechar los eventos sin `event_time`."""
        self.env = env

    # ------------------------------------------------------------------
    def registrar(self, event_type: str, **campos) -> None:
        minuto = campos.get("event_time")
        if minuto is None:
            if self.env is None:
                raise RuntimeError("RegistroLog sin entorno: usa vincular(env) o event_time.")
            minuto = self.env.now

        # La tabla REGLAS traduce las llamadas con los campos de maquinas.py y
        # personal.py. Una llamada que ya trae entity_id o details sigue la
        # convención del log de referencia y se escribe sin traducir (varios
        # nombres de evento coinciden entre ambos formatos).
        if event_type in REGLAS and "entity_id" not in campos and "details" not in campos:
            evento, tipo, ident, recurso, ubicacion, detalle = REGLAS[event_type](campos)
            detalle = {k: v for k, v in detalle.items() if v is not None}
        else:
            evento, tipo, ident, recurso, ubicacion, detalle = self._regla_general(
                event_type, campos)

        usuario = campos.get("user_id")
        if campos.get("profile") and usuario:
            self._perfil[usuario] = campos["profile"]
        perfil = campos.get("profile") or (
            self._perfil.get(ident) if tipo == "user" else None)

        self._escribir(minuto, evento, tipo, ident, perfil, ubicacion, recurso, detalle)

    def _regla_general(self, event_type, campos):
        tipo = campos.get("entity_type")
        ident = campos.get("entity_id")
        if ident is None:
            if campos.get("user_id") is not None:
                tipo, ident = "user", campos["user_id"]
            elif campos.get("worker_id") is not None:
                tipo, ident = "worker", campos["worker_id"]
            elif campos.get("unit_id") is not None:
                tipo, ident = "machine", id_unidad(campos["unit_id"])
            else:
                tipo, ident = "system", "system"
        ubicacion = campos.get("location")
        if ubicacion is None:
            ubicacion = campos.get("destination")
        detalle = dict(campos.get("details") or {})
        for clave, valor in campos.items():
            if clave not in _NO_DETALLE and valor is not None:
                detalle[_RENOMBRE_GENERAL.get(clave, clave)] = valor
        if "unit_id" in campos and tipo != "machine":
            detalle.setdefault("unit", id_unidad(campos["unit_id"]))
        return event_type, tipo, ident, campos.get("resource"), ubicacion, detalle

    def _escribir(self, minuto, evento, tipo, ident, perfil, ubicacion, recurso, detalle):
        self.n_eventos += 1
        detalle = {k: _limpiar(v) for k, v in detalle.items()}
        self._escritor.writerow([
            self.replicacion, self.n_eventos, _numero(minuto), hora_del_dia(minuto),
            evento, tipo, "" if ident is None else ident, perfil or "",
            "" if ubicacion is None else _numero(ubicacion),
            "" if recurso is None else recurso,
            json.dumps(detalle, sort_keys=True, ensure_ascii=False),
        ])

    def cerrar(self) -> None:
        if not self._archivo.closed:
            self._archivo.close()

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.cerrar()