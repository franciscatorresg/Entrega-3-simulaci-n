"""Gestión de máquinas, colas FIFO y fallas del Markov Fitness Club.

Los parámetros del modelo se importan desde config.py. La reparación es
solicitada al subsistema de personal/técnicos; este módulo solo registra la
falla y cambia el estado de la unidad cuando recibe la confirmación.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Optional

import simpy

try:
    from . import config
except ImportError:  # compatibilidad con ejecución directa desde src/
    import config


def registrar(log, event_type, **campos):
    """Adapta el registro de eventos a RegistroLog.registrar()."""
    if log is not None:
        log.registrar(event_type, **campos)


@dataclass(eq=False)
class UnidadMaquina:
    unit_id: str
    tipo: str
    celda: int
    estado: str = "libre"  # libre | ocupada | fuera_servicio
    usuario_actual: Any = None
    cola: list = field(default_factory=list)
    historial_estado: list = field(default_factory=list)
    tiempo_efectivo: float = 0.0

    def cambiar_estado(self, ahora: float, nuevo_estado: str) -> None:
        if nuevo_estado not in {"libre", "ocupada", "fuera_servicio"}:
            raise ValueError(f"Estado de máquina no válido: {nuevo_estado!r}")
        if self.estado != nuevo_estado:
            self.estado = nuevo_estado
            self.historial_estado.append((float(ahora), nuevo_estado))


@dataclass(eq=False)
class SolicitudMaquina:
    """Solicitud cancelable mientras el usuario espera una máquina."""
    usuario: Any
    tipo: str
    t_llegada: float
    celda_origen: Optional[int]
    evento_asignacion: Any
    on_reasignacion: Optional[Callable] = None
    unidad: Optional[UnidadMaquina] = None
    cancelada: bool = False
    concedida: bool = False


@dataclass
class RegistroFalla:
    tipo: str
    unit_id: str
    t_falla: float
    t_ini_rep: Optional[float] = None
    t_fin_rep: Optional[float] = None


class SistemaMaquinas:
    def __init__(
        self, env, rng, geometria=None, muestreo=None, tecnicos=None, log=None,
        celdas_por_tipo=None, prob_falla=None, tiempo_cierre=None,
    ):
        self.env = env
        self.rng = rng
        self.geometria = geometria
        self.muestreo = muestreo
        self.tecnicos = tecnicos
        self.log = log
        self.tiempo_cierre = config.T_CIERRE if tiempo_cierre is None else tiempo_cierre
        mapa = config.CELDAS_POR_TIPO if celdas_por_tipo is None else celdas_por_tipo
        self.prob_falla = dict(config.PROB_FALLA if prob_falla is None else prob_falla)
        self.unidades: list[UnidadMaquina] = []
        self.historial_cola: dict[str, list[tuple[float, int]]] = {}
        self.fallas: list[RegistroFalla] = []
        self._falla_activa: dict[str, RegistroFalla] = {}
        self._eventos_reparacion: dict[str, Any] = {}

        # El orden en config.CELDAS_POR_TIPO determina la numeración -01, -02...
        for tipo, celdas in mapa.items():
            self.historial_cola[tipo] = [(float(env.now), 0)]
            for numero, celda in enumerate(celdas, start=1):
                unit_id = f"{tipo}-{numero:02d}"
                unidad = UnidadMaquina(unit_id=unit_id, tipo=tipo, celda=celda)
                unidad.historial_estado.append((float(env.now), "libre"))
                self.unidades.append(unidad)

    def unidades_tipo(self, tipo: str) -> list[UnidadMaquina]:
        if tipo not in self.historial_cola:
            raise ValueError(f"Tipo de máquina desconocido: {tipo!r}")
        return [u for u in self.unidades if u.tipo == tipo]

    def _distancia(self, origen: Optional[int], destino: int) -> float:
        if origen is None:
            return 0.0
        if self.geometria is None:
            raise RuntimeError("SistemaMaquinas requiere la geometría oficial para asignar unidades.")
        fn = getattr(self.geometria, "distancia", None)
        if callable(fn):
            return float(fn(origen, destino))
        fn = getattr(self.geometria, "tiempo_desplazamiento", None)
        if callable(fn):
            return float(fn(origen, destino, 1.0))
        raise AttributeError("geometria debe implementar distancia(a, b).")

    @staticmethod
    def _carga(unidad: UnidadMaquina) -> int:
        return len([s for s in unidad.cola if not s.cancelada]) + (1 if unidad.estado == "ocupada" else 0)

    def _registrar_cola(self, tipo: str) -> None:
        cantidad = sum(len([s for s in u.cola if not s.cancelada]) for u in self.unidades_tipo(tipo))
        self.historial_cola[tipo].append((float(self.env.now), cantidad))

    def elegir_unidad(self, tipo: str, celda_origen: Optional[int] = None):
        disponibles = [u for u in self.unidades_tipo(tipo) if u.estado != "fuera_servicio"]
        libres = [u for u in disponibles if u.estado == "libre" and not u.cola]
        if libres:
            return min(libres, key=lambda u: (self._distancia(celda_origen, u.celda), u.unit_id))
        if disponibles:
            return min(disponibles, key=lambda u: (self._carga(u), self._distancia(celda_origen, u.celda), u.unit_id))
        return None

    def crear_solicitud(self, usuario, tipo, celda_origen=None, on_reasignacion=None,
                        unidad=None):
        """Pide una unidad del tipo. Si se indica `unidad` (la que el usuario eligió
        y a la que ya caminó), se usa esa: la toma si está libre o entra a su cola."""
        self.unidades_tipo(tipo)  # valida tipo
        solicitud = SolicitudMaquina(
            usuario=usuario, tipo=tipo, t_llegada=float(self.env.now),
            celda_origen=celda_origen, evento_asignacion=self.env.event(),
            on_reasignacion=on_reasignacion,
        )
        if unidad is None or unidad.estado == "fuera_servicio":
            unidad = self.elegir_unidad(tipo, celda_origen)
        if unidad is None:
            solicitud.cancelada = True
            solicitud.evento_asignacion.succeed((None, 0.0, "sin_unidad_operativa"))
            return solicitud
        solicitud.unidad = unidad
        if unidad.estado == "libre" and not unidad.cola:
            self._asignar(unidad, solicitud)
        else:
            unidad.cola.append(solicitud)
            self._registrar_cola(tipo)
            registrar(self.log, "machine_queue_enter", event_time=self.env.now,
                      resource=tipo, unit_id=unidad.unit_id,
                      user_id=self._user_id(usuario), outcome="waiting",
                      destination=unidad.celda, queue_length=self._cola_total(tipo))
        return solicitud

    def solicitar(self, usuario, tipo, celda_origen=None):
        solicitud = self.crear_solicitud(usuario, tipo, celda_origen)
        unidad, espera, *_ = yield solicitud.evento_asignacion
        return unidad, espera

    def cancelar_solicitud(self, solicitud, motivo="cancelada_por_usuario"):
        if solicitud.concedida or solicitud.cancelada:
            return False
        solicitud.cancelada = True
        unidad = solicitud.unidad
        if unidad is not None:
            try:
                unidad.cola.remove(solicitud)
            except ValueError:
                pass
            self._registrar_cola(solicitud.tipo)
        if not solicitud.evento_asignacion.triggered:
            solicitud.evento_asignacion.succeed((None, self.env.now - solicitud.t_llegada, motivo))
        registrar(self.log, "machine_request_cancelled", event_time=self.env.now,
                  resource=solicitud.tipo, unit_id=unidad.unit_id if unidad else None,
                  user_id=self._user_id(solicitud.usuario), outcome=motivo)
        if unidad is not None and unidad.estado == "libre":
            self._conceder_siguiente(unidad)
        return True

    def finalizar_uso(self, unidad, usuario, uso_efectivo):
        """Libera la máquina y evalúa falla tras un uso efectivo.

        uso_efectivo es el número de minutos de ejercicio/cardio; no incluye
        desplazamiento ni espera por entrenador.
        """
        if unidad.estado != "ocupada" or unidad.usuario_actual is not usuario:
            raise RuntimeError(f"{unidad.unit_id} no está ocupada por el usuario indicado.")
        minutos = float(uso_efectivo)
        if minutos < 0:
            raise ValueError("uso_efectivo no puede ser negativo.")
        unidad.tiempo_efectivo += minutos
        unidad.usuario_actual = None
        falla = minutos > 0 and self.rng.random() < self.prob_falla[unidad.tipo]
        if falla:
            unidad.cambiar_estado(self.env.now, "fuera_servicio")
            registro = RegistroFalla(unidad.tipo, unidad.unit_id, float(self.env.now))
            self.fallas.append(registro)
            self._falla_activa[unidad.unit_id] = registro
            registrar(self.log, "machine_failure", event_time=self.env.now,
                      resource=unidad.tipo, unit_id=unidad.unit_id,
                      user_id=self._user_id(usuario), outcome="failed",
                      destination=unidad.celda)
            self._reasignar_cola_por_falla(unidad)
            if self.tecnicos is not None:
                self.tecnicos.solicitar_reparacion(unidad)
            return "fallo"
        unidad.cambiar_estado(self.env.now, "libre")
        self._conceder_siguiente(unidad)
        return "ok"

    def registrar_inicio_reparacion(self, unidad):
        registro = self._falla_activa.get(unidad.unit_id)
        if registro is not None and registro.t_ini_rep is None:
            registro.t_ini_rep = float(self.env.now)

    def _asignar(self, unidad, solicitud):
        if solicitud.cancelada:
            return
        unidad.usuario_actual = solicitud.usuario
        unidad.cambiar_estado(self.env.now, "ocupada")
        solicitud.unidad = unidad
        solicitud.concedida = True
        if not solicitud.evento_asignacion.triggered:
            solicitud.evento_asignacion.succeed((unidad, self.env.now - solicitud.t_llegada, "concedida"))
        registrar(self.log, "machine_assigned", event_time=self.env.now,
                  resource=unidad.tipo, unit_id=unidad.unit_id,
                  user_id=self._user_id(solicitud.usuario), outcome="granted",
                  wait_min=self.env.now - solicitud.t_llegada,
                  destination=unidad.celda)

    def _conceder_siguiente(self, unidad):
        while unidad.cola and unidad.estado == "libre":
            solicitud = unidad.cola.pop(0)
            self._registrar_cola(unidad.tipo)
            if not solicitud.cancelada:
                self._asignar(unidad, solicitud)
                break

    def _reasignar_cola_por_falla(self, averiada):
        pendientes = [s for s in averiada.cola if not s.cancelada and not s.concedida]
        averiada.cola.clear()
        self._registrar_cola(averiada.tipo)
        # FIFO global de la cola afectada. Para cada usuario: menor carga,
        # luego menor distancia desde la unidad averiada y menor celda.
        for solicitud in pendientes:
            destinos = [u for u in self.unidades_tipo(averiada.tipo)
                        if u is not averiada and u.estado != "fuera_servicio"]
            if not destinos:
                solicitud.unidad = None
                if not solicitud.evento_asignacion.triggered:
                    solicitud.evento_asignacion.succeed((None, self.env.now - solicitud.t_llegada,
                                                         "sin_unidad_operativa"))
                continue
            destino = min(destinos, key=lambda u: (
                len([s for s in u.cola if not s.cancelada]),
                self._distancia(averiada.celda, u.celda),
                u.unit_id
            ))
            solicitud.unidad = None
            solicitud.celda_origen = averiada.celda

            # Notificar al usuario que debe desplazarse a otra máquina.
            # No reservar la máquina ni incorporarlo todavía a su cola.
            if not solicitud.evento_asignacion.triggered:
                solicitud.evento_asignacion.succeed((
                    destino,
                    self.env.now - solicitud.t_llegada,
                    "reasignada"
                ))
            registrar(self.log, "machine_queue_reassigned", event_time=self.env.now,
                      resource=averiada.tipo, unit_id=averiada.unit_id,
                      user_id=self._user_id(solicitud.usuario), outcome="reassigned",
                      destination=destino.celda, wait_min=self.env.now - solicitud.t_llegada,
                      queued_users=self._cola_total(averiada.tipo),
                      reassignment_unit=destino.unit_id)
            if solicitud.on_reasignacion is not None:
                solicitud.on_reasignacion(solicitud, averiada, destino)

    def reparar(self, unidad):
        """Confirma fin de reparación; habilita solo si aún no cerró la jornada."""
        if unidad.estado != "fuera_servicio":
            raise RuntimeError(f"{unidad.unit_id} no está fuera de servicio.")
        registro = self._falla_activa.pop(unidad.unit_id, None)
        if registro is not None:
            registro.t_fin_rep = float(self.env.now)
        registrar(self.log, "machine_repaired", event_time=self.env.now,
                  resource=unidad.tipo, unit_id=unidad.unit_id,
                  outcome="available" if self.env.now < self.tiempo_cierre else "available_next_day",
                  destination=unidad.celda)
        if self.env.now < self.tiempo_cierre:
            unidad.cambiar_estado(self.env.now, "libre")
            self._conceder_siguiente(unidad)
            evento = self._eventos_reparacion.pop(unidad.tipo, None)
            if evento is not None and not evento.triggered:
                evento.succeed(unidad)

    def evento_reparacion(self, tipo):
        """Evento SimPy que se dispara cuando alguna unidad de `tipo` vuelve a servicio."""
        evento = self._eventos_reparacion.get(tipo)
        if evento is None or evento.triggered:
            evento = self.env.event()
            self._eventos_reparacion[tipo] = evento
        return evento

    def _cola_total(self, tipo):
        return sum(len([s for s in u.cola if not s.cancelada]) for u in self.unidades_tipo(tipo))

    @staticmethod
    def _user_id(usuario):
        return getattr(usuario, "user_id", getattr(usuario, "id", None))
