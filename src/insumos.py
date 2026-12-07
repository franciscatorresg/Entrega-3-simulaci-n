"""Agua y toallas del Markov Fitness Club (sección 2.6.3, Tabla 10).

Modela los dos puntos de abastecimiento:
    - bidón comunitario (celda 48): Z^A = 20 L
    - dispensador de toallas (celda 44): Z^T = 100 toallas
Cada punto atiende los retiros de a un usuario a la vez y en orden FIFO
(simpy.Resource de capacidad 1); cada retiro dura s_ret = 0,75 min. Si el punto
está vacío o bloqueado por una reposición, el usuario espera en el punto y esa
espera se suma a espera_agua / espera_toallas.

Reposición: los sensores revisan el nivel cada Delta^A = 35 y Delta^T = 45 min
si hay un recepcionista libre; bajo K^A = 5 L o K^T = 30 toallas se pide una
reposición periódica. Al agotarse el stock se pide una urgente. Hay como máximo
una solicitud por punto: si ya hay una periódica pendiente y el stock se agota,
se eleva a urgente sin crear otra. La tarea la hace personal.py (Pauli): el
recepcionista viaja, bloquea el punto (iniciar_reposicion), repone y lo
desbloquea dejándolo a capacidad (completar_reposicion).

El consumo de agua NO sale del bidón: el usuario toma de su propia botella
(usuario.py) y solo viene al bidón cuando la botella se vacía, para rellenarla.

API pública:
    SistemaInsumos(sistema)
    entregar_toallas_iniciales(usuario, cantidad)       # durante el registro
    rellenar_botella(usuario, litros, cancelar=None)    # proceso SimPy
    retirar_toallas(usuario, cantidad=None, cancelar=None)  # proceso SimPy
    iniciar_reposicion(punto) / completar_reposicion(punto)  # llamados por recepción
Datos para metricas.py: historial_stock, litros_entregados, toallas_entregadas, quiebres.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import simpy

try:
    from . import config
except ImportError:  # ejecución directa desde src
    import config


def registrar(log, event_type, **campos):
    """Registra un evento usando la interfaz común de RegistroLog."""
    if log is not None:
        log.registrar(event_type, **campos)

EPS = 1e-9   # tolerancia numérica para considerar un stock en cero


@dataclass
class EpisodioQuiebre:
    """Período en que un punto permanece sin stock."""
    punto: str
    t_inicio: float
    t_fin: Optional[float] = None

    @property
    def duracion(self):
        if self.t_fin is None:
            return None
        return max(0.0, self.t_fin - self.t_inicio)


class SistemaInsumos:
    """Coordina stocks, retiros de usuarios y reposición por recepción."""

    def __init__(self, sistema):
        self.sistema = sistema
        self.env = sistema.env
        self.personal = sistema.personal
        self.log = getattr(sistema, "log", None)

        self.capacidad = {"agua": float(config.CAPACIDAD_BIDON),
                          "toallas": int(config.CAPACIDAD_DISPENSADOR)}
        self.stock = {"agua": float(config.STOCK_INICIAL_AGUA),
                      "toallas": int(config.STOCK_INICIAL_TOALLAS)}
        self.tiempo_retiro = {"agua": config.TIEMPO_RETIRO_AGUA,
                              "toallas": config.TIEMPO_RETIRO_TOALLAS}
        # Retiros uno a uno y en orden FIFO en cada punto
        self.punto = {"agua": simpy.Resource(self.env, capacity=1),
                      "toallas": simpy.Resource(self.env, capacity=1)}
        self._en_reposicion = {"agua": False, "toallas": False}   # punto bloqueado
        self._evento_disponible = {"agua": self.env.event(), "toallas": self.env.event()}

        # Datos para las medidas
        self.historial_stock = {p: [(float(self.env.now), self.stock[p])] for p in self.stock}
        self.litros_entregados = 0.0       # L^A: agua que sale del bidón hacia las botellas
        self.toallas_entregadas = 0        # N^T: toallas en recepción + dispensador
        self.quiebres = {"agua": [], "toallas": []}
        self._quiebre_activo = {"agua": None, "toallas": None}
        self._reposicion_pendiente = {"agua": False, "toallas": False}

        self.env.process(self._sensor_periodico("agua", config.INTERVALO_REVISION_AGUA))
        self.env.process(self._sensor_periodico("toallas", config.INTERVALO_REVISION_TOALLAS))

    # ------------------------------------------------------------------
    # Utilidades
    # ------------------------------------------------------------------
    def _registrar(self, event_type, **campos):
        registrar(self.log, event_type, event_time=float(self.env.now), **campos)

    @staticmethod
    def _user_id(usuario):
        return getattr(usuario, "user_id", None)

    @staticmethod
    def _acumular_espera(usuario, campo, minutos):
        if usuario is not None and minutos > 0:
            setattr(usuario, campo, getattr(usuario, campo, 0.0) + float(minutos))

    def _disponible(self, punto) -> bool:
        """Hay stock y el punto no está bloqueado por una reposición."""
        return self.stock[punto] > EPS and not self._en_reposicion[punto]

    def _evento_espera(self, punto):
        """Evento (sin disparar) que avisa cuando el punto vuelve a estar disponible."""
        evento = self._evento_disponible[punto]
        if evento.triggered:
            evento = self.env.event()
            self._evento_disponible[punto] = evento
        return evento

    def _avisar_disponible(self, punto):
        evento = self._evento_disponible[punto]
        self._evento_disponible[punto] = self.env.event()
        if not evento.triggered:
            evento.succeed()

    def _cambiar_stock(self, punto, nivel):
        """Actualiza el stock S_s(t), guarda el historial y detecta el quiebre."""
        self.stock[punto] = nivel
        self.historial_stock[punto].append((float(self.env.now), nivel))
        self._registrar("stock_change", resource=punto, stock=nivel, outcome="updated")
        if nivel <= EPS:
            self._iniciar_quiebre(punto)
            self._solicitar_reposicion(punto, urgente=True)

    def _iniciar_quiebre(self, punto):
        if self._quiebre_activo[punto] is not None:
            return
        episodio = EpisodioQuiebre(punto, float(self.env.now))
        self.quiebres[punto].append(episodio)
        self._quiebre_activo[punto] = episodio
        self._registrar("stockout_start", resource=punto, stock=0, outcome="stockout")

    def _terminar_quiebre(self, punto):
        episodio = self._quiebre_activo[punto]
        if episodio is None:
            return
        episodio.t_fin = float(self.env.now)
        self._quiebre_activo[punto] = None
        self._registrar("stockout_end", resource=punto, stock=self.stock[punto],
                        duration_min=episodio.duracion, outcome="restocked")

    def _hay_recepcionista_libre(self):
        return any(w.estado == "libre" for w in self.personal.recepcionistas)

    # ------------------------------------------------------------------
    # Entrega inicial (recepción) y retiros de usuarios
    # ------------------------------------------------------------------
    def entregar_toallas_iniciales(self, usuario, cantidad=None):
        """n^T_0 toallas entregadas en el registro (no salen del dispensador)."""
        n = config.TOALLAS_INICIALES if cantidad is None else int(cantidad)
        self.toallas_entregadas += n
        self._registrar("towels_initial_delivery", user_id=self._user_id(usuario),
                        quantity=n, outcome="delivered")
        return n

    def _retirar(self, usuario, punto, cantidad_max, campo_espera, cancelar=None):
        """Proceso: retiro en un punto. Espera su turno (FIFO, uno a uno) y, si el
        punto está vacío o en reposición, espera ahí mismo. Devuelve
        (cantidad, espera); cantidad = 0 si `cancelar` ocurrió antes del retiro
        (permanencia máxima o cierre)."""
        t0 = float(self.env.now)
        with self.punto[punto].request() as turno:
            # 1. Esperar el turno en el punto
            if cancelar is None:
                yield turno
            else:
                yield self.env.any_of([turno, cancelar])
            # 2. Esperar stock y que el punto no esté bloqueado
            while turno.triggered and not self._disponible(punto):
                if cancelar is not None and cancelar.triggered:
                    break
                if self.stock[punto] <= EPS:
                    self._solicitar_reposicion(punto, urgente=True)
                espera_evento = self._evento_espera(punto)
                if cancelar is None:
                    yield espera_evento
                else:
                    yield self.env.any_of([espera_evento, cancelar])
            espera = float(self.env.now) - t0
            self._acumular_espera(usuario, campo_espera, espera)
            if not turno.triggered or not self._disponible(punto):
                return 0, espera                       # dejó de esperar sin retirar
            # 3. Retiro: hasta lo pedido, sujeto al stock disponible
            cantidad = min(cantidad_max, self.stock[punto])
            self._cambiar_stock(punto, self.stock[punto] - cantidad)
            yield self.env.timeout(self.tiempo_retiro[punto])   # s_ret = 0,75 min
        return cantidad, espera

    def rellenar_botella(self, usuario, litros, cancelar=None):
        """Proceso: rellena la botella con hasta `litros` (lo que le falta para
        llenarla), sujeto al stock del bidón. Devuelve los litros entregados."""
        litros = float(litros)
        cantidad, espera = yield from self._retirar(usuario, "agua", litros,
                                                    "espera_agua", cancelar)
        self.litros_entregados += cantidad
        self._registrar("water_pickup_end", user_id=self._user_id(usuario),
                        location=config.CELDA_AGUA, resource="water",
                        amount=round(cantidad, 4), requested=round(litros, 4),
                        wait=round(espera, 4), remaining_stock=round(self.stock["agua"], 4))
        return cantidad

    def retirar_toallas(self, usuario, cantidad=None, cancelar=None):
        """Proceso: retira hasta n^T_max = 2 toallas, sujeto al stock del
        dispensador. Devuelve cuántas obtuvo."""
        n = config.TOALLAS_MAX_RETIRO if cantidad is None else int(cantidad)
        n = min(n, config.TOALLAS_MAX_RETIRO)
        if n <= 0:
            return 0
        obtenidas, espera = yield from self._retirar(usuario, "toallas", n,
                                                     "espera_toallas", cancelar)
        obtenidas = int(obtenidas)
        self.toallas_entregadas += obtenidas
        self._registrar("towels_pickup_end", user_id=self._user_id(usuario),
                        location=config.CELDA_TOALLAS, resource="towels",
                        amount=obtenidas, wait=round(espera, 4),
                        remaining_stock=self.stock["toallas"])
        return obtenidas

    # ------------------------------------------------------------------
    # Sensores y reposiciones
    # ------------------------------------------------------------------
    def _sensor_periodico(self, punto, intervalo):
        """Revisa el nivel cada intervalo; solo si hay un recepcionista libre."""
        umbral = config.UMBRAL_AGUA if punto == "agua" else config.UMBRAL_TOALLAS
        while True:
            yield self.env.timeout(intervalo)
            if self.env.now >= config.T_CIERRE:
                return
            if self._hay_recepcionista_libre() and self.stock[punto] < umbral:
                self._solicitar_reposicion(punto, urgente=False)

    def _solicitar_reposicion(self, punto, urgente):
        """Máximo una solicitud pendiente o en ejecución por punto. Si ya existe una
        periódica y ahora es urgente, se eleva su prioridad sin crear otra."""
        if self._reposicion_pendiente[punto]:
            if urgente:
                self.personal.elevar_reposicion_a_urgente(punto)
            return False
        if self.env.now >= config.T_CIERRE:
            return False      # a las 22:00 dejan de iniciarse reposiciones
        self._reposicion_pendiente[punto] = True
        self._registrar("restock_request", resource=punto,
                        priority="urgent" if urgente else "periodic",
                        outcome="requested", stock=self.stock[punto])
        self.env.process(self._enviar_solicitud_reposicion(punto, urgente))
        return True

    def _enviar_solicitud_reposicion(self, punto, urgente):
        try:
            yield self.env.process(self.personal.solicitar_reposicion(punto, urgente=urgente))
        finally:
            # terminó (o el cierre la canceló): el punto puede pedir otra
            self._reposicion_pendiente[punto] = False

    def iniciar_reposicion(self, punto):
        """El recepcionista llegó al punto: lo bloquea mientras repone."""
        self._en_reposicion[punto] = True

    def completar_reposicion(self, punto):
        """El recepcionista terminó: el punto queda a capacidad y se desbloquea."""
        cantidad_repuesta = self.capacidad[punto] - self.stock[punto]
        self._en_reposicion[punto] = False
        self._cambiar_stock(punto, self.capacidad[punto])
        self._terminar_quiebre(punto)
        self._reposicion_pendiente[punto] = False
        self._registrar("restock_complete", resource=punto, quantity=cantidad_repuesta,
                        stock=self.stock[punto], outcome="completed")
        self._avisar_disponible(punto)        # despierta (en orden FIFO) a quienes esperan
