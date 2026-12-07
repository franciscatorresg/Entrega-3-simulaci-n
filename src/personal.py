"""Personal de Markov Fitness Club: recepción, entrenadores y técnicos.

Los tiempos aleatorios y la geometría se inyectan desde los módulos comunes.
El reloj está expresado en minutos desde las 07:00.

API pública utilizada por los demás subsistemas:
    SistemaPersonal(...)
    conectar_maquinas(sistema_maquinas)
    registrar(usuario)                         # proceso SimPy
    solicitar_entrenador(usuario, unidad, ...) # proceso SimPy
    finalizar_asistencia(trabajador, usuario)
    solicitar_reparacion(unidad)
    registrar_usuario_en_sistema()
    registrar_salida_usuario()
    iniciar_cierre(evento_cierre=None)

Compatibilidad con runner.py: el constructor conserva el orden posicional
(env, rng, geometria, muestreo) y acepta los parámetros nombrados que entrega
runner. La instancia de insumos se inyecta después de construir SistemaInsumos.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Optional
import inspect
import heapq

import simpy

try:
    from . import config
    from .interfaces import registrar_evento as registrar
except ImportError:  # permite ejecutar pruebas desde src/
    import config
    from interfaces import registrar_evento as registrar


# Las celdas se importan desde la fuente única de constantes del proyecto.
CELDA_RECEPCION = config.CELDA_RECEPCION
CELDA_ENTRENADORES = config.CELDA_ENTRENADORES
CELDA_AGUA = config.CELDA_AGUA
CELDA_TOALLAS = config.CELDA_TOALLAS
CELDA_SALIDA = config.CELDA_SALIDA
CELDA_SALON = config.CELDA_SALON
CELDA_INICIO_ENTRENAMIENTO = config.CELDA_INICIO_ENTRENAMIENTO
RUTA_SALIDA_SALA = (CELDA_INICIO_ENTRENAMIENTO, CELDA_SALON, CELDA_SALIDA)


@dataclass(eq=False)
class Trabajador:
    worker_id: str
    grupo: str
    celda: int
    velocidad: float
    estado: str = "libre"  # libre | ocupado | saliendo | fuera
    historial_estado: list = field(default_factory=list)
    t_salida: Optional[float] = None
    usuario_actual: Any = None

    @property
    def hora_salida(self) -> Optional[float]:
        """Alias legado; el contrato común utiliza t_salida."""
        return self.t_salida

    @hora_salida.setter
    def hora_salida(self, valor: Optional[float]) -> None:
        self.t_salida = valor

    def cambiar_estado(self, ahora: float, nuevo: str) -> None:
        if self.estado != nuevo:
            self.estado = nuevo
            self.historial_estado.append((float(ahora), nuevo))


class SistemaPersonal:
    """Administra recepción, entrenadores y técnicos con procesos SimPy."""

    def __init__(
        self,
        env,
        rng,
        geometria,
        muestreo,
        insumos=None,
        log=None,
        jornada=None,
        sistema_maquinas=None,
        n_recepcionistas=None,
        n_entrenadores=None,
        n_tecnicos=None,
        tiempo_cierre=None,
        limite_admision=None,
    ):
        self.env = env
        self.rng = rng
        self.geometria = geometria
        self.muestreo = muestreo
        self.insumos = insumos
        self.log = log
        self.jornada = jornada
        self.sistema_maquinas = sistema_maquinas

        self.tiempo_cierre = float(config.T_CIERRE if tiempo_cierre is None else tiempo_cierre)
        self.limite_admision = float(
            config.T_ULTIMA_ADMISION if limite_admision is None else limite_admision
        )
        if self.limite_admision > self.tiempo_cierre:
            raise ValueError("limite_admision no puede ser posterior a tiempo_cierre.")

        dotacion = getattr(config, "DOTACION", {"R": 2, "PT": 2, "M": 1})
        n_recepcionistas = dotacion["R"] if n_recepcionistas is None else n_recepcionistas
        n_entrenadores = dotacion["PT"] if n_entrenadores is None else n_entrenadores
        n_tecnicos = dotacion["M"] if n_tecnicos is None else n_tecnicos

        self._secuencia = 0
        self.cerrado = False
        self.asistencias_pendientes = 0
        self.asistencias_activas = 0
        self.reparaciones_pendientes = 0   # en cola o en ejecución (para el cierre)
        self.usuarios_en_sistema = 0
        self.esperas_entrenador = []
        self._cierre_iniciado = env.event()
        self._todos_usuarios_fuera = env.event()  # fallback si no se inyecta Jornada
        self._entrenadores_fuera = env.event()
        self._tecnicos_fuera = env.event()
        self._recepcionistas_fuera = env.event()
        self._evento_asistencias = env.event()
        self._evento_usuarios = env.event()
        self._evento_tecnicos = env.event()
        self._evento_recepcion = env.event()
        self._cierre_enlace_iniciado = False
        self._proceso_cierre = None

        # Una sola cola de recepción con prioridad global y FIFO dentro de cada
        # prioridad: urgente (0), registro (1), periódica (2).
        self._cola_recepcion = simpy.PriorityStore(env)
        self.cola_entrenadores = simpy.Store(env)
        self.cola_reparaciones = simpy.Store(env)

        self.recepcionistas = [
            self._crear_trabajador("R", i, CELDA_RECEPCION, "velocidad_recepcionista")
            for i in range(1, int(n_recepcionistas) + 1)
        ]
        self.entrenadores = [
            self._crear_trabajador("PT", i, CELDA_ENTRENADORES, "velocidad_entrenador")
            for i in range(1, int(n_entrenadores) + 1)
        ]
        self.tecnicos = [
            self._crear_trabajador("M", i, CELDA_RECEPCION, "velocidad_tecnico")
            for i in range(1, int(n_tecnicos) + 1)
        ]

        for trabajador in self.recepcionistas:
            env.process(self._proceso_recepcionista(trabajador))
        for trabajador in self.entrenadores:
            env.process(self._proceso_entrenador(trabajador))
        for trabajador in self.tecnicos:
            env.process(self._proceso_tecnico(trabajador))

        # Se enlaza una sola vez al evento de cierre de Jornada.
        self.iniciar_cierre()

    def _crear_trabajador(self, prefijo, i, celda, metodo):
        fn = getattr(self.muestreo, metodo, None)
        if not callable(fn):
            raise AttributeError(f"muestreo debe exponer {metodo}(rng).")
        velocidad = float(fn(self.rng))
        if velocidad <= 0:
            raise ValueError(f"La velocidad de {prefijo}-{i:02d} debe ser positiva.")
        trabajador = Trabajador(f"{prefijo}-{i:02d}", prefijo, celda, velocidad)
        trabajador.historial_estado.append((float(self.env.now), "libre"))
        return trabajador

    @property
    def trabajadores(self):
        """Lista plana de los cinco trabajadores para métricas e integración."""
        return self.recepcionistas + self.entrenadores + self.tecnicos

    def conectar_maquinas(self, sistema_maquinas):
        """Conecta el sistema de máquinas sin introducir importaciones cíclicas."""
        self.sistema_maquinas = sistema_maquinas
        sistema_maquinas.tecnicos = self

    def _registrar(self, event_type, **campos):
        registrar(self.log, event_type, event_time=float(self.env.now), **campos)

    def _viajar(self, trabajador, destino):
        if trabajador.celda == destino:
            return
        fn = getattr(self.geometria, "tiempo_desplazamiento", None)
        if not callable(fn):
            raise AttributeError(
                "geometria debe exponer tiempo_desplazamiento(origen, destino, velocidad)."
            )
        origen = trabajador.celda
        duracion = float(fn(origen, destino, trabajador.velocidad))
        if duracion < 0:
            raise ValueError("El tiempo de desplazamiento no puede ser negativo.")
        if duracion:
            yield self.env.timeout(duracion)
        trabajador.celda = destino
        self._registrar(
            "worker_travel",
            resource=trabajador.grupo,
            worker_id=trabajador.worker_id,
            outcome="completed",
            origin=origen,
            destination=destino,
            duration_min=duracion,
        )

    def _nuevo_id(self):
        self._secuencia += 1
        return self._secuencia

    @staticmethod
    def _user_id(usuario):
        if usuario is None:
            return None
        if isinstance(usuario, dict):
            return usuario.get("user_id", usuario.get("id"))
        return getattr(usuario, "user_id", getattr(usuario, "id", None))

    @staticmethod
    def _acumular_espera(usuario, campo, minutos):
        if usuario is None:
            return
        if isinstance(usuario, dict):
            usuario[campo] = float(usuario.get(campo, 0.0) or 0.0) + float(minutos)
        elif hasattr(usuario, campo):
            valor = getattr(usuario, campo, 0.0)
            setattr(usuario, campo, float(valor or 0.0) + float(minutos))

    def _notificar_evento(self, nombre):
        evento = getattr(self, nombre)
        if evento.triggered:
            setattr(self, nombre, self.env.event())
            evento = getattr(self, nombre)
        evento.succeed()

    # ------------------------------------------------------------------
    # Recepción
    # ------------------------------------------------------------------
    def registrar(self, usuario):
        """Proceso SimPy; retorna (espera_cola, duracion, trabajador)."""
        if self.cerrado or self.env.now >= self.tiempo_cierre:
            return None, 0.0, "cerrado"

        solicitud = {
            "tipo": "registro",
            "usuario": usuario,
            "t0": float(self.env.now),
            "fin": self.env.event(),
            "seq": self._nuevo_id(),
        }
        yield self._cola_recepcion.put((1, solicitud["seq"], solicitud))
        return (yield solicitud["fin"])

    def solicitar_reposicion(self, punto, urgente=False):
        """Encola una reposición y devuelve su resultado al terminar o cancelarse."""
        if punto not in ("agua", "toallas"):
            raise ValueError("punto debe ser 'agua' o 'toallas'.")
        evento = self.env.event()
        if self.cerrado or self.env.now >= self.tiempo_cierre:
            evento.succeed((0.0, None, "cerrado"))
            return (yield evento)
        solicitud = {
            "tipo": "reposicion",
            "punto": punto,
            "urgente": bool(urgente),
            "t0": float(self.env.now),
            "fin": evento,
            "seq": self._nuevo_id(),
        }
        prioridad = 0 if urgente else 2
        yield self._cola_recepcion.put((prioridad, solicitud["seq"], solicitud))
        return (yield evento)

    def elevar_reposicion_a_urgente(self, punto):
        """Eleva una reposición periódica pendiente a urgente sin duplicarla."""
        items = self._cola_recepcion.items
        for i, (prioridad, seq, solicitud) in enumerate(items):
            if (
                solicitud.get("tipo") == "reposicion"
                and solicitud.get("punto") == punto
                and prioridad != 0
            ):
                solicitud["urgente"] = True
                items[i] = (0, seq, solicitud)
                heapq.heapify(items)
                self._registrar("restock_escalated", resource=punto, outcome="urgent")
                return True
        return False

    def _resolver_solicitud_recepcion(self, solicitud, resultado):
        evento = solicitud.get("fin")
        if evento is not None and not evento.triggered:
            evento.succeed(resultado)

    def _cancelar_recepcion_pendiente(self):
        # Las tareas ya iniciadas se completan; solo se cancelan las que siguen
        # esperando en la cola al comenzar el cierre.
        pendientes = list(self._cola_recepcion.items)
        self._cola_recepcion.items.clear()
        for _, _, solicitud in pendientes:
            espera = max(0.0, self.env.now - solicitud["t0"])
            motivo = "cerrado"
            if solicitud["tipo"] == "registro":
                self._resolver_solicitud_recepcion(solicitud, (None, espera, motivo))
            else:
                self._resolver_solicitud_recepcion(solicitud, (espera, None, motivo))

    def _proceso_recepcionista(self, trabajador):
        while True:
            prioridad, seq, solicitud = yield self._cola_recepcion.get()
            # Si la solicitud ya fue retirada/cancelada por el cierre, se omite.
            if solicitud.get("cancelada"):
                continue
            if self.cerrado:
                espera = max(0.0, self.env.now - solicitud["t0"])
                resultado = (None, espera, "cerrado") if solicitud["tipo"] == "registro" else (espera, None, "cerrado")
                self._resolver_solicitud_recepcion(solicitud, resultado)
                continue

            trabajador.cambiar_estado(self.env.now, "ocupado")
            trabajador.usuario_actual = solicitud.get("usuario")
            try:
                if solicitud["tipo"] == "registro":
                    yield from self._ejecutar_registro(trabajador, solicitud)
                else:
                    yield from self._ejecutar_reposicion(trabajador, solicitud)
            finally:
                trabajador.usuario_actual = None
                trabajador.cambiar_estado(self.env.now, "libre")
                self._notificar_evento("_evento_recepcion")

    def _esperar_si_evento_o_generador(self, resultado):
        """Permite que insumos entregue una función síncrona, generador o Event."""
        if inspect.isgenerator(resultado):
            return (yield self.env.process(resultado))
        if isinstance(resultado, simpy.events.Event):
            return (yield resultado)
        return resultado

    def _ejecutar_registro(self, trabajador, solicitud):
        usuario = solicitud["usuario"]
        duracion = float(
            self.muestreo.duracion_registro(getattr(usuario, "perfil", None), self.rng)
        )
        if duracion < 0:
            raise ValueError("La duración del registro no puede ser negativa.")
        self._registrar(
            "registration_start",
            resource="recepcion",
            worker_id=trabajador.worker_id,
            user_id=self._user_id(usuario),
            outcome="started",
            wait_min=self.env.now - solicitud["t0"],
        )
        yield self.env.timeout(duracion)

        # La entrega inicial forma parte del registro. El contrato de insumos
        # permite implementar esta operación como generador, Event o función.
        if self.insumos is not None:
            entregar = getattr(self.insumos, "entregar_toallas_iniciales", None)
            if callable(entregar):
                resultado = entregar(usuario, 2)
                yield from self._esperar_si_evento_o_generador(resultado)

        espera = max(0.0, self.env.now - solicitud["t0"] - duracion)
        self._acumular_espera(usuario, "espera_recepcion", espera)
        self._resolver_solicitud_recepcion(solicitud, (espera, duracion, trabajador))
        self._registrar(
            "registration_end",
            resource="recepcion",
            worker_id=trabajador.worker_id,
            user_id=self._user_id(usuario),
            outcome="completed",
            duration_min=duracion,
        )

    def _ejecutar_reposicion(self, trabajador, solicitud):
        punto = solicitud["punto"]
        destino = CELDA_AGUA if punto == "agua" else CELDA_TOALLAS
        # Una reposición que ya comenzó se completa aunque cruce las 22:00.
        yield from self._viajar(trabajador, destino)
        if self.insumos is not None and hasattr(self.insumos, "iniciar_reposicion"):
            self.insumos.iniciar_reposicion(punto)  # bloquea el punto mientras repone
        duracion = float(self.muestreo.duracion_reposicion(punto, self.rng))
        if duracion < 0:
            raise ValueError("La duración de reposición no puede ser negativa.")
        yield self.env.timeout(duracion)
        if self.insumos is not None:
            fn = getattr(self.insumos, "completar_reposicion", None)
            if callable(fn):
                fn(punto)
        self._registrar(
            "restock_end",
            resource=punto,
            worker_id=trabajador.worker_id,
            outcome="completed",
            duration_min=duracion,
            destination=destino,
        )
        yield from self._viajar(trabajador, CELDA_RECEPCION)
        espera = max(0.0, self.env.now - solicitud["t0"])
        self._resolver_solicitud_recepcion(solicitud, (espera, trabajador))

    # ------------------------------------------------------------------
    # Entrenadores
    # ------------------------------------------------------------------
    def solicitar_entrenador(self, usuario, unidad, cancelacion=None):
        """Espera un entrenador; retorna (trabajador, espera) o motivo de rechazo."""
        if self.cerrado or self.env.now >= self.tiempo_cierre:
            return None, 0.0, "cerrado"

        solicitud = {
            "usuario": usuario,
            "unidad": unidad,
            "t0": float(self.env.now),
            "asignado": self.env.event(),
            "cancelacion": cancelacion,
            "seq": self._nuevo_id(),
            "cancelada": False,
        }
        self.asistencias_pendientes += 1
        yield self.cola_entrenadores.put(solicitud)

        if cancelacion is None:
            trabajador = yield solicitud["asignado"]
        else:
            resultado = yield self.env.any_of([solicitud["asignado"], cancelacion])
            if solicitud["asignado"] not in resultado:
                solicitud["cancelada"] = True
                self.asistencias_pendientes = max(0, self.asistencias_pendientes - 1)
                self._notificar_evento("_evento_asistencias")
                self._registrar(
                    "trainer_request_cancelled",
                    resource="entrenadores",
                    user_id=self._user_id(usuario),
                    outcome="cancelled",
                )
                return None, self.env.now - solicitud["t0"], "cancelada"
            trabajador = resultado[solicitud["asignado"]]

        if trabajador is None:
            return None, self.env.now - solicitud["t0"], "cerrado"
        espera = self.env.now - solicitud["t0"]
        self.esperas_entrenador.append(float(espera))
        self._acumular_espera(usuario, "espera_asistencia", espera)
        return trabajador, espera

    def solicitar(self, usuario, unidad, cancelacion=None):
        """Alias compatible con la interfaz de solicitud usada por Fran."""
        return (yield self.env.process(self.solicitar_entrenador(usuario, unidad, cancelacion)))

    def finalizar_asistencia(self, trabajador, usuario=None):
        """Libera al entrenador cuando termina el ejercicio acompañado."""
        if trabajador not in self.entrenadores or trabajador.estado != "ocupado":
            raise RuntimeError("El entrenador indicado no tiene una asistencia activa.")
        usuario_log = usuario if usuario is not None else trabajador.usuario_actual
        trabajador.usuario_actual = None
        trabajador.cambiar_estado(self.env.now, "libre")
        self.asistencias_activas = max(0, self.asistencias_activas - 1)
        self._registrar(
            "trainer_service_end",
            resource="entrenadores",
            worker_id=trabajador.worker_id,
            user_id=self._user_id(usuario_log),
            outcome="completed",
        )
        evento = getattr(trabajador, "_evento_liberacion", None)
        if evento is not None and not evento.triggered:
            evento.succeed()
        self._notificar_evento("_evento_asistencias")

    def _cancelar_entrenadores_pendientes(self):
        pendientes = list(self.cola_entrenadores.items)
        self.cola_entrenadores.items.clear()
        for solicitud in pendientes:
            if solicitud.get("cancelada"):
                continue
            solicitud["cancelada"] = True
            self.asistencias_pendientes = max(0, self.asistencias_pendientes - 1)
            if not solicitud["asignado"].triggered:
                solicitud["asignado"].succeed(None)
            self._registrar(
                "trainer_request_cancelled",
                resource="entrenadores",
                user_id=self._user_id(solicitud["usuario"]),
                outcome="closing",
            )
        self._notificar_evento("_evento_asistencias")

    def _proceso_entrenador(self, trabajador):
        while True:
            solicitud = yield self.cola_entrenadores.get()
            if solicitud.get("cancelada"):
                continue
            if self.cerrado or self.env.now >= self.tiempo_cierre:
                solicitud["cancelada"] = True
                self.asistencias_pendientes = max(0, self.asistencias_pendientes - 1)
                if not solicitud["asignado"].triggered:
                    solicitud["asignado"].succeed(None)
                self._notificar_evento("_evento_asistencias")
                continue

            trabajador.cambiar_estado(self.env.now, "ocupado")
            trabajador.usuario_actual = solicitud["usuario"]
            yield from self._viajar(trabajador, solicitud["unidad"].celda)
            if solicitud.get("cancelada"):
                # El usuario dejó de esperar mientras el entrenador caminaba.
                trabajador.usuario_actual = None
                trabajador.cambiar_estado(self.env.now, "libre")
                self._notificar_evento("_evento_asistencias")
                continue
            self.asistencias_pendientes = max(0, self.asistencias_pendientes - 1)
            self.asistencias_activas += 1
            trabajador._evento_liberacion = self.env.event()
            if not solicitud["asignado"].triggered:
                solicitud["asignado"].succeed(trabajador)
            self._notificar_evento("_evento_asistencias")
            self._registrar(
                "trainer_service_start",
                resource="entrenadores",
                worker_id=trabajador.worker_id,
                user_id=self._user_id(solicitud["usuario"]),
                outcome="started",
                destination=solicitud["unidad"].celda,
                wait_min=self.env.now - solicitud["t0"],
            )
            yield trabajador._evento_liberacion

    def _esperar_entrenadores_disponibles_para_salida(self):
        while self.asistencias_pendientes > 0 or self.asistencias_activas > 0:
            evento = self._evento_asistencias

            if evento.triggered:
                evento = self.env.event()
                self._evento_asistencias = evento

            yield evento

    # ------------------------------------------------------------------
    # Técnicos y reparaciones
    # ------------------------------------------------------------------
    def solicitar_reparacion(self, unidad):
        """Encola una reparación. Máquinas conserva la responsabilidad de la falla."""
        solicitud = {"unidad": unidad, "t0": float(self.env.now), "seq": self._nuevo_id()}
        self.reparaciones_pendientes += 1
        self._registrar(
            "repair_queued",
            resource=unidad.tipo,
            unit_id=unidad.unit_id,
            outcome="waiting",
            destination=unidad.celda,
        )
        evento = self.cola_reparaciones.put(solicitud)
        self._notificar_evento("_evento_tecnicos")
        return evento

    def _proceso_tecnico(self, trabajador):
        while True:
            solicitud = yield self.cola_reparaciones.get()
            unidad = solicitud["unidad"]
            trabajador.cambiar_estado(self.env.now, "ocupado")
            trabajador.usuario_actual = unidad
            inicio_viaje = float(self.env.now)
            yield from self._viajar(trabajador, unidad.celda)

            # Registrar el momento exacto en que comienza la reparación.
            if self.sistema_maquinas is not None:
                self.sistema_maquinas.registrar_inicio_reparacion(unidad)

            inicio = float(self.env.now)
            tiempo_viaje = inicio - inicio_viaje
            self._registrar(
                "repair_start",
                resource=unidad.tipo,
                unit_id=unidad.unit_id,
                worker_id=trabajador.worker_id,
                outcome="started",
                destination=unidad.celda,
                wait_min=inicio - solicitud["t0"],
                travel_time=tiempo_viaje,
            )
            duracion = float(self.muestreo.duracion_reparacion(unidad.tipo, self.rng))
            if duracion < 0:
                raise ValueError("La duración de reparación no puede ser negativa.")
            yield self.env.timeout(duracion)
            self._registrar(
                "repair_end",
                resource=unidad.tipo,
                unit_id=unidad.unit_id,
                worker_id=trabajador.worker_id,
                outcome="completed",
                duration_min=duracion,
                destination=unidad.celda,
            )
            if self.sistema_maquinas is not None:
                self.sistema_maquinas.reparar(unidad)

            # Si hay más reparaciones, el técnico permanece en el circuito.
            if not self.cola_reparaciones.items:
                yield from self._viajar(trabajador, CELDA_RECEPCION)
            trabajador.usuario_actual = None
            trabajador.cambiar_estado(self.env.now, "libre")
            self.reparaciones_pendientes -= 1
            self._notificar_evento("_evento_tecnicos")

    # ------------------------------------------------------------------
    # Seguimiento de usuarios y cierre
    # ------------------------------------------------------------------
    def registrar_usuario_en_sistema(self):
        self.usuarios_en_sistema += 1
        self._notificar_evento("_evento_usuarios")

    def registrar_salida_usuario(self):
        if self.usuarios_en_sistema > 0:
            self.usuarios_en_sistema -= 1
        self._notificar_evento("_evento_usuarios")
        # No se activa _todos_usuarios_fuera aquí: el contador puede llegar a
        # cero antes del cierre. Jornada entrega el evento correcto y definitivo.

    def iniciar_cierre(self, evento_cierre=None):
        """Enlaza el cierre de Jornada una sola vez (runner.py ya inyecta Jornada)."""
        if self._cierre_enlace_iniciado:
            return self._proceso_cierre
        evento = evento_cierre
        if evento is None and self.jornada is not None:
            evento = getattr(self.jornada, "evento_cierre", None)
        if evento is None:
            # Permite integración manual: el llamador podrá invocar
            # iniciar_cierre(evento_cierre) más adelante.
            return None
        self._cierre_enlace_iniciado = True
        self._proceso_cierre = self.env.process(self._esperar_cierre(evento))
        return self._proceso_cierre

    def _esperar_cierre(self, evento):
        yield evento
        if self.cerrado:
            return
        self.cerrado = True
        if not self._cierre_iniciado.triggered:
            self._cierre_iniciado.succeed()
        self._registrar("staff_closing_started", resource="personal", outcome="started")

        # Se cancelan solicitudes aún no iniciadas; tareas que ya comenzaron
        # (registro, reposición, asistencia o reparación) terminan normalmente.
        self._cancelar_recepcion_pendiente()
        self._cancelar_entrenadores_pendientes()

        # 1) Entrenadores: esperan el fin de las asistencias activas y salen juntos.
        yield from self._esperar_entrenadores_disponibles_para_salida()
        procesos = [self.env.process(self._salir_trabajador(w)) for w in self.entrenadores]
        if procesos:
            yield self.env.all_of(procesos)
        if not self._entrenadores_fuera.triggered:
            self._entrenadores_fuera.succeed()

        # 2) Técnicos: no se retiran hasta que Jornada confirme que ya no quedan
        # usuarios. Así pueden atender fallas de ejercicios que terminan después
        # de las 22:00. El evento de Jornada solo se activa tras el cierre.
        yield from self._esperar_usuarios_fuera()
        while self.reparaciones_pendientes > 0:
            evento_tecnicos = self._evento_tecnicos

            if evento_tecnicos.triggered:
                evento_tecnicos = self.env.event()
                self._evento_tecnicos = evento_tecnicos
            yield evento_tecnicos
            
        procesos = [self.env.process(self._salir_trabajador(w)) for w in self.tecnicos if w.estado != "fuera"]
        if procesos:
            yield self.env.all_of(procesos)
        if not self._tecnicos_fuera.triggered:
            self._tecnicos_fuera.succeed()

        # 3) Recepción se retira al final, después de usuarios y personal operativo.
        # También debe terminar cualquier reposición que ya estuviera iniciada.
        while any(w.estado == "ocupado" for w in self.recepcionistas):
            evento_recepcion = self._evento_recepcion
            if evento_recepcion.triggered:
                evento_recepcion = self.env.event()
                self._evento_recepcion = evento_recepcion
            yield evento_recepcion
        procesos = [self.env.process(self._salir_trabajador(w)) for w in self.recepcionistas if w.estado != "fuera"]
        if procesos:
            yield self.env.all_of(procesos)
        if not self._recepcionistas_fuera.triggered:
            self._recepcionistas_fuera.succeed()

    def _esperar_usuarios_fuera(self):
        if self.jornada is not None:
            evento = getattr(self.jornada, "evento_sin_usuarios", None)
            if evento is not None:
                if not evento.triggered:
                    yield evento
                return
        # Fallback para pruebas unitarias sin Jornada.
        while self.usuarios_en_sistema > 0:
            evento = self._evento_usuarios
            yield evento
        if not self._todos_usuarios_fuera.triggered:
            self._todos_usuarios_fuera.succeed()

    def _salir_trabajador(self, trabajador):
        if trabajador.estado == "fuera":
            return
        trabajador.cambiar_estado(self.env.now, "saliendo")
        if trabajador.celda == CELDA_RECEPCION:
            yield from self._viajar(trabajador, CELDA_SALIDA)
        else:
            for celda in RUTA_SALIDA_SALA:
                yield from self._viajar(trabajador, celda)
        # La medición se realiza al cruzar la celda 1.
        trabajador.t_salida = float(self.env.now)
        trabajador.cambiar_estado(self.env.now, "fuera")
        self._registrar(
            "worker_exit",
            resource=trabajador.grupo,
            worker_id=trabajador.worker_id,
            outcome="exited",
            destination=CELDA_SALIDA,
            overtime_min=max(0.0, self.env.now - self.tiempo_cierre),
        )
        if self.jornada is not None:
            fn = getattr(self.jornada, "trabajador_salio", None)
            if callable(fn):
                fn()

