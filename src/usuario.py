"""Entidad usuario y ciclo de vida de la visita (secciones 2.3, 2.5-2.9).

Estado actual (partes 3a a 3f): ingreso 1 -> 6 -> 7, registro en
recepción, traslado 7 -> 6 -> 13, bloque de fuerza de los cuatro perfiles
(elección de unidad, cola con tolerancia, reasignación por falla, asistencia y
ejecución), consumo de agua y toallas con visitas al bidón y al dispensador,
cardio en trotadora, permanencia máxima y cierre, salida por 13 -> 6 -> 1 e
índice de insatisfacción D_i al salir (2.9).

Permanencia máxima y cierre (2.1): self._limite es un evento que ocurre en
t_llegada + T^max o a las 22:00, lo que pase primero. Desde ese instante el
usuario no inicia actividades nuevas ni sigue esperando (colas, entrenador,
reparaciones, agua o toallas) y comienza su salida. Lo ya iniciado (registro,
retiro de insumos, uso efectivo de una máquina) se completa, y el recorrido
final no se interrumpe. Supuesto: un tramo de caminata ya iniciado se termina
(dura segundos) y luego se evalúa el límite.
"""
from __future__ import annotations

import math

EPS = 1e-9        # tolerancia numérica para considerar la botella vacía
EPS_TIEMPO = 1e-6  # [min] bajo esto una tolerancia restante se considera agotada

try:
    from . import config
    from .interfaces import registrar_evento as registrar
    from .rutinas import construir_rutina, PENDIENTE, COMPLETADO, OMITIDO
except ImportError:
    import config
    from interfaces import registrar_evento as registrar
    from rutinas import construir_rutina, PENDIENTE, COMPLETADO, OMITIDO


class Usuario:
    def __init__(self, sistema, user_id: str, perfil: str, t_llegada: float):
        self.sistema = sistema
        self.env = sistema.env
        self.user_id = user_id
        self.perfil = perfil
        self.t_llegada = float(t_llegada)
        self.admitido: bool | None = None
        self.t_salida: float | None = None
        self.celda = config.CELDA_SALIDA        # ubicación actual (parte en el acceso)

        # Preparación de la visita (2.5): velocidad y rutina, sorteadas al llegar
        self.velocidad = sistema.muestreo.velocidad_usuario(perfil, sistema.rng)
        self.rutina = construir_rutina(perfil, sistema.rng, sistema.muestreo)

        # Recursos que el usuario lleva consigo (2.6.3)
        self.toallas = 0                                        # se reciben en el registro
        self.botella = config.CAPACIDAD_BOTELLA[perfil]         # Z^B_k, entra llena

        # esperas [min] (contrato de metricas.py; recepción, asistencia, agua y
        # toallas las acumula el módulo de Pauli en estos mismos atributos)
        self.espera_recepcion = 0.0
        self.espera_maquina = 0.0
        self.espera_asistencia = 0.0
        self.espera_cardio = 0.0
        self.espera_agua = 0.0
        self.espera_toallas = 0.0

        # resultados de la visita (se actualizan al salir)
        self.n_ejercicios = self.rutina.n_ejercicios          # |L_i|
        self.n_completados = 0
        self.n_omitidos = 0
        self.n_pendientes = self.n_ejercicios
        self.cardio_planificado = self.rutina.cardio_planificado   # B^C_i
        self.cardio_completado = False                              # Y^C_i
        self.insatisfaccion: float | None = None

        # registros auxiliares
        self.registrado = False
        self.t_inicio_fuerza: float | None = None    # t^{F,0}_i
        self.tiempo_traslado = 0.0                   # minutos caminando (para el log)

    # ------------------------------------------------------------------
    # Log
    # ------------------------------------------------------------------
    def _log(self, evento: str, **campos) -> None:
        registrar(self.sistema.log, evento, event_time=self.env.now,
                  user_id=self.user_id, **campos)

    def detalle_llegada(self) -> dict:
        """Campos del evento arrival, como en el log de referencia."""
        return {
            "routine": self.rutina.tipo,
            "exercise_sequence": [e.maquina for e in self.rutina.ejercicios],
            "assistance_flags": [e.asistencia for e in self.rutina.ejercicios],
            "planned_exercises": self.n_ejercicios,
            "cable_planned": self.rutina.polea,
            "cardio_planned": self.cardio_planificado,
            "walking_speed_m_per_min": round(self.velocidad, 4),
        }

    # ------------------------------------------------------------------
    # Desplazamientos (2.2): t = d_ab / v, con la geometría de Bita
    # ------------------------------------------------------------------
    def _caminar(self, destino: int):
        """Proceso: camina desde la celda actual hasta destino (no cuenta como espera)."""
        origen = self.celda
        if origen == destino:
            return
        distancia = self.sistema.geometria.distancia(origen, destino)
        duracion = distancia / self.velocidad
        self._log("user_travel_start", location=origen, origin=origen, destination=destino,
                  distance_m=round(distancia, 4), duration=round(duracion, 4),
                  speed_m_per_min=round(self.velocidad, 4))
        yield self.env.timeout(duracion)
        self.celda = destino
        self.tiempo_traslado += duracion
        self._log("user_travel_end", location=destino, origin=origen,
                  destination=destino, duration=round(duracion, 4))

    def _caminar_ruta(self, celdas):
        """Proceso: recorre en orden una secuencia de celdas."""
        for celda in celdas:
            yield from self._caminar(celda)

    # ------------------------------------------------------------------
    # Visita completa
    # ------------------------------------------------------------------
    def visita(self):
        """Proceso SimPy de la visita de un usuario admitido (diagrama 1)."""
        self._iniciar_limite()
        # 1. Ingreso: acceso (1) -> paso del salón (6) -> recepción (7)
        yield from self._caminar_ruta((config.CELDA_SALON, config.CELDA_RECEPCION))

        # 2. Registro en recepción (Pauli): espera, registro y 2 toallas
        yield from self._registrarse()

        if self.registrado:
            # 3. Recepción (7) -> paso del salón (6) -> inicio del entrenamiento (13)
            yield from self._caminar_ruta((config.CELDA_SALON, config.CELDA_INICIO_ENTRENAMIENTO))
            self.t_inicio_fuerza = self.env.now
            # 4. Bloque de fuerza según el perfil (diagrama 2)
            puede_hacer_cardio = yield from self._bloque_fuerza()
            # 5. Cardio, si está planificado, el bloque de fuerza lo permite y no se
            #    alcanzó la permanencia máxima ni el cierre (2.6.4)
            if self.cardio_planificado and puede_hacer_cardio and not self._debe_salir():
                yield from self._hacer_cardio()

        # 6. Salida por 13 -> 6 -> 1 (si fue por el límite, lo pendiente queda pendiente)
        if self._debe_salir():
            for e in self.rutina.con_estado(PENDIENTE):
                self._log("exercise_pending", resource=e.maquina, reason=self._motivo_salida(),
                          attempt=e.intentos,
                          exercise_wait_accumulated=round(e.espera_acumulada, 4))
        yield from self._salir_del_recinto()

    # ------------------------------------------------------------------
    # Permanencia máxima y cierre (2.1)
    # ------------------------------------------------------------------
    def _iniciar_limite(self):
        """Crea el evento que ocurre al alcanzar T^max_i (desde la llegada) o el
        cierre. Es un evento simple disparado por un proceso vigilante: si fuera un
        any_of, SimPy lo desactivaría al usarlo dentro de otro any_of."""
        self._limite = self.env.event()
        self.env.process(self._vigilar_limite())

    def _vigilar_limite(self):
        t_max = self.t_llegada + config.PERMANENCIA_MAXIMA[self.perfil]
        yield self.env.any_of([self.env.timeout(max(0.0, t_max - self.env.now)),
                               self.sistema.jornada.evento_cierre])
        if not self._limite.triggered:
            self._limite.succeed()

    def _debe_salir(self) -> bool:
        """True desde que se alcanzó la permanencia máxima o el cierre."""
        return self._limite.triggered

    def _motivo_salida(self) -> str:
        return "closing" if self.sistema.jornada.cerrado else "max_stay"

    # ------------------------------------------------------------------
    # Bloque de fuerza (2.6 y 2.6.1): una política por perfil (diagrama 2)
    # ------------------------------------------------------------------
    @property
    def tolerancia(self) -> float:
        """tau_i [min] (Tabla 8); infinita para el perfil intenso."""
        return config.TOLERANCIA_ESPERA[self.perfil]

    def _bloque_fuerza(self):
        """Proceso: ejecuta la rutina según el perfil. Devuelve si puede hacer cardio."""
        if self.perfil == "standard":
            return (yield from self._fuerza_estandar())
        if self.perfil == "express":
            return (yield from self._fuerza_express())
        if self.perfil == "intense":
            return (yield from self._fuerza_intenso())
        return (yield from self._fuerza_flexible())

    def _fuerza_estandar(self):
        """Estándar: sigue L_i; si vence tau posterga y continúa; al final reintenta
        una vez los postergados (con tau completa). Si un reintento vence, termina
        el bloque: los pendientes quedan omitidos y no hace cardio."""
        postergados = []
        for ejercicio in self.rutina.ejercicios:                 # primer recorrido
            completado = yield from self._intentar_ejercicio(ejercicio, self.tolerancia)
            if self._debe_salir():
                return False                 # permanencia máxima o cierre: inicia su salida
            if not completado:
                postergados.append(ejercicio)
                self._log("exercise_postponed", resource=ejercicio.maquina,
                          attempt=ejercicio.intentos)
        for ejercicio in postergados:                            # reintento único
            completado = yield from self._intentar_ejercicio(ejercicio, self.tolerancia)
            if self._debe_salir():
                return False
            if not completado:
                self._log("standard_retry_failed", resource=ejercicio.maquina,
                          cardio_forbidden=True)
                for pendiente in self.rutina.con_estado(PENDIENTE):
                    pendiente.estado = OMITIDO
                    self._log("exercise_omitted", resource=pendiente.maquina,
                              reason="retry_failed")
                return False
        return True

    def _fuerza_express(self):
        """Express: sigue L_i sin postergar; si vence tau (o no hay unidad operativa)
        el ejercicio queda omitido y no se reintenta."""
        for ejercicio in self.rutina.ejercicios:
            completado = yield from self._intentar_ejercicio(ejercicio, self.tolerancia)
            if self._debe_salir():
                return False                 # lo no hecho queda pendiente, no omitido
            if not completado:
                ejercicio.estado = OMITIDO
                self._log("exercise_omitted", resource=ejercicio.maquina, reason="timed_out")
        return True

    def _fuerza_intenso(self):
        """Intenso: sigue L_i y espera lo necesario (tau infinita), incluso reparaciones."""
        for ejercicio in self.rutina.ejercicios:
            yield from self._intentar_ejercicio(ejercicio, self.tolerancia)
            if self._debe_salir():
                return False                 # solo la permanencia máxima o el cierre lo cortan
        return True

    def _fuerza_flexible(self):
        """Flexible: elige dinámicamente entre sus pendientes (2.6.1).

        En cada decisión prioriza una unidad libre y operativa (la más cercana,
        entre todos sus ejercicios pendientes); si no hay, elige la cola más
        corta y, ante empate, la más cercana, entre los ejercicios que aún tienen
        tolerancia. La espera se acumula POR EJERCICIO entre intentos y no se
        reinicia: al llegar a tau abandona la cola, el ejercicio sigue pendiente y
        vuelve a evaluar. Si ningún pendiente tiene unidad operativa, espera una
        reparación. Si todos agotaron su tolerancia y ninguno tiene unidad libre,
        termina el bloque con esos ejercicios pendientes y no hace cardio.
        """
        maquinas = self.sistema.maquinas
        while True:
            if self._debe_salir():
                return False
            pendientes = self.rutina.con_estado(PENDIENTE)
            if not pendientes:
                return True
            ejercicio = self._elegir_ejercicio_flexible(pendientes)
            if ejercicio is not None:
                restante = self.tolerancia - ejercicio.espera_acumulada
                completado = yield from self._intentar_ejercicio(ejercicio, restante)
                if not completado:
                    self._log("exercise_postponed", resource=ejercicio.maquina,
                              attempt=ejercicio.intentos,
                              exercise_wait_accumulated=round(ejercicio.espera_acumulada, 4))
                continue

            con_tolerancia = [e for e in pendientes if not self._tolerancia_agotada(e)]
            if not con_tolerancia:
                # Todos agotaron tau y ninguno tiene unidad libre: termina el bloque
                for e in pendientes:
                    self._log("exercise_pending", resource=e.maquina,
                              reason="tolerance_exhausted", attempt=e.intentos,
                              exercise_wait_accumulated=round(e.espera_acumulada, 4))
                return False
            # Ningún pendiente con tolerancia tiene unidad operativa: espera una reparación
            t0 = self.env.now
            tipos = {e.maquina for e in pendientes}
            yield self.env.any_of([maquinas.evento_reparacion(t) for t in tipos] + [self._limite])
            self.espera_maquina += self.env.now - t0

    def _tolerancia_agotada(self, ejercicio) -> bool:
        """El ejercicio ya acumuló tau de espera (con margen numérico)."""
        return ejercicio.espera_acumulada >= self.tolerancia - EPS_TIEMPO

    @staticmethod
    def _largo_cola(unidad) -> int:
        """Usuarios esperando en la cola de una unidad (sin contar cancelados)."""
        return sum(1 for s in unidad.cola if not s.cancelada)

    def _elegir_ejercicio_flexible(self, pendientes):
        """Regla de selección del flexible; devuelve el ejercicio o None."""
        maquinas, geometria = self.sistema.maquinas, self.sistema.geometria
        # 1) Unidad libre y operativa más cercana (cualquier pendiente; desempate:
        #    menor numeración de unidad)
        libres = [(geometria.distancia(self.celda, u.celda), u.unit_id, i)
                  for i, e in enumerate(pendientes)
                  for u in maquinas.unidades_tipo(e.maquina)
                  if u.estado == "libre" and self._largo_cola(u) == 0]
        if libres:
            return pendientes[min(libres)[2]]
        # 2) Cola más corta y, ante empate, la más cercana (solo con tolerancia)
        colas = [(self._largo_cola(u), geometria.distancia(self.celda, u.celda), u.unit_id, i)
                 for i, e in enumerate(pendientes) if not self._tolerancia_agotada(e)
                 for u in maquinas.unidades_tipo(e.maquina)
                 if u.estado != "fuera_servicio"]
        if colas:
            return pendientes[min(colas)[3]]
        return None

    # ------------------------------------------------------------------
    # Un intento de ejercicio: toallas, máquina, entrenador y ejecución
    # ------------------------------------------------------------------
    def _intentar_ejercicio(self, ejercicio, tolerancia: float):
        """Proceso: intenta completar un ejercicio. Devuelve True si se completó."""
        if self._debe_salir():
            return False
        ejercicio.intentos += 1
        yield from self._antes_de_ejercicio(ejercicio)          # toallas (parte 3d)
        if self._debe_salir():
            return False
        unidad = yield from self._obtener_maquina(ejercicio, tolerancia)
        if unidad is None:
            return False                                        # venció la tolerancia
        return (yield from self._ejecutar_ejercicio(ejercicio, unidad))

    # ------------------------------------------------------------------
    # Agua y toallas (2.6.3)
    # ------------------------------------------------------------------
    def _antes_de_ejercicio(self, ejercicio):
        """Para iniciar un ejercicio de fuerza necesita al menos n^T_min toallas."""
        if self.toallas < config.TOALLAS_MIN_INICIAR:
            yield from self._ir_por_toallas()

    def _consumir_insumos(self, ejercicio) -> dict:
        """Al terminar un ejercicio: usa n^T_ej toallas y toma agua de su botella.

        El consumo requerido Q^A_ij se muestrea según perfil y categoría (Tabla 11);
        lo consumido es el mínimo entre eso y lo que queda en la botella.
        """
        self.toallas = max(0, self.toallas - config.TOALLAS_POR_EJERCICIO)
        requerido = self.sistema.muestreo.consumo_agua(self.perfil, ejercicio.categoria,
                                                       self.sistema.rng)
        consumido = min(requerido, self.botella)
        self.botella -= consumido
        return {"water_required_liters": round(requerido, 4),
                "water_consumed_liters": round(consumido, 4),
                "bottle_level_liters": round(self.botella, 4),
                "towels_remaining": self.toallas}

    def _despues_de_ejercicio(self, ejercicio):
        """Si la botella quedó vacía va al bidón; si quedó sin toallas y aún tiene
        ejercicios pendientes, va al dispensador (en ese orden, como en el log de
        referencia)."""
        if self.botella <= EPS and not self._debe_salir():
            yield from self._ir_por_agua()
        if (self.toallas < config.TOALLAS_MIN_INICIAR and self.rutina.con_estado(PENDIENTE)
                and not self._debe_salir()):
            yield from self._ir_por_toallas()

    def _ir_por_agua(self):
        """Proceso: camina al bidón (celda 48) y rellena la botella hasta su
        capacidad o hasta agotar el stock (insumos.py acumula espera_agua)."""
        yield from self._caminar(config.CELDA_AGUA)
        faltante = config.CAPACIDAD_BOTELLA[self.perfil] - self.botella
        litros = yield from self.sistema.insumos.rellenar_botella(
            self, faltante, cancelar=self._limite)
        self.botella += litros

    def _ir_por_toallas(self):
        """Proceso: camina al dispensador (celda 44) y retira hasta n^T_max toallas,
        sujeto al stock (insumos.py acumula espera_toallas)."""
        yield from self._caminar(config.CELDA_TOALLAS)
        obtenidas = yield from self.sistema.insumos.retirar_toallas(
            self, config.TOALLAS_MAX_RETIRO, cancelar=self._limite)
        self.toallas += obtenidas

    def _sumar_espera_maquina(self, ejercicio, minutos: float) -> None:
        """Acumula espera en cola: W^card_i si es cardio (ejercicio None); si no,
        W^maq_i y la espera del ejercicio (para la tolerancia del flexible)."""
        if ejercicio is None:
            self.espera_cardio += minutos          # W^card_i (trotadoras)
            return
        self.espera_maquina += minutos             # W^maq_i (todas las colas de fuerza)
        ejercicio.espera_acumulada += minutos

    def _elegir_unidad(self, tipo: str):
        """Unidad a la que se dirige el usuario (2.6 y 2.6.4).

        Siempre prefiere la unidad libre y operativa más cercana (empate: menor
        numeración). Si todas las operativas están ocupadas:
          - flexible: la de cola más corta y, ante empate, la más cercana (2.6.1);
          - estándar, express, intenso y cardio: la más cercana (Supuesto, confirmado
            con el log de referencia: estos perfiles van a la unidad más cercana).
        Devuelve None si ninguna unidad del tipo está operativa.
        """
        maquinas, geometria = self.sistema.maquinas, self.sistema.geometria
        operativas = [u for u in maquinas.unidades_tipo(tipo) if u.estado != "fuera_servicio"]
        if not operativas:
            return None
        distancia = lambda u: geometria.distancia(self.celda, u.celda)
        libres = [u for u in operativas if u.estado == "libre" and self._largo_cola(u) == 0]
        if libres:
            return min(libres, key=lambda u: (distancia(u), u.unit_id))
        if self.perfil == "flexible" and tipo != "treadmill":
            return min(operativas, key=lambda u: (self._largo_cola(u), distancia(u), u.unit_id))
        return min(operativas, key=lambda u: (distancia(u), u.unit_id))

    def _obtener_maquina(self, ejercicio, tolerancia: float):
        """Proceso: consigue una unidad del tipo del ejercicio respetando la tolerancia.

        Sigue 2.6: observa la unidad (libre más cercana; si no hay, la de menor
        carga y más cercana), camina hacia ella y al llegar la toma o entra a su
        cola FIFO. La observación no es reserva. Si todas las unidades del tipo
        están fuera de servicio espera una reparación (el express omite en fuerza).
        Con ejercicio=None se usa para el cardio (trotadoras, 2.6.4).
        La tolerancia se cuenta para el intento completo: no se reinicia tras una
        reasignación por falla. Devuelve la unidad o None si venció tau.
        """
        maquinas = self.sistema.maquinas
        es_cardio = ejercicio is None        # cardio: trotadora, espera en W^card
        tipo = "treadmill" if es_cardio else ejercicio.maquina
        esperado = 0.0  # espera acumulada en este intento
        destino_reasignado = None                       # espera acumulada en este intento
        while True:
            if self._debe_salir():
                return None                  # permanencia máxima o cierre: no sigue esperando
            restante = tolerancia - esperado
            if restante < EPS_TIEMPO:
                restante = 0.0               # agotada (evita esperas de 1e-15 min)
            if destino_reasignado is not None:
                unidad = destino_reasignado
                destino_reasignado = None
            else:
                unidad = self._elegir_unidad(tipo)

            # (a) Todas las unidades del tipo fuera de servicio
            if unidad is None:
                if (self.perfil == "express" and not es_cardio) or restante <= 0:
                    return None
                t0 = self.env.now
                reparada = maquinas.evento_reparacion(tipo)
                eventos = [reparada, self._limite]
                if not math.isinf(restante):
                    eventos.append(self.env.timeout(restante))
                yield self.env.any_of(eventos)
                espera = self.env.now - t0
                self._sumar_espera_maquina(ejercicio, espera)
                esperado += espera
                if not reparada.triggered:
                    return None              # venció la tolerancia esperando reparación
                continue                     # volver a observar desde aquí

            # (b) Caminar hacia la unidad observada (no es espera)
            yield from self._caminar(unidad.celda)
            if self._debe_salir():
                return None
            if unidad.estado == "fuera_servicio":
                continue                     # falló mientras caminaba: elegir otra

            # (c) Tomarla o entrar a su cola, y esperar con la tolerancia restante
            solicitud = maquinas.crear_solicitud(self, tipo, celda_origen=self.celda,
                                                 unidad=unidad)
            t0 = self.env.now
            asignacion = solicitud.evento_asignacion
            if not asignacion.triggered:
                if restante == 0.0:
                    # sin tolerancia: solo sirve una unidad libre; no se queda en la cola
                    maquinas.cancelar_solicitud(solicitud, "tolerancia")
                else:
                    eventos = [asignacion, self._limite]
                    if not math.isinf(restante):
                        eventos.append(self.env.timeout(restante))
                    yield self.env.any_of(eventos)
                    if not asignacion.triggered:
                        motivo_fin = self._motivo_salida() if self._debe_salir() else "tolerancia"
                        maquinas.cancelar_solicitud(solicitud, motivo_fin)
            espera = self.env.now - t0
            self._sumar_espera_maquina(ejercicio, espera)
            esperado += espera

            unidad_asignada, _, motivo = asignacion.value

            if motivo == "reasignada":
                destino_reasignado = unidad_asignada
                continue

            if motivo == "concedida" and self._debe_salir():
                # se la concedieron justo al llegar al límite: no inicia el ejercicio
                maquinas.finalizar_uso(unidad_asignada, self, 0.0)
                return None
            if motivo == "concedida":
                return unidad_asignada
            if motivo == "sin_unidad_operativa":
                continue                     # la unidad falló y no hay otra: regla del perfil
            return None                      # "tolerancia": abandonó la cola

    def _ejecutar_ejercicio(self, ejercicio, unidad):
        """Proceso: con la unidad asignada, espera al entrenador si corresponde
        (2.6.2), ejecuta S^F_ij y libera la unidad; al liberar se evalúa la falla."""
        personal, maquinas = self.sistema.personal, self.sistema.maquinas
        entrenador = None
        if ejercicio.asistencia:
            self._log("trainer_request", resource=unidad.unit_id)
            respuesta = yield from personal.solicitar_entrenador(
                self, unidad, cancelacion=self._limite)
            if respuesta[0] is None:
                # Asistencia cancelada (permanencia máxima o cierre antes de que llegue
                # el entrenador, 2.6.2): se libera la unidad sin uso efectivo, por lo que
                # no se evalúa falla. La espera hasta la cancelación sí cuenta.
                if len(respuesta) == 3:
                    self.espera_asistencia += float(respuesta[1])
                maquinas.finalizar_uso(unidad, self, 0.0)
                self._log("assistance_cancelled", resource=unidad.unit_id,
                          reason=self._motivo_salida())
                return False
            entrenador = respuesta[0]    # personal.py ya sumó la espera de asistencia

        duracion = self.sistema.muestreo.duracion_fuerza(self.perfil, ejercicio.maquina,
                                                         self.sistema.rng)
        self._log("exercise_start", location=unidad.celda, resource=unidad.unit_id,
                  machine_type=ejercicio.maquina, category=ejercicio.categoria,
                  assistance=ejercicio.asistencia, attempt=ejercicio.intentos,
                  duration=round(duracion, 4))
        yield self.env.timeout(duracion)                       # uso efectivo S^F_ij

        if entrenador is not None:
            personal.finalizar_asistencia(entrenador, self)

        resultado = maquinas.finalizar_uso(unidad, self, duracion)   # evalúa falla (2.7)
        ejercicio.estado = COMPLETADO
        insumos = self._consumir_insumos(ejercicio)            # toallas y agua (2.6.3)
        self._log("exercise_end", location=unidad.celda, resource=unidad.unit_id,
                  machine_type=ejercicio.maquina, category=ejercicio.categoria,
                  duration=round(duracion, 4), failed_after_use=(resultado == "fallo"),
                  **insumos)
        yield from self._despues_de_ejercicio(ejercicio)
        return True

    # ------------------------------------------------------------------
    # Cardio (2.6.4)
    # ------------------------------------------------------------------
    def _hacer_cardio(self):
        """Proceso: sesión de cardio al terminar la fuerza. Elige trotadora (libre
        más cercana; si no, la cola de la más cercana), espera con tolerancia tau
        (el intenso sin límite) y corre S^C_i. No usa agua, toallas ni entrenador.
        Al terminar se evalúa la falla de la trotadora (2.7)."""
        unidad = yield from self._obtener_maquina(None, self.tolerancia)
        if unidad is None:
            motivo = self._motivo_salida() if self._debe_salir() else "timed_out"
            self._log("cardio_abandoned", reason=motivo, wait=round(self.espera_cardio, 4))
            return
        duracion = self.sistema.muestreo.duracion_cardio(self.perfil, self.sistema.rng)
        self._log("cardio_start", location=unidad.celda, resource=unidad.unit_id,
                  machine_type="treadmill", duration=round(duracion, 4))
        yield self.env.timeout(duracion)                        # uso efectivo S^C_i
        resultado = self.sistema.maquinas.finalizar_uso(unidad, self, duracion)
        self.cardio_completado = True                           # Y^C_i = 1
        self._log("cardio_end", location=unidad.celda, resource=unidad.unit_id,
                  machine_type="treadmill", duration=round(duracion, 4),
                  failed_after_use=(resultado == "fallo"))

    def _registrarse(self):
        """Proceso: pide registro en recepción (2.3) y recibe las toallas iniciales."""
        espera, duracion, resultado = yield from self.sistema.personal.registrar(self)
        if resultado == "cerrado":
            # No alcanzó a registrarse (cierre): la espera ya transcurrida sí se cuenta
            self.espera_recepcion += float(duracion or 0.0)
            return
        # Registro completado: personal.py ya sumó la espera a espera_recepcion
        self.registrado = True
        self.toallas = config.TOALLAS_INICIALES        # n^T_0 = 2

    def _ruta_salida(self) -> tuple:
        """Celdas de la ruta final (2.8): 13 -> 6 -> 1 desde el salón.

        Supuesto: si el usuario nunca entró al salón (sigue en recepción),
        vuelve por el paso 6 directo al acceso, igual que al entrar.
        """
        if self.celda == config.CELDA_RECEPCION:
            return (config.CELDA_SALON, config.CELDA_SALIDA)
        return (config.CELDA_INICIO_ENTRENAMIENTO, config.CELDA_SALON, config.CELDA_SALIDA)

    def _salir_del_recinto(self):
        """Proceso: recorrido final (no interrumpible) y cruce de la celda 1."""
        yield from self._caminar_ruta(self._ruta_salida())
        self._salir()

    # ------------------------------------------------------------------
    # Salida (2.8)
    # ------------------------------------------------------------------
    def _actualizar_conteos(self):
        """n_completados, n_omitidos y n_pendientes desde los estados de L_i."""
        self.n_completados = len(self.rutina.con_estado(COMPLETADO))
        self.n_omitidos = len(self.rutina.con_estado(OMITIDO))
        self.n_pendientes = len(self.rutina.con_estado(PENDIENTE))

    def calcular_insatisfaccion(self) -> float:
        """Índice D_i en [0, 1] (sección 2.9, pesos de la Tabla 17).

        D_i = th_R * D^R + th_W * D^W + th_C * D^C + th_S * D^S, con
          D^R = 1 - |L^com_i| / |L_i|                (rutina no completada)
          D^W = min{1, (W^rec + W^maq + W^asist + W^card) / T^max}   (esperas)
          D^C = B^C_i (1 - Y^C_i)                    (cardio planificado y no hecho)
          D^S = min{1, (W^A + W^T) / T^max}          (esperas por agua y toallas)
        Los rechazados tienen D_i = 1 (se asigna en llegadas.py).
        """
        th_r, th_w, th_c, th_s = config.PESOS_INSATISFACCION[self.perfil]
        t_max = config.PERMANENCIA_MAXIMA[self.perfil]
        completados = len(self.rutina.con_estado(COMPLETADO))
        d_rutina = 1.0 - completados / self.n_ejercicios if self.n_ejercicios else 0.0
        espera_operacional = (self.espera_recepcion + self.espera_maquina
                              + self.espera_asistencia + self.espera_cardio)
        d_espera = min(1.0, espera_operacional / t_max)
        d_cardio = 1.0 if (self.cardio_planificado and not self.cardio_completado) else 0.0
        d_insumos = min(1.0, (self.espera_agua + self.espera_toallas) / t_max)
        return th_r * d_rutina + th_w * d_espera + th_c * d_cardio + th_s * d_insumos

    def _salir(self):
        """El usuario cruza la celda 1: libera su cupo y se cierra su registro."""
        self._actualizar_conteos()
        self.t_salida = self.env.now
        self.sistema.jornada.registrar_salida()          # O(t) - 1
        self.sistema.personal.registrar_salida_usuario()
        self.insatisfaccion = self.calcular_insatisfaccion()   # D_i (2.9)
        self._log("exit", location=config.CELDA_SALIDA,
                  occupancy=self.sistema.jornada.ocupacion_actual,
                  planned=self.n_ejercicios, completed=self.n_completados,
                  omitted=self.n_omitidos, stay=round(self.t_salida - self.t_llegada, 4),
                  wait_reception=round(self.espera_recepcion, 4),
                  wait_machine=round(self.espera_maquina, 4),
                  wait_assistance=round(self.espera_asistencia, 4),
                  wait_cardio=round(self.espera_cardio, 4),
                  cardio_completed=self.cardio_completado,
                  water_wait=round(self.espera_agua, 4),
                  towel_wait=round(self.espera_toallas, 4),
                  travel_time=round(self.tiempo_traslado, 4),
                  dissatisfaction=round(self.insatisfaccion, 4))