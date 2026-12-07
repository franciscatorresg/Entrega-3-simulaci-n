"""Reloj de la jornada, ocupación del recinto y término de la réplica.

Tiempo en minutos desde la apertura (07:00). La última admisión es en
T_ULTIMA_ADMISION (21:00) y el cierre en T_CIERRE (22:00). La réplica termina
cuando el último trabajador cruza la celda 1.

Interfaz para los demás módulos:
    jornada.evento_fin_admision   evento SimPy, se dispara en t = 840
    jornada.evento_cierre         evento SimPy, se dispara en t = 900
    jornada.cerrado               True desde el cierre
    jornada.admision_abierta      True antes de t = 840
    jornada.puede_admitir()       hora anterior a 840 y ocupación menor que X
    jornada.registrar_ingreso()   un usuario admitido cruza la celda 1 hacia dentro
    jornada.registrar_salida()    un usuario cruza la celda 1 hacia fuera
    jornada.evento_sin_usuarios   se dispara cuando ya cerró y no queda nadie
    jornada.trabajador_salio()    el personal avisa cada vez que un trabajador sale
    jornada.evento_fin            se dispara cuando salió el último trabajador
"""
from __future__ import annotations

try:
    from . import config
    from .historial import Historial
except ImportError:  # permite ejecutar desde src/
    import config
    from historial import Historial


class Jornada:
    def __init__(self, env, n_trabajadores: int | None = None):
        self.env = env
        self.n_trabajadores = (
            sum(config.DOTACION.values()) if n_trabajadores is None else n_trabajadores
        )
        self.admision_abierta = True
        self.cerrado = False
        self.evento_fin_admision = env.event()
        self.evento_cierre = env.event()
        self.evento_sin_usuarios = env.event()
        self.evento_fin = env.event()

        self.ocupacion = Historial(0, env.now)   # O(t)
        self.usuarios_al_cierre: int | None = None   # O(T), para N^cierre
        self.salidas_trabajadores: list[float] = []

        env.process(self._reloj())

    # ------------------------------------------------------------------
    # Reloj
    # ------------------------------------------------------------------
    def _reloj(self):
        yield self.env.timeout(config.T_ULTIMA_ADMISION - self.env.now)
        self.admision_abierta = False
        self.evento_fin_admision.succeed()

        yield self.env.timeout(config.T_CIERRE - self.env.now)
        self.cerrado = True
        self.usuarios_al_cierre = self.ocupacion_actual
        self.evento_cierre.succeed()
        if self.ocupacion_actual == 0:
            self.evento_sin_usuarios.succeed()

    # ------------------------------------------------------------------
    # Ocupación O(t): usuarios que cruzaron el acceso y aún no salen
    # ------------------------------------------------------------------
    @property
    def ocupacion_actual(self) -> int:
        return self.ocupacion.valor_actual

    def puede_admitir(self) -> bool:
        """Se admite si la hora es anterior a 21:00 y hay cupo."""
        return (
            self.env.now < config.T_ULTIMA_ADMISION
            and self.ocupacion_actual < config.CAPACIDAD_MAXIMA
        )

    def registrar_ingreso(self) -> None:
        if self.ocupacion_actual >= config.CAPACIDAD_MAXIMA:
            raise RuntimeError("Ingreso con el recinto a capacidad máxima.")
        self.ocupacion.registrar(self.env.now, self.ocupacion_actual + 1)

    def registrar_salida(self) -> None:
        if self.ocupacion_actual <= 0:
            raise RuntimeError("Salida registrada con el recinto vacío.")
        self.ocupacion.registrar(self.env.now, self.ocupacion_actual - 1)
        if (self.cerrado and self.ocupacion_actual == 0
                and not self.evento_sin_usuarios.triggered):
            self.evento_sin_usuarios.succeed()

    # ------------------------------------------------------------------
    # Término de la réplica
    # ------------------------------------------------------------------
    def trabajador_salio(self, t: float | None = None) -> None:
        """El personal avisa cuando un trabajador cruza la celda 1."""
        self.salidas_trabajadores.append(self.env.now if t is None else t)
        if (len(self.salidas_trabajadores) == self.n_trabajadores
                and not self.evento_fin.triggered):
            self.evento_fin.succeed()

    @property
    def t_salida_ultimo_trabajador(self) -> float | None:
        return max(self.salidas_trabajadores) if self.salidas_trabajadores else None

    @property
    def t_post(self) -> float:
        """Operación posterior al cierre: max{0, t_ult - T_CIERRE}."""
        ultimo = self.t_salida_ultimo_trabajador
        return 0.0 if ultimo is None else max(0.0, ultimo - config.T_CIERRE)