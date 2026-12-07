"""Proceso de llegadas y admisión de usuarios (sección 2.3, Tabla 21).

Cuatro procesos de Poisson no homogéneos independientes, uno por perfil, con
tasas constantes por bloque horario. Se generan por thinning: candidatos con
tasa máxima lambda* y aceptación con probabilidad lambda(t)/lambda*.
Al llegar, el usuario es admitido si la ocupación es menor que X y t < 840;
si no, es rechazado (insatisfacción 1).
"""
from __future__ import annotations

try:
    from . import config
    from .interfaces import registrar_evento as registrar
    from .usuario import Usuario
except ImportError:  # permite ejecutar desde src/
    import config
    from interfaces import registrar_evento as registrar
    from usuario import Usuario


def tasa_por_minuto(perfil: str, t: float) -> float:
    """lambda_k(t) en [usuarios/min]; vale 0 fuera del horario de admisión."""
    for (inicio, fin), tasa_h in zip(config.BLOQUES_LLEGADA, config.TASAS_LLEGADA[perfil]):
        if inicio <= t < fin:
            return tasa_h / 60.0
    return 0.0


def generar_tiempos_llegada(perfil: str, rng, t_fin: float = config.T_ULTIMA_ADMISION) -> list[float]:
    """Instantes de llegada de un perfil en [0, t_fin) mediante thinning."""
    tasa_max = max(config.TASAS_LLEGADA[perfil]) / 60.0
    tiempos = []
    t = 0.0
    while True:
        t += rng.exponential(1.0 / tasa_max)          # candidato del Poisson homogéneo
        if t >= t_fin:
            return tiempos
        if rng.random() <= tasa_por_minuto(perfil, t) / tasa_max:   # aceptación
            tiempos.append(t)


def iniciar_llegadas(sistema) -> None:
    """Punto de entrada que usa runner.py: lanza un proceso de llegadas por perfil."""
    sistema.contador_usuarios = 0
    for perfil in config.PERFILES:
        tiempos = generar_tiempos_llegada(perfil, sistema.rng)
        sistema.env.process(_proceso_llegadas(sistema, perfil, tiempos))


def _proceso_llegadas(sistema, perfil: str, tiempos: list[float]):
    env = sistema.env
    for t in tiempos:
        yield env.timeout(t - env.now)
        _llegada(sistema, perfil)


def _llegada(sistema, perfil: str) -> None:
    """Crea al usuario y decide su admisión o rechazo por capacidad."""
    env, jornada = sistema.env, sistema.jornada
    sistema.contador_usuarios += 1
    usuario = Usuario(sistema, f"U-{sistema.contador_usuarios:04d}", perfil, env.now)
    sistema.usuarios.append(usuario)
    registrar(sistema.log, "arrival", event_time=env.now, user_id=usuario.user_id,
              profile=perfil, location=config.CELDA_SALIDA, **usuario.detalle_llegada())

    if jornada.puede_admitir():
        usuario.admitido = True
        jornada.registrar_ingreso()                    # O(t) + 1, ocupa un cupo
        sistema.personal.registrar_usuario_en_sistema()
        registrar(sistema.log, "admission", event_time=env.now, user_id=usuario.user_id,
                  location=config.CELDA_SALIDA, occupancy=jornada.ocupacion_actual)
        env.process(usuario.visita())
    else:
        usuario.admitido = False
        usuario.insatisfaccion = 1.0                   # D_i = 1 para rechazados (2.9)
        registrar(sistema.log, "rejection_capacity", event_time=env.now,
                  user_id=usuario.user_id, location=config.CELDA_SALIDA,
                  occupancy=jornada.ocupacion_actual)