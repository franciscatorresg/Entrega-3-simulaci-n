"""Ejecución de réplicas del simulador de Markov Fitness Club.

La réplica i (i = 0, 1, ...) usa el generador np.random.default_rng(semilla_base + i)
y ese mismo generador se pasa a todos los módulos de la réplica. El número de
réplicas, la semilla base y la activación del log se cambian por línea de
comandos o en config.py, sin tocar el código.

Uso desde la carpeta raíz del proyecto:
    python -m src.runner                                  # valores de config.py
    python -m src.runner --replicas 300 --semilla 2026    # 300 réplicas
    python -m src.runner --replicas 5 --log               # activa el log (réplica 1)

Ensamblado de una réplica (ensamblar_simulador). Contrato esperado de los
módulos que se integran:
    maquinas.SistemaMaquinas, personal.SistemaPersonal      (Pauli, ya existen)
    insumos.SistemaInsumos(sistema)                         (Pauli)
    llegadas.iniciar_llegadas(sistema)                      (Fran): crea los usuarios
        y los agrega a sistema.usuarios
    metricas.calcular_medidas(sistema) -> dict              (Bita): las 50 medidas
donde `sistema` agrupa env, rng, jornada, log, maquinas, personal, insumos y usuarios.
"""
from __future__ import annotations

import argparse

import numpy as np
import simpy

try:
    from . import config, geometria
    from .configuraciones import X0, construir_configuracion
    from .distribuciones import MUESTREO
    from .jornada import Jornada
except ImportError:  # permite ejecutar desde src/
    import config
    import geometria
    from distribuciones import MUESTREO
    from jornada import Jornada


class Sistema:
    """Agrupa los componentes de una réplica."""

    def __init__(self, env, rng, jornada, log):
        self.env = env
        self.rng = rng
        self.jornada = jornada
        self.log = log
        self.geometria = geometria
        self.muestreo = MUESTREO
        self.maquinas = None
        self.personal = None
        self.insumos = None
        self.usuarios: list = []

    def medidas(self) -> dict:
        if __package__:
            from . import metricas
        else:
            import metricas
        return metricas.calcular_medidas(self)


def ensamblar_simulador(env, rng, jornada, log, x=X0) -> Sistema:
    """Construye y conecta todos los subsistemas de una réplica."""
    if __package__:   # los errores de importación reales no se enmascaran
        from .maquinas import SistemaMaquinas
        from .personal import SistemaPersonal
        from .insumos import SistemaInsumos
        from .llegadas import iniciar_llegadas
    else:
        from maquinas import SistemaMaquinas
        from personal import SistemaPersonal
        from insumos import SistemaInsumos
        from llegadas import iniciar_llegadas

    alternativa = construir_configuracion(x)

    sistema = Sistema(env, rng, jornada, log)
    sistema.x = tuple(x)
    sistema.costo_compra = alternativa["costo_compra"]
    sistema.maquinas = SistemaMaquinas(
        env, rng, geometria=geometria, muestreo=MUESTREO, log=log,
        celdas_por_tipo=alternativa["celdas"], prob_falla=config.PROB_FALLA,
        tiempo_cierre=config.T_CIERRE,
    )
    sistema.personal = SistemaPersonal(
        env, rng, geometria, MUESTREO, log=log, jornada=jornada,
        n_recepcionistas=alternativa["dotacion"]["R"],
        n_entrenadores=alternativa["dotacion"]["PT"],
        n_tecnicos=alternativa["dotacion"]["M"],
        tiempo_cierre=config.T_CIERRE,
        limite_admision=config.T_ULTIMA_ADMISION,
    )
    sistema.personal.conectar_maquinas(sistema.maquinas)
    sistema.insumos = SistemaInsumos(sistema)
    sistema.personal.insumos = sistema.insumos
    iniciar_llegadas(sistema)
    return sistema


def _crear_log(ruta: str, replicacion: int):
    if __package__:
        from .registro_log import RegistroLog
    else:
        from registro_log import RegistroLog
    return RegistroLog(ruta, replicacion)


def simular_replica(semilla: int, replicacion: int = 1, log=None,
                    ensamblar=ensamblar_simulador, x=X0) -> dict:
    """Corre una jornada completa y devuelve sus medidas de desempeño."""
    env = simpy.Environment()
    rng = np.random.default_rng(semilla)
    if log is not None and hasattr(log, "vincular"):
        log.vincular(env)   # el log fecha con env.now los eventos sin event_time
    try:
        alternativa = construir_configuracion(x)
        n_trabajadores = sum(alternativa["dotacion"].values())

        jornada = Jornada(env, n_trabajadores=n_trabajadores)
        if ensamblar is ensamblar_simulador:
            sistema = ensamblar(env, rng, jornada, log, x=x)
        else:
            sistema = ensamblar(env, rng, jornada, log)

        limite = env.timeout(config.T_MAX_REPLICA)
        env.run(until=env.any_of([jornada.evento_fin, limite]))
        if not jornada.evento_fin.triggered:
            raise RuntimeError(
                f"La réplica {replicacion} (semilla {semilla}) no terminó antes de "
                f"t = {config.T_MAX_REPLICA} min: revisar salida del personal y cierre."
            )
    finally:
        if log is not None and hasattr(log, "cerrar"):
            log.cerrar()   # el archivo queda cerrado también si la réplica falla
    return {"replication": replicacion, **sistema.medidas()}


def simular(n_replicas: int = config.N_REPLICAS_VALIDACION,
            semilla_base: int = config.SEMILLA_BASE,
            log_activo: bool = config.LOG_ACTIVO,
            replica_log: int = config.REPLICA_LOG,
            ruta_log: str = config.ARCHIVO_LOG,
            ensamblar=ensamblar_simulador,
            x=X0) -> list[dict]:

    """Corre n_replicas réplicas; la réplica i usa la semilla semilla_base + i."""
    resultados = []
    for i in range(n_replicas):
        replicacion = i + 1
        log = None
        if log_activo and replicacion == replica_log:
            log = _crear_log(ruta_log, replicacion)
        resultados.append(
            simular_replica(semilla_base + i, replicacion, log, ensamblar, x=x)
        )
    return resultados


def guardar_csv(resultados: list[dict], ruta: str) -> None:
    """Guarda las medidas con el formato de referencia_50.csv (; y coma decimal)."""
    import pandas as pd
    pd.DataFrame(resultados).to_csv(
        ruta, sep=";", decimal=",", index=False, encoding="utf-8-sig", na_rep=""
    )


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description="Simulador de Markov Fitness Club")
    p.add_argument("--replicas", type=int, default=config.N_REPLICAS_VALIDACION)
    p.add_argument("--semilla", type=int, default=config.SEMILLA_BASE,
                   help="semilla base: la réplica i usa semilla + i")
    p.add_argument("--log", action="store_true", default=config.LOG_ACTIVO,
                   help="activa el log de eventos")
    p.add_argument("--replica-log", type=int, default=config.REPLICA_LOG,
                   help="réplica que se registra en el log")
    p.add_argument("--log-salida", default=config.ARCHIVO_LOG)
    p.add_argument("--salida", default=config.ARCHIVO_RESULTADOS)
    p.add_argument("--x", type=int, nargs=6, default=X0,
               help="Configuración: h_R h_PT h_M z_ap z_re z_pr")

    args = p.parse_args(argv)

    resultados = simular(args.replicas, args.semilla, args.log,
                        args.replica_log, args.log_salida,
                     x=tuple(args.x))

    guardar_csv(resultados, args.salida)
    print(f"{len(resultados)} réplicas guardadas en {args.salida}")


if __name__ == "__main__":
    main()