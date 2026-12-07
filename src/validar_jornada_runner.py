"""Validación de jornada.py y runner.py con componentes de prueba.

Se usa un ensamblado mínimo (usuarios sintéticos y personal que sale tras el
cierre) en lugar de los subsistemas reales, para verificar solo la lógica de la
jornada y del runner: reloj, ocupación, término de la réplica, semillas, CSV y
guarda contra réplicas que no terminan.

Ejecución desde la carpeta raíz del proyecto:
    python -m src.validar_jornada_runner
"""
from __future__ import annotations

import math
import os
import tempfile
from types import SimpleNamespace

try:
    from . import config, runner
except ImportError:  # permite ejecutar desde src/
    import config
    import runner

SALIDAS_PERSONAL = (905.0, 910.0, 920.0, 925.0, 930.0)   # instantes de prueba


def ensamblar_prueba(env, rng, jornada, log, personal_sale=True, con_usuarios=True):
    """Usuarios sintéticos con permanencia larga (para llegar a capacidad)."""
    acumulado = {"integral": 0.0, "ultimo_t": 0.0}

    def actualizar():
        acumulado["integral"] += jornada.ocupacion_actual * (env.now - acumulado["ultimo_t"])
        acumulado["ultimo_t"] = env.now

    def usuario():
        if not jornada.puede_admitir():
            return
        actualizar()
        jornada.registrar_ingreso()
        yield env.timeout(rng.uniform(60, 200))
        actualizar()
        jornada.registrar_salida()

    def llegadas():
        while env.now < config.T_ULTIMA_ADMISION:
            yield env.timeout(rng.exponential(2.0))
            env.process(usuario())

    def personal():
        yield jornada.evento_cierre
        yield jornada.evento_sin_usuarios
        if not personal_sale:
            return
        for t in SALIDAS_PERSONAL:
            yield env.timeout(max(0.0, t - env.now))
            jornada.trabajador_salio()

    def integral_hasta_cierre():
        yield jornada.evento_cierre
        actualizar()
        acumulado["a_T"] = acumulado["integral"]

    if con_usuarios:
        env.process(llegadas())
    env.process(integral_hasta_cierre())
    env.process(personal())

    def medidas():
        T = config.T_CIERRE
        return {
            "mean_occupancy": jornada.ocupacion.media(T),
            "proportion_at_capacity": jornada.ocupacion.tiempo_donde(
                lambda o: o == config.CAPACIDAD_MAXIMA, T) / T,
            "users_at_close": jornada.usuarios_al_cierre,
            "post_close_time": jornada.t_post,
            "_integral_manual_hasta_T": acumulado["a_T"],
        }

    return SimpleNamespace(medidas=medidas, jornada=jornada)


def validar_replica() -> None:
    r = runner.simular_replica(123, 1, None, ensamblar_prueba)
    T = config.T_CIERRE
    assert r["proportion_at_capacity"] > 0, "la prueba debería llegar a capacidad"
    assert 0 < r["mean_occupancy"] <= config.CAPACIDAD_MAXIMA
    # el promedio ponderado del Historial coincide con una integral acumulada aparte
    assert math.isclose(r["mean_occupancy"] * T, r["_integral_manual_hasta_T"], rel_tol=1e-9)
    # nadie sale antes del último instante de SALIDAS_PERSONAL
    assert r["post_close_time"] >= max(SALIDAS_PERSONAL) - T - 1e-9
    # sin usuarios, T_post es exactamente max(SALIDAS_PERSONAL) - 900
    vacio = runner.simular_replica(
        5, 1, None, lambda e, g, j, l: ensamblar_prueba(e, g, j, l, con_usuarios=False))
    assert math.isclose(vacio["post_close_time"], max(SALIDAS_PERSONAL) - T)
    assert vacio["users_at_close"] == 0 and vacio["mean_occupancy"] == 0
    print("réplica: promedio ponderado de O(t), capacidad y T_post OK")


def validar_semillas_y_csv() -> None:
    r1 = runner.simular(3, 100, ensamblar=ensamblar_prueba)
    r2 = runner.simular(3, 100, ensamblar=ensamblar_prueba)
    assert r1 == r2, "misma semilla base debe dar los mismos resultados"
    r3 = runner.simular(3, 200, ensamblar=ensamblar_prueba)
    assert r1 != r3, "otra semilla base debe dar resultados distintos"
    # la réplica i usa la semilla semilla_base + i
    solo = runner.simular_replica(101, 2, None, ensamblar_prueba)
    assert solo == r1[1]
    assert [x["replication"] for x in r1] == [1, 2, 3]
    ruta = os.path.join(tempfile.mkdtemp(), "res.csv")
    runner.guardar_csv(r1, ruta)
    import pandas as pd
    d = pd.read_csv(ruta, sep=";", decimal=",", encoding="utf-8-sig")
    assert list(d.columns)[0] == "replication" and len(d) == 3
    print("semillas reproducibles y CSV con formato de referencia_50.csv OK")


def validar_guarda() -> None:
    try:
        runner.simular_replica(
            1, 1, None,
            lambda env, rng, j, log: ensamblar_prueba(env, rng, j, log, personal_sale=False),
        )
    except RuntimeError as e:
        assert "no terminó" in str(e)
        print("guarda contra réplicas que no terminan OK")
        return
    raise AssertionError("debía fallar una réplica sin salida del personal")


def validar_reloj() -> None:
    import simpy
    try:
        from .jornada import Jornada
    except ImportError:
        from jornada import Jornada
    env = simpy.Environment()
    j = Jornada(env)
    marcas = {}

    def observador():
        yield j.evento_fin_admision
        marcas["admision"] = (env.now, j.admision_abierta, j.cerrado, j.puede_admitir())
        yield j.evento_cierre
        marcas["cierre"] = (env.now, j.cerrado)
        yield j.evento_sin_usuarios
        marcas["sin_usuarios"] = env.now

    env.process(observador())
    env.run(until=1000)
    assert marcas["admision"] == (config.T_ULTIMA_ADMISION, False, False, False)
    assert marcas["cierre"] == (config.T_CIERRE, True)
    assert marcas["sin_usuarios"] == config.T_CIERRE   # no había nadie al cierre
    # capacidad: no se admite con el recinto lleno
    env2 = simpy.Environment()
    j2 = Jornada(env2)
    for _ in range(config.CAPACIDAD_MAXIMA):
        j2.registrar_ingreso()
    assert not j2.puede_admitir()
    j2.registrar_salida()
    assert j2.puede_admitir()
    # el evento "sin usuarios" no se dispara antes del cierre aunque se vacíe el recinto
    for _ in range(config.CAPACIDAD_MAXIMA - 1):
        j2.registrar_salida()
    assert j2.ocupacion_actual == 0 and not j2.evento_sin_usuarios.triggered
    print("reloj (840 y 900), capacidad y evento_sin_usuarios OK")


if __name__ == "__main__":
    validar_reloj()
    validar_replica()
    validar_semillas_y_csv()
    validar_guarda()
    print("TODO OK")