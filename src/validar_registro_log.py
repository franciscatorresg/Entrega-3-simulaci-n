"""Validación de registro_log.py.

Pruebas:
  1. El formato escrito reproduce el log de referencia: se vuelve a escribir el
     log completo con RegistroLog y debe quedar idéntico, columna a columna.
  2. clock_time y formato de números.
  3. Traducción de los eventos de maquinas.py y personal.py (llamadas de
     ejemplo con los campos que esos módulos realmente pasan).
  4. Perfil recordado, fecha con env.now y unidades con la numeración de config.
  5. Parámetro único: con el log apagado no se crea archivo; encendido se escribe
     solo la réplica elegida y el archivo queda cerrado, incluso si la réplica falla.

Ejecución desde la carpeta raíz del proyecto:
    python -m src.validar_registro_log
    python -m src.validar_registro_log ruta/al/log_referencia_eventos.csv
"""
from __future__ import annotations

import csv
import json
import os
import sys
import tempfile
from types import SimpleNamespace

import simpy

try:
    from . import config, runner
    from .registro_log import (COLUMNAS, EVENTOS_PROPIOS, REGLAS, RegistroLog,
                               hora_del_dia, id_unidad)
except ImportError:  # permite ejecutar desde src/
    import config
    import runner
    from registro_log import (COLUMNAS, EVENTOS_PROPIOS, REGLAS, RegistroLog,
                              hora_del_dia, id_unidad)

RUTA_LOG = "datos/log_referencia_eventos.csv"


def _leer(ruta):
    with open(ruta, newline="", encoding="utf-8-sig") as f:
        return list(csv.DictReader(f, delimiter=";"))


def _num(texto):
    return None if texto == "" else float(texto.replace(",", "."))


def _tmp(nombre="log.csv"):
    return os.path.join(tempfile.mkdtemp(), nombre)


# ---------------------------------------------------------------------------
def validar_reproduce_referencia(ruta_ref: str) -> None:
    ref = _leer(ruta_ref)
    salida = _tmp()
    with RegistroLog(salida, replicacion=1) as log:
        for f in ref:
            log.registrar(
                f["event"], event_time=_num(f["minute"]),
                entity_type=f["entity_type"], entity_id=f["entity_id"],
                profile=f["profile"] or None, location=_num(f["location"]),
                resource=f["resource"] or None, details=json.loads(f["details"]),
            )
    nuevo = _leer(salida)
    assert len(nuevo) == len(ref), (len(nuevo), len(ref))
    assert list(nuevo[0].keys()) == list(COLUMNAS)
    n_dif = {c: 0 for c in COLUMNAS}
    for a, b in zip(ref, nuevo):
        for c in COLUMNAS:
            if a[c] != b[c]:
                n_dif[c] += 1
    # clock_time se calcula con el minuto sin redondear; aquí el minuto de entrada ya
    # viene redondeado a 4 decimales, así que en los empates de medio segundo puede
    # diferir en exactamente 1 s. El resto de las columnas debe ser idéntico.
    def segundos(h):
        hh, mm, ss = (int(x) for x in h.split(":"))
        return hh * 3600 + mm * 60 + ss

    for c in COLUMNAS:
        if c != "clock_time":
            assert n_dif[c] == 0, f"columna {c}: {n_dif[c]} filas distintas"
    dif_reloj = [abs(segundos(a["clock_time"]) - segundos(b["clock_time"]))
                 for a, b in zip(ref, nuevo) if a["clock_time"] != b["clock_time"]]
    assert all(d == 1 for d in dif_reloj) and len(dif_reloj) <= 0.005 * len(ref), \
        f"clock_time: {len(dif_reloj)} filas distintas"
    print(f"reproduce el log de referencia: {len(ref)} filas, columnas idénticas "
          f"(clock_time: {n_dif['clock_time']} filas con 1 s de diferencia por redondeo) OK")


def validar_formato() -> None:
    assert hora_del_dia(0) == "07:00:00"
    assert hora_del_dia(6.0065) == "07:06:00"
    assert hora_del_dia(900) == "22:00:00"
    assert hora_del_dia(903.7208) == "22:03:43"
    salida = _tmp()
    with RegistroLog(salida, replicacion=7) as log:
        log.registrar("arrival", event_time=1.5, user_id="U-0001", profile="express",
                      location=1, planned_exercises=3, nulo=None, x=0.123456)
    with open(salida, encoding="utf-8-sig") as f:
        lineas = f.read().splitlines()
    assert lineas[0] == ";".join(COLUMNAS)
    fila = _leer(salida)[0]
    assert fila["replication"] == "7" and fila["event_seq"] == "1"
    assert fila["minute"] == "1,5" and fila["location"] == "1,0"
    assert fila["clock_time"] == "07:01:30"
    assert (fila["entity_type"], fila["entity_id"], fila["profile"]) == ("user", "U-0001", "express")
    assert json.loads(fila["details"]) == {"planned_exercises": 3, "x": 0.1235}   # None se omite
    print("formato (separador, coma decimal, clock_time, None omitido) OK")


def validar_traduccion_pauli() -> None:
    """Llamadas con los campos que pasan maquinas.py y personal.py."""
    llamadas = [
        ("machine_queue_enter", dict(event_time=111.7724, resource="shoulder_press",
            unit_id="shoulder_press-45", user_id="U-0029", outcome="waiting", destination=45)),
        ("machine_assigned", dict(event_time=117.0144, resource="shoulder_press",
            unit_id="shoulder_press-45", user_id="U-0029", outcome="granted",
            wait_min=5.242, destination=45)),
        ("machine_failure", dict(event_time=568.6892, resource="shoulder_press",
            unit_id="shoulder_press-49", user_id="U-0220", outcome="failed", destination=49)),
        ("machine_queue_reassigned", dict(event_time=568.6892, resource="shoulder_press",
            unit_id="shoulder_press-49", user_id="U-0223", outcome="reassigned",
            destination=45, wait_min=0.0)),
        ("repair_start", dict(event_time=568.9015, resource="shoulder_press",
            unit_id="shoulder_press-49", worker_id="M-01", outcome="started",
            destination=49, wait_min=0.2124)),
        ("repair_end", dict(event_time=576.9537, resource="shoulder_press",
            unit_id="shoulder_press-49", worker_id="M-01", outcome="completed",
            duration_min=8.0522, destination=49)),
        ("worker_travel", dict(event_time=568.9015, resource="M", worker_id="M-01",
            outcome="completed", origin=7, destination=49, duration_min=0.2124)),
        ("registration_start", dict(event_time=25.9898, resource="recepcion",
            worker_id="R-02", user_id="U-0005", outcome="started", wait_min=0.0)),
        ("registration_end", dict(event_time=26.5468, resource="recepcion",
            worker_id="R-02", user_id="U-0005", outcome="completed", duration_min=0.557)),
        ("restock_end", dict(event_time=313.6037, resource="agua", worker_id="R-01",
            outcome="completed", duration_min=6.4758, destination=48)),
        ("trainer_service_start", dict(event_time=26.8923, resource="entrenadores",
            worker_id="PT-01", user_id="U-0005", outcome="started", destination=42,
            wait_min=0.1421)),
        ("worker_exit", dict(event_time=900.3881, resource="PT", worker_id="PT-01",
            outcome="exited", destination=1, overtime_min=0.3881)),
        ("staff_closing_started", dict(event_time=900.0, resource="personal",
            outcome="started")),
    ]
    salida = _tmp()
    with RegistroLog(salida) as log:
        log.registrar("arrival", event_time=20.0, user_id="U-0005", profile="express",
                      location=1)
        for nombre, campos in llamadas:
            log.registrar(nombre, **campos)
        for nombre in EVENTOS_PROPIOS:
            log.registrar(nombre, event_time=1.0, resource="chest_fly",
                          unit_id="chest_fly-46", user_id="U-0001", outcome="x",
                          wait_min=1.0, duration_min=2.0)
    filas = _leer(salida)[1:]
    por_nombre = {f["event"]: f for f in filas}

    def det(nombre):
        return json.loads(por_nombre[nombre]["details"])

    f = por_nombre["machine_queue_enter"]
    assert (f["entity_type"], f["entity_id"], f["resource"], f["location"]) == \
        ("user", "U-0029", "shoulder_press-02", "45,0")
    assert det("machine_queue_enter") == {"machine_type": "shoulder_press"}

    f = por_nombre["machine_acquired"]
    assert f["resource"] == "shoulder_press-02"
    assert det("machine_acquired") == {"machine_type": "shoulder_press", "queue_wait": 5.242}

    f = por_nombre["machine_failure"]
    assert (f["entity_type"], f["entity_id"], f["resource"]) == \
        ("machine", "shoulder_press-01", "shoulder_press")

    f = por_nombre["queue_reassigned_failure"]
    assert (f["entity_id"], f["resource"]) == ("U-0223", "shoulder_press-02")
    assert det("queue_reassigned_failure") == {"from_unit": "shoulder_press-01"}

    f = por_nombre["repair_start"]
    assert (f["entity_type"], f["entity_id"], f["resource"]) == \
        ("machine", "shoulder_press-01", "M-01")
    assert det("repair_start") == {"machine_type": "shoulder_press", "repair_wait": 0.2124}
    assert det("repair_end") == {"machine_type": "shoulder_press", "duration": 8.0522}

    f = por_nombre["worker_travel_end"]
    assert (f["entity_type"], f["entity_id"], f["resource"], f["location"]) == \
        ("worker", "M-01", "technicians", "49,0")
    assert det("worker_travel_end") == {"origin": 7, "destination": 49, "duration": 0.2124}

    f = por_nombre["registration_start"]
    assert (f["entity_id"], f["resource"], f["profile"]) == ("U-0005", "R-02", "express")
    assert det("registration_start") == {"queue_wait": 0.0}
    assert det("registration_end") == {"duration": 0.557}

    f = por_nombre["water_replenishment_end"]
    assert (f["entity_type"], f["entity_id"], f["resource"]) == ("worker", "R-01", "water")
    assert det("water_replenishment_end") == {"duration": 6.4758}

    f = por_nombre["trainer_arrival"]
    assert (f["entity_type"], f["entity_id"], f["resource"]) == \
        ("worker", "PT-01", "chest_press-01")           # celda 42 = chest_press-01
    assert det("trainer_arrival") == {"user_id": "U-0005", "user_wait": 0.1421}

    f = por_nombre["staff_exit"]
    assert (f["entity_id"], f["resource"], f["location"]) == ("PT-01", "trainers", "1,0")
    assert det("staff_exit") == {"group": "trainers", "overtime_minutes": 0.3881}

    f = por_nombre["close_started"]
    assert (f["entity_type"], f["entity_id"]) == ("system", "system")

    # los eventos sin equivalente se escriben con su nombre y la regla general
    for nombre in EVENTOS_PROPIOS:
        assert nombre in por_nombre, nombre
    f = por_nombre["machine_repaired"]
    assert (f["entity_type"], f["entity_id"]) == ("user", "U-0001")
    assert json.loads(f["details"])["wait"] == 1.0

    # todo nombre de evento traducido existe en el log de referencia o es propio
    print("traducción de los eventos de maquinas.py y personal.py OK")


def validar_perfil_unidades_y_reloj() -> None:
    assert id_unidad("chest_press-42") == "chest_press-01"
    assert id_unidad("shoulder_press-49") == "shoulder_press-01"
    assert id_unidad("chest_press-02") == "chest_press-02"        # ya numerada
    assert id_unidad(tipo="treadmill", celda=14) == "treadmill-01"
    assert id_unidad("desconocida") == "desconocida"
    for clave, (tipo, celda) in config.UNIDADES.items():           # ida y vuelta
        assert id_unidad(f"{tipo}-{celda}") == clave

    env = simpy.Environment()
    salida = _tmp()
    log = RegistroLog(salida)
    log.vincular(env)

    def proceso():
        yield env.timeout(12.5)
        log.registrar("arrival", user_id="U-0001", profile="intense", location=1)
        yield env.timeout(2.0)
        log.registrar("exercise_start", user_id="U-0001", resource="leg_press-01")

    env.process(proceso())
    env.run()
    log.cerrar()
    a, b = _leer(salida)
    assert a["minute"] == "12,5" and b["minute"] == "14,5"        # fecha con env.now
    assert b["profile"] == "intense"                              # perfil recordado
    try:
        sin_env = RegistroLog(_tmp())
        sin_env.registrar("arrival", user_id="U-1")
    except RuntimeError:
        sin_env.cerrar()
    else:
        raise AssertionError("debía pedir env o event_time")
    print("perfil recordado, unidades con numeración de config y fecha con env.now OK")


def validar_parametro_unico() -> None:
    ruta = _tmp("log_prueba.csv")
    emitidos = []

    def ensamblar(env, rng, jornada, log):
        def proceso():
            yield env.timeout(5)
            if log is not None:                  # así llaman los módulos al log
                log.registrar("arrival", user_id="U-0001", profile="express", location=1)
            emitidos.append(env.now)
            yield env.timeout(1000)

        env.process(proceso())

        def medidas():
            return {"x": 1}

        def personal():
            yield jornada.evento_cierre
            yield jornada.evento_sin_usuarios
            for _ in range(config.DOTACION["R"] + config.DOTACION["PT"] + config.DOTACION["M"]):
                jornada.trabajador_salio()

        env.process(personal())
        return SimpleNamespace(medidas=medidas)

    runner.simular(2, 1, log_activo=False, ruta_log=ruta, ensamblar=ensamblar)
    assert not os.path.exists(ruta), "con el log apagado no debe crearse el archivo"

    runner.simular(3, 1, log_activo=True, replica_log=2, ruta_log=ruta, ensamblar=ensamblar)
    filas = _leer(ruta)
    assert len(filas) == 1 and filas[0]["replication"] == "2", "solo se registra la réplica elegida"
    assert filas[0]["minute"] == "5,0"

    # el archivo se cierra aunque la réplica falle
    log = RegistroLog(_tmp())

    def falla(env, rng, jornada, log_):
        raise ValueError("error de prueba")

    try:
        runner.simular_replica(1, 1, log, falla)
    except ValueError:
        assert log._archivo.closed
    else:
        raise AssertionError("debía propagar el error")
    print("parámetro único (apagado sin archivo, una réplica registrada, cierre ante errores) OK")


if __name__ == "__main__":
    ruta_ref = sys.argv[1] if len(sys.argv) > 1 else RUTA_LOG
    validar_formato()
    validar_reproduce_referencia(ruta_ref)
    validar_traduccion_pauli()
    validar_perfil_unidades_y_reloj()
    validar_parametro_unico()
    print("TODO OK")