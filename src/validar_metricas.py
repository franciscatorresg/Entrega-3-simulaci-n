"""Validación de metricas.py contra la réplica 1 de referencia.

El log de referencia (log_referencia_eventos.csv) es la réplica 1 de
referencia_50.csv. Aquí se reconstruyen desde el log los datos de esa réplica
(usuarios y ocupación), se calculan las medidas con metricas.py y se comparan
con la fila 1 de referencia_50.csv.

Ejecución desde la carpeta raíz del proyecto:
    python -m src.validar_metricas
    python -m src.validar_metricas ruta/al/log.csv ruta/a/referencia_50.csv
"""
from __future__ import annotations

import json
import math
import sys
from types import SimpleNamespace

import pandas as pd

try:
    from . import config, metricas
    from .historial import Historial
except ImportError:  # permite ejecutar desde src/
    import config
    import metricas
    from historial import Historial

RUTA_LOG = "datos/log_referencia_eventos.csv"
RUTA_REFERENCIA = "datos/referencia_50.csv"


def _leer(ruta: str) -> pd.DataFrame:
    return pd.read_csv(ruta, sep=";", decimal=",", encoding="utf-8-sig")


def _fusionar(intervalos):
    """Une intervalos (inicio, fin) que se solapan o se tocan."""
    fusion = []
    for ini, fin in sorted(intervalos):
        if fusion and ini <= fusion[-1][1] + 1e-9:
            fusion[-1][1] = max(fusion[-1][1], fin)
        else:
            fusion.append([ini, fin])
    return fusion


def _historial_ocupado(intervalos, ocupado, libre="libre"):
    puntos = [(0.0, libre)]
    for ini, fin in _fusionar(intervalos):
        puntos += [(ini, ocupado), (fin, libre)]
    return puntos


def datos_desde_log(log: pd.DataFrame) -> metricas.DatosReplica:
    """Reconstruye todos los datos de la réplica a partir de sus eventos."""
    T = config.T_CIERRE
    usuarios: dict[str, SimpleNamespace] = {}
    ocupacion = Historial(0, 0.0)
    n = 0

    # tanda B
    sostiene: dict[str, tuple[str, float]] = {}      # usuario -> (unidad, t toma)
    ocupada_int: dict[str, list] = {u: [] for u in config.UNIDADES}
    efectivo = {u: 0.0 for u in config.UNIDADES}
    inicio_efectivo: dict[tuple[str, str], float] = {}
    fuera_int: dict[str, list] = {u: [] for u in config.UNIDADES}
    t_falla: dict[str, float] = {}
    fallas = []
    en_cola: dict[str, str] = {}                      # usuario -> tipo en cola
    cola_n = {t: 0 for t in set(tipo for tipo, _ in config.UNIDADES.values())}
    colas = {t: [(0.0, 0)] for t in cola_n}
    trab_int: dict[str, list] = {}
    t_salida_trab: dict[str, float] = {}
    esperas_ent = []
    stock = {"agua": [(0.0, 1)], "toallas": [(0.0, 1)]}   # 0 = sin stock, 1 = con stock
    litros = 0.0
    toallas = 0.0
    inicio_reg: dict[str, tuple[str, float]] = {}
    inicio_rep: dict[str, float] = {}
    inicio_viaje: dict[str, float] = {}
    inicio_asist: dict[str, float] = {}               # trabajador -> t llegada
    inicio_rep_maq: dict[str, tuple[str, float]] = {}

    def soltar(usuario: str, t: float):
        if usuario in sostiene:
            unidad, t0 = sostiene.pop(usuario)
            ocupada_int[unidad].append((t0, t))

    def salir_de_cola(usuario: str, t: float):
        if usuario in en_cola:
            tipo = en_cola.pop(usuario)
            cola_n[tipo] -= 1
            colas[tipo].append((t, cola_n[tipo]))

    asistidos: dict[str, tuple[str, float]] = {}       # usuario -> (entrenador, t llegada)

    for e in log.sort_values("event_seq").itertuples():
        det = json.loads(e.details) if isinstance(e.details, str) else {}
        ev, t = e.event, e.minute
        if ev == "arrival":
            usuarios[e.entity_id] = SimpleNamespace(
                perfil=e.profile, t_llegada=t, admitido=False, t_salida=None,
                espera_recepcion=0.0, espera_maquina=0.0, espera_asistencia=0.0,
                espera_cardio=0.0, espera_agua=0.0, espera_toallas=0.0,
                n_ejercicios=det["planned_exercises"], n_completados=0,
                n_omitidos=0, n_pendientes=0,
                cardio_planificado=det["cardio_planned"], cardio_completado=False,
                insatisfaccion=1.0,   # rechazado: D_i = 1
            )
        elif ev == "admission":
            usuarios[e.entity_id].admitido = True
            n += 1
            ocupacion.registrar(t, n)
        elif ev == "exit":
            u = usuarios[e.entity_id]
            u.t_salida = t
            u.espera_recepcion = det["wait_reception"]
            u.espera_maquina = det["wait_machine"]
            u.espera_asistencia = det["wait_assistance"]
            u.espera_cardio = det["wait_cardio"]
            u.espera_agua = det["water_wait"]
            u.espera_toallas = det["towel_wait"]
            u.n_completados = det["completed"]
            u.n_omitidos = det["omitted"]
            u.n_pendientes = det["planned"] - det["completed"] - det["omitted"]
            u.cardio_completado = det["cardio_completed"]
            u.insatisfaccion = det["dissatisfaction"]
            soltar(e.entity_id, t)
            salir_de_cola(e.entity_id, t)
            n -= 1
            ocupacion.registrar(t, n)

        # --- máquinas y colas
        elif ev == "machine_queue_enter":
            salir_de_cola(e.entity_id, t)
            tipo = det["machine_type"]
            en_cola[e.entity_id] = tipo
            cola_n[tipo] += 1
            colas[tipo].append((t, cola_n[tipo]))
        elif ev == "machine_acquired":
            salir_de_cola(e.entity_id, t)
            sostiene[e.entity_id] = (e.resource, t)
        elif ev in ("exercise_postponed", "exercise_omitted"):
            salir_de_cola(e.entity_id, t)
        elif ev == "exercise_pending":
            salir_de_cola(e.entity_id, t)
            soltar(e.entity_id, t)
        elif ev == "user_travel_start":
            salir_de_cola(e.entity_id, t)      # abandono silencioso de la cola
        elif ev in ("exercise_start", "cardio_start"):
            inicio_efectivo[(e.entity_id, e.resource)] = t
            if ev == "exercise_start" and det.get("assistance") and e.entity_id in asistidos:
                pass
        elif ev in ("exercise_end", "cardio_end"):
            efectivo[e.resource] += t - inicio_efectivo.pop((e.entity_id, e.resource))
            soltar(e.entity_id, t)
            if e.entity_id in asistidos:
                trabajador, t0 = asistidos.pop(e.entity_id)
                trab_int.setdefault(trabajador, []).append((t0, t))
        elif ev == "machine_failure":
            t_falla[e.entity_id] = t
        elif ev == "repair_start":
            inicio_rep_maq[e.entity_id] = (e.resource, t)
            trab_int.setdefault(e.resource, [])
        elif ev == "repair_end":
            trabajador, t_ini = inicio_rep_maq.pop(e.entity_id)
            trab_int[trabajador].append((t_ini, t))
            tipo = config.UNIDADES[e.entity_id][0]
            fallas.append(SimpleNamespace(tipo=tipo, t_falla=t_falla.pop(e.entity_id),
                                          t_ini_rep=t_ini, t_fin_rep=t))
            fuera_int[e.entity_id].append((fallas[-1].t_falla, t))

        # --- personal
        elif ev == "worker_travel_start":
            inicio_viaje[e.entity_id] = t
        elif ev == "worker_travel_end":
            trab_int.setdefault(e.entity_id, []).append((inicio_viaje.pop(e.entity_id), t))
        elif ev == "registration_start":
            inicio_reg[e.entity_id] = (e.resource, t)
        elif ev == "registration_end":
            trabajador, t0 = inicio_reg.pop(e.entity_id)
            trab_int.setdefault(trabajador, []).append((t0, t))
            toallas += det["towels"]
        elif ev in ("water_replenishment_start", "towels_replenishment_start"):
            inicio_rep[e.entity_id] = t
        elif ev in ("water_replenishment_end", "towels_replenishment_end"):
            t0 = inicio_rep.pop(e.entity_id)
            fin_trabajo = t - 0.0
            # el trabajo termina al iniciar el viaje de regreso; ese viaje ya está
            # registrado como desplazamiento, así que se une al intervalo
            trab_int.setdefault(e.entity_id, []).append((t0, fin_trabajo))
        elif ev == "trainer_arrival":
            asistidos[det["user_id"]] = (e.entity_id, t)
            esperas_ent.append(det["user_wait"])
        elif ev == "water_pickup_end":
            litros += det["amount"]
        elif ev == "towels_pickup_end":
            toallas += det["amount"]
        elif ev in ("water_stockout", "towels_stockout"):
            # solo importan los períodos sin stock: el nivel exacto no se reconstruye
            stock["agua" if ev.startswith("water") else "toallas"].append((t, 0))
        elif ev in ("water_stockout_end", "towels_stockout_end"):
            stock["agua" if ev.startswith("water") else "toallas"].append((t, 1))
        elif ev == "staff_exit":
            t_salida_trab[e.entity_id] = t

    unidades = []
    for unidad, (tipo, _celda) in config.UNIDADES.items():
        pts = [(0.0, "libre")]
        eventos = ([(a, "ocupada", b) for a, b in ocupada_int[unidad]]
                   + [(a, "fuera_servicio", b) for a, b in fuera_int[unidad]])
        for ini, estado, fin in sorted(eventos):
            pts += [(ini, estado), (fin, "libre")]
        unidades.append(SimpleNamespace(tipo=tipo, historial_estado=pts,
                                        tiempo_efectivo=efectivo[unidad]))

    trabajadores = []
    for w, t_sal in t_salida_trab.items():
        trabajadores.append(SimpleNamespace(
            grupo=w.split("-")[0],
            historial_estado=_historial_ocupado(trab_int.get(w, []), "ocupado"),
            t_salida=t_sal))

    # ocupación en T: último valor registrado hasta T
    n_cierre = [v for tt, v in ocupacion.puntos if tt <= T][-1]
    t_post = max(0.0, max(t_salida_trab.values()) - T)

    return metricas.DatosReplica(
        usuarios=list(usuarios.values()), ocupacion=ocupacion,
        unidades=unidades, colas=colas, trabajadores=trabajadores,
        esperas_entrenador=esperas_ent,
        stock_agua=stock["agua"], stock_toallas=stock["toallas"],
        litros_entregados=litros, toallas_entregadas=toallas,
        fallas=fallas, n_cierre=n_cierre, t_post=t_post)


def comparar(calculadas: dict, referencia: pd.Series) -> bool:
    print(f"{'medida':36s} {'calculada':>12s} {'referencia':>12s}  resultado")
    todo_ok = True
    for nombre, valor in calculadas.items():
        ref = referencia[nombre]
        if valor is None or pd.isna(ref):
            ok = valor is None and pd.isna(ref)
        else:
            ok = math.isclose(valor, ref, rel_tol=1e-4, abs_tol=1e-4)
        todo_ok &= ok
        v = "NA" if valor is None else f"{valor:.6f}"
        r = "NA" if pd.isna(ref) else f"{ref:.6f}"
        print(f"{nombre:36s} {v:>12s} {r:>12s}  {'OK' if ok else 'REVISAR'}")
    return todo_ok


def validar_na() -> bool:
    """Los indicadores sin denominador valen None, y los conteos valen cero."""
    vacio = metricas.DatosReplica(usuarios=[], ocupacion=Historial(0, 0.0))
    m = metricas.calcular_medidas_desde_datos(vacio)
    ok = (m["arrivals"] == 0 and m["rejection_rate"] is None
          and m["mean_stay"] is None and m["omitted_exercises"] == 0
          and m["routine_completion_rate_express"] is None
          and m["mean_occupancy"] == 0.0)
    print(f"\nNA sin observaciones: {'OK' if ok else 'REVISAR'}")
    return ok


if __name__ == "__main__":
    ruta_log = sys.argv[1] if len(sys.argv) > 1 else RUTA_LOG
    ruta_ref = sys.argv[2] if len(sys.argv) > 2 else RUTA_REFERENCIA
    fila1 = _leer(ruta_ref).query("replication == 1").iloc[0]
    datos = datos_desde_log(_leer(ruta_log))
    resultados = [
        comparar(metricas.calcular_medidas_desde_datos(datos), fila1),
        validar_na(),
    ]
    print("\nTODO OK" if all(resultados) else "\nHAY MEDIDAS A REVISAR")