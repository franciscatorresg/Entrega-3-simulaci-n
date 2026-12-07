"""Validación de geometria.py e historial.py.

1. Distancias calculadas a mano.
2. Historiales con integrales calculadas a mano.
3. Opcional: comparación de todos los traslados del log de referencia
   (distancia y duración de cada evento *_travel_start).

Ejecución desde la carpeta raíz del proyecto:
    python -m src.validar_geometria_historial
    python -m src.validar_geometria_historial ruta/al/log_referencia_eventos.csv
"""
from __future__ import annotations

import json
import math
import sys

try:
    from . import config, geometria
    from .historial import Historial, episodios_a_cero, media, tiempo_donde
except ImportError:  # permite ejecutar desde src/
    import config
    import geometria
    from historial import Historial, episodios_a_cero, media, tiempo_donde


def validar_geometria() -> None:
    lado = config.LADO_CELDA_M
    # misma fila: Manhattan = Euclidiana
    assert math.isclose(geometria.distancia(1, 6), 5 * lado)
    assert math.isclose(geometria.distancia(1, 7), 6 * lado)
    # una fila y una columna: 0,7 * 2L + 0,3 * L * raiz(2)
    esperada = 0.7 * 2 * lado + 0.3 * lado * math.sqrt(2)
    assert math.isclose(geometria.distancia(1, 9), esperada)
    assert geometria.distancia(5, 5) == 0.0
    assert math.isclose(geometria.distancia(3, 40), geometria.distancia(40, 3))
    assert math.isclose(geometria.tiempo_desplazamiento(1, 6, 50.0), 12.5 / 50.0)
    ruta = config.RUTA_SALIDA_SALA
    assert math.isclose(
        geometria.tiempo_ruta(ruta, 60.0),
        sum(geometria.distancia(a, b) for a, b in zip(ruta[:-1], ruta[1:])) / 60.0,
    )
    print("geometría: distancias a mano OK")


def validar_historial() -> None:
    h = Historial(0)
    for t, v in [(10, 2), (10, 3), (20, 0), (30, 4), (1000, 9)]:
        h.registrar(t, v)
    # 0 en [0,10), 3 en [10,20), 0 en [20,30), 4 en [30,900]
    assert math.isclose(h.integral(900), 3 * 10 + 4 * 870)
    assert math.isclose(h.media(900), (3 * 10 + 4 * 870) / 900)
    assert math.isclose(h.tiempo_donde(lambda v: v == 0, 900), 20)
    assert h.episodios_a_cero(900) == 1
    estados = [(0, "libre"), (5, "ocupada"), (12, "fuera_servicio"), (30, "libre")]
    assert math.isclose(tiempo_donde(estados, lambda s: s == "fuera_servicio", 20), 8)
    assert math.isclose(
        media(estados, 40, lambda s: 1.0 if s == "ocupada" else 0.0), 7 / 40
    )
    assert episodios_a_cero([(0, 5), (7, 0), (9, 3), (12, 0)], 10) == 1
    print("historial: integrales a mano OK")


def comparar_con_log(ruta_csv: str) -> None:
    import pandas as pd
    log = pd.read_csv(ruta_csv, sep=";", decimal=",", encoding="utf-8-sig")
    viajes = log[log.event.isin(["user_travel_start", "worker_travel_start"])]
    max_dist = max_dur = 0.0
    for detalle in viajes.details:
        x = json.loads(detalle)
        d = geometria.distancia(x["origin"], x["destination"])
        t = geometria.tiempo_desplazamiento(
            x["origin"], x["destination"], x["speed_m_per_min"])
        max_dist = max(max_dist, abs(d - x["distance_m"]))
        max_dur = max(max_dur, abs(t - x["duration"]))
    assert max_dist < 1e-3 and max_dur < 1e-3
    print(f"log de referencia: {len(viajes)} traslados, dif. máx. distancia "
          f"{max_dist:.5f} m y duración {max_dur:.5f} min OK")


if __name__ == "__main__":
    validar_geometria()
    validar_historial()
    if len(sys.argv) > 1:
        comparar_con_log(sys.argv[1])
    print("TODO OK")