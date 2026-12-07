"""Valida rutinas.py: frecuencias simuladas contra las Tablas 8, 12-15 y 22.

Uso desde la raíz del proyecto:  python3 -m src.validar_rutinas
"""
from collections import Counter

import numpy as np

try:
    from . import config
    from .distribuciones import MUESTREO
    from .rutinas import construir_rutina, EJERCICIOS_CATEGORIA
except ImportError:
    import config
    from distribuciones import MUESTREO
    from rutinas import construir_rutina, EJERCICIOS_CATEGORIA

N = 40_000


def revisar(nombre, simulado, teorico, errores, n):
    """OK si la diferencia está dentro de 4 errores estándar de una proporción."""
    ok = abs(simulado - teorico) <= 4 * (teorico * (1 - teorico) / n) ** 0.5
    if not ok:
        errores.append(nombre)
    print(f"  {'OK ' if ok else 'ERR'} {nombre:<45} sim={simulado:.3f}  teo={teorico:.3f}")


def main():
    rng = np.random.default_rng(123)
    errores = []
    for perfil in config.PERFILES:
        print(f"\nPerfil {perfil}")
        rutinas = [construir_rutina(perfil, rng, MUESTREO) for _ in range(N)]
        # Estructura: sin repetidos, tamaño 3 o 4 más la polea, polea al final
        for r in rutinas:
            maqs = [e.maquina for e in r.ejercicios]
            assert len(maqs) == len(set(maqs)), maqs
            assert len(maqs) == (3 if r.tipo in EJERCICIOS_CATEGORIA else 4) + r.polea
            assert ("cable" in maqs) == r.polea and (not r.polea or maqs[-1] == "cable")
        # Tabla 22
        cuenta = Counter(r.tipo for r in rutinas)
        for t, p in config.PROB_TIPO_RUTINA[perfil].items():
            revisar(f"tipo {t}", cuenta[t] / N, p, errores, N)
        # Tabla 14 y Tabla 8
        for t in config.TIPOS_RUTINA:
            sub = [r for r in rutinas if r.tipo == t]
            revisar(f"polea | {t}", np.mean([r.polea for r in sub]),
                    config.PROB_POLEA[t][perfil], errores, len(sub))
        revisar("cardio", np.mean([r.cardio_planificado for r in rutinas]),
                config.PROB_CARDIO[perfil], errores, N)
        # Tabla 15
        for m in ("chest_press", "leg_press", "cable"):
            flags = [e.asistencia for r in rutinas for e in r.ejercicios if e.maquina == m]
            revisar(f"asistencia {m}", np.mean(flags), config.PROB_ASISTENCIA[m][perfil], errores, len(flags))
        # Tabla 12 (tren superior)
        sup = [r for r in rutinas if r.tipo == "upper_body"]
        revisar("tren sup.: chest_press en la rutina",
                np.mean([any(e.maquina == "chest_press" for e in r.ejercicios) for r in sup]),
                config.PROB_EMPUJE_PRINCIPAL["chest_press"], errores, len(sup))
        revisar("tren sup.: lat_pulldown en la rutina",
                np.mean([any(e.maquina == "lat_pulldown" for e in r.ejercicios) for r in sup]),
                config.PROB_JALON_PRINCIPAL["lat_pulldown"], errores, len(sup))
        # Tabla 13 (cuerpo completo): leg_press está si sale como piernas (0,70) o como
        # complemento: P(no piernas=leg_press) * P(compl.=legs) * 1/2
        full = [r for r in rutinas if r.tipo == "full_body"]
        revisar("cuerpo comp.: leg_press en la rutina",
                np.mean([any(e.maquina == "leg_press" for e in r.ejercicios) for r in full]),
                0.70 + 0.30 * 0.40 * 0.5, errores, len(full))
    print("\nResultado:", "TODO OK" if not errores else f"{len(errores)} diferencias: {errores}")


if __name__ == "__main__":
    main()