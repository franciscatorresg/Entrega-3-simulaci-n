"""Validación de los muestreadores: media simulada contra media teórica.

Para cada especificación de config.py se generan N realizaciones y se compara
la media muestral con la teórica mediante el estadístico
z = (media simulada - media teórica) / (desv. estándar muestral / sqrt(N)).
Con N grande, |z| < 4 indica coincidencia. En las especificaciones min{c, X}
se compara además la masa puntual en el tope.

También se verifica la Tabla 21 (387,41 llegadas esperadas por jornada), las
frecuencias de la Tabla 22 y la reproducibilidad con la misma semilla.

Ejecución desde la carpeta raíz del proyecto:
    python -m src.validar_distribuciones
"""
from __future__ import annotations

import numpy as np

try:
    from . import config
    from .distribuciones import MUESTREO, masa_en_tope, media_teorica, muestrear
except ImportError:  # permite ejecutar desde src/
    import config
    from distribuciones import MUESTREO, masa_en_tope, media_teorica, muestrear

N_MUESTRAS = 200_000
SEMILLA = 12345
UMBRAL_Z = 4.0


def especificaciones() -> dict:
    """Todas las especificaciones de config.py, con un nombre descriptivo."""
    specs = {}
    for perfil, spec in config.VELOCIDAD_USUARIO.items():
        specs[f"velocidad usuario / {perfil}"] = spec
    for grupo, spec in config.VELOCIDAD_PERSONAL.items():
        specs[f"velocidad personal / {grupo}"] = spec
    for perfil, spec in config.DURACION_REGISTRO.items():
        specs[f"registro / {perfil}"] = spec
    for grupo, por_perfil in config.DURACION_EJERCICIO.items():
        for perfil, spec in por_perfil.items():
            specs[f"ejercicio {grupo} / {perfil}"] = spec
    for perfil, spec in config.DURACION_CARDIO.items():
        specs[f"cardio / {perfil}"] = spec
    for punto, spec in config.DURACION_REPOSICION.items():
        specs[f"reposición / {punto}"] = spec
    for maquina, spec in config.DURACION_REPARACION.items():
        specs[f"reparación / {maquina}"] = spec
    for perfil, por_cat in config.CONSUMO_AGUA.items():
        for categoria, spec in por_cat.items():
            specs[f"consumo agua / {perfil} / {categoria}"] = spec
    return specs


def validar_medias(n: int = N_MUESTRAS, semilla: int = SEMILLA) -> bool:
    rng = np.random.default_rng(semilla)
    print(f"{'especificación':38s} {'teórica':>9s} {'simulada':>9s} {'z':>7s} "
          f"{'masa tope teo/sim':>18s}  resultado")
    todo_ok = True
    for nombre, spec in especificaciones().items():
        x = np.array([muestrear(spec, rng) for _ in range(n)])
        teorica = media_teorica(spec)
        z = (x.mean() - teorica) / (x.std(ddof=1) / np.sqrt(n))
        masa = masa_en_tope(spec)
        texto_masa = "-"
        ok = abs(z) < UMBRAL_Z
        if masa is not None:
            simulada = float(np.mean(x >= spec[1]))
            texto_masa = f"{masa:.4f}/{simulada:.4f}"
            ee = np.sqrt(masa * (1 - masa) / n)
            ok = ok and abs(simulada - masa) < UMBRAL_Z * ee
        todo_ok &= ok
        print(f"{nombre:38s} {teorica:9.4f} {x.mean():9.4f} {z:7.2f} "
              f"{texto_masa:>18s}  {'OK' if ok else 'REVISAR'}")
    return todo_ok


def validar_llegadas() -> bool:
    esperadas = sum(
        t * (fin - ini) / 60
        for tasas in config.TASAS_LLEGADA.values()
        for t, (ini, fin) in zip(tasas, config.BLOQUES_LLEGADA)
    )
    ok = abs(esperadas - 387.41) < 1e-6
    print(f"\nLlegadas esperadas por jornada (Tabla 21): {esperadas:.2f} "
          f"{'OK' if ok else 'REVISAR'}")
    return ok


def validar_rutinas(n: int = 100_000, semilla: int = SEMILLA) -> bool:
    rng = np.random.default_rng(semilla)
    print("\nFrecuencias del tipo de rutina (Tabla 22), diferencia máxima:")
    todo_ok = True
    for perfil, probs in config.PROB_TIPO_RUTINA.items():
        conteo = {t: 0 for t in probs}
        for _ in range(n):
            conteo[MUESTREO.tipo_rutina(perfil, rng)] += 1
        dif = max(abs(conteo[t] / n - p) for t, p in probs.items())
        ok = dif < 0.01
        todo_ok &= ok
        print(f"  {perfil:9s} {dif:.4f} {'OK' if ok else 'REVISAR'}")
    return todo_ok


def validar_reproducibilidad() -> bool:
    def serie(semilla):
        rng = np.random.default_rng(semilla)
        return [
            MUESTREO.duracion_fuerza("standard", "chest_press", rng),
            MUESTREO.duracion_reparacion("cable", rng),
            MUESTREO.duracion_registro("express", rng),
            MUESTREO.tipo_rutina("flexible", rng),
        ]
    ok = serie(7) == serie(7) and serie(7) != serie(8)
    print(f"\nReproducibilidad con la misma semilla: {'OK' if ok else 'REVISAR'}")
    return ok


if __name__ == "__main__":
    resultados = [
        validar_medias(),
        validar_llegadas(),
        validar_rutinas(),
        validar_reproducibilidad(),
    ]
    print("\nTODO OK" if all(resultados) else "\nHAY ELEMENTOS A REVISAR")