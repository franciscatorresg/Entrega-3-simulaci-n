"""Muestreadores de las fuentes de aleatoriedad de Markov Fitness Club.

Este módulo contiene solo la lógica: todos los parámetros vienen de config.py.
Cada especificación del enunciado se guarda en config.py como una tupla
("familia", parámetros...) y aquí se convierte en una realización.

Parametrización (enunciado, Entrega 2):
    Gamma(k, theta)        forma y escala            -> rng.gamma(k, theta)
    Lognormal(mu, sigma)   media y desv. del log     -> rng.lognormal(mu, sigma)
    Weibull(k, lam)        forma y escala            -> lam * rng.weibull(k)
    LogLogistic(a, b)      forma y escala            -> b * (u / (1 - u)) ** (1 / a)
    BetaEsc(a, b; lo, hi)  Beta escalada a [lo, hi]  -> lo + (hi - lo) * Beta(a, b)
    Mix{w1: D1, w2: D2}    mezcla                    -> elige Di con prob. wi
    min{c, X}              limita X superiormente    -> min(c, X), masa puntual en c

Todas las funciones reciben el generador numpy.random.Generator de la réplica
como último argumento; este módulo no usa generadores globales.
"""
from __future__ import annotations

import math

import numpy as np
from scipy import integrate, stats

try:
    from . import config
except ImportError:  # permite ejecutar desde src/
    import config


# ---------------------------------------------------------------------------
# Muestreo genérico a partir de una especificación
# ---------------------------------------------------------------------------
def muestrear(spec, rng) -> float:
    """Una realización de la distribución descrita por spec."""
    familia = spec[0]
    if familia == "triangular":
        _, a, m, b = spec
        return float(rng.triangular(a, m, b))
    if familia == "gamma":
        _, k, theta = spec
        return float(rng.gamma(k, theta))
    if familia == "lognormal":
        _, mu, sigma = spec
        return float(rng.lognormal(mu, sigma))
    if familia == "weibull":
        _, k, lam = spec
        return float(lam * rng.weibull(k))
    if familia == "loglogistic":
        _, alfa, beta = spec
        u = rng.random()
        return float(beta * (u / (1.0 - u)) ** (1.0 / alfa))
    if familia == "betaesc":
        _, alfa, beta, a, b = spec
        return float(a + (b - a) * rng.beta(alfa, beta))
    if familia == "mix":
        _, componentes = spec
        u = rng.random()
        acumulado = 0.0
        for peso, sub in componentes:
            acumulado += peso
            if u < acumulado:
                return muestrear(sub, rng)
        return muestrear(componentes[-1][1], rng)  # error de redondeo
    if familia == "min":
        _, tope, sub = spec
        return min(float(tope), muestrear(sub, rng))
    raise ValueError(f"Familia de distribución desconocida: {familia!r}")


# ---------------------------------------------------------------------------
# Media teórica y función de distribución (para validar los muestreadores)
# ---------------------------------------------------------------------------
def cdf(spec, x: float) -> float:
    """Función de distribución F(x) de la especificación."""
    familia = spec[0]
    if familia == "triangular":
        _, a, m, b = spec
        return float(stats.triang.cdf(x, (m - a) / (b - a), loc=a, scale=b - a))
    if familia == "gamma":
        _, k, theta = spec
        return float(stats.gamma.cdf(x, k, scale=theta))
    if familia == "lognormal":
        _, mu, sigma = spec
        return float(stats.lognorm.cdf(x, sigma, scale=math.exp(mu)))
    if familia == "weibull":
        _, k, lam = spec
        return float(stats.weibull_min.cdf(x, k, scale=lam))
    if familia == "loglogistic":
        _, alfa, beta = spec
        return float(stats.fisk.cdf(x, alfa, scale=beta))
    if familia == "betaesc":
        _, alfa, beta, a, b = spec
        return float(stats.beta.cdf(x, alfa, beta, loc=a, scale=b - a))
    if familia == "mix":
        return sum(peso * cdf(sub, x) for peso, sub in spec[1])
    if familia == "min":
        _, tope, sub = spec
        return 1.0 if x >= tope else cdf(sub, x)
    raise ValueError(f"Familia de distribución desconocida: {familia!r}")


def media_teorica(spec) -> float:
    """Media exacta (o por integración numérica en los min{c, X})."""
    familia = spec[0]
    if familia == "triangular":
        _, a, m, b = spec
        return (a + m + b) / 3.0
    if familia == "gamma":
        _, k, theta = spec
        return k * theta
    if familia == "lognormal":
        _, mu, sigma = spec
        return math.exp(mu + sigma ** 2 / 2.0)
    if familia == "weibull":
        _, k, lam = spec
        return lam * math.gamma(1.0 + 1.0 / k)
    if familia == "loglogistic":
        _, alfa, beta = spec
        return beta * (math.pi / alfa) / math.sin(math.pi / alfa)  # alfa > 1
    if familia == "betaesc":
        _, alfa, beta, a, b = spec
        return a + (b - a) * alfa / (alfa + beta)
    if familia == "mix":
        return sum(peso * media_teorica(sub) for peso, sub in spec[1])
    if familia == "min":
        # E[min(c, X)] = integral de 0 a c de P(X > x) dx, con X >= 0
        _, tope, sub = spec
        valor, _ = integrate.quad(lambda x: 1.0 - cdf(sub, x), 0.0, tope)
        return valor
    raise ValueError(f"Familia de distribución desconocida: {familia!r}")


def masa_en_tope(spec) -> float | None:
    """P(X = c) cuando la especificación es min{c, X}; None en otro caso."""
    if spec[0] != "min":
        return None
    _, tope, sub = spec
    return 1.0 - cdf(sub, tope)


# ---------------------------------------------------------------------------
# Interfaz que usan los demás módulos
# ---------------------------------------------------------------------------
class Muestreo:
    """Muestreadores del simulador. No guarda estado: el rng se pasa siempre."""

    # Velocidades de desplazamiento [m/min], una realización por persona
    def velocidad_usuario(self, perfil: str, rng) -> float:
        return muestrear(config.VELOCIDAD_USUARIO[perfil], rng)

    def velocidad_recepcionista(self, rng) -> float:
        return muestrear(config.VELOCIDAD_PERSONAL["R"], rng)

    def velocidad_entrenador(self, rng) -> float:
        return muestrear(config.VELOCIDAD_PERSONAL["PT"], rng)

    def velocidad_tecnico(self, rng) -> float:
        return muestrear(config.VELOCIDAD_PERSONAL["M"], rng)

    # Duraciones [min]
    def duracion_registro(self, perfil: str, rng) -> float:
        return muestrear(config.DURACION_REGISTRO[perfil], rng)

    def duracion_fuerza(self, perfil: str, maquina: str, rng) -> float:
        grupo = config.GRUPO_EJERCICIO[maquina]
        return muestrear(config.DURACION_EJERCICIO[grupo][perfil], rng)

    def duracion_cardio(self, perfil: str, rng) -> float:
        return muestrear(config.DURACION_CARDIO[perfil], rng)

    def duracion_reposicion(self, punto: str, rng) -> float:
        """punto: 'agua' o 'toallas'."""
        return muestrear(config.DURACION_REPOSICION[punto], rng)

    def duracion_reparacion(self, tipo_maquina: str, rng) -> float:
        return muestrear(config.DURACION_REPARACION[tipo_maquina], rng)

    # Consumo de agua [L] tras un ejercicio; categoria: push, pull, legs, multifunction
    def consumo_agua(self, perfil: str, categoria: str, rng) -> float:
        return muestrear(config.CONSUMO_AGUA[perfil][categoria], rng)

    # Tipo de rutina (Tabla 22)
    def tipo_rutina(self, perfil: str, rng) -> str:
        probs = config.PROB_TIPO_RUTINA[perfil]
        tipos = list(probs)
        return tipos[int(rng.choice(len(tipos), p=[probs[t] for t in tipos]))]


MUESTREO = Muestreo()