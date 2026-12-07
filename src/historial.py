"""Historiales de variables de estado y promedios ponderados por tiempo.

Una variable de estado (ocupación, largo de cola, estado de una máquina, stock)
cambia solo en los eventos. Su historial es la lista de pares (t, valor): el
valor vale desde t hasta el siguiente par. Con eso, un promedio ponderado por
tiempo sobre [0, T] es exactamente la integral de una función escalonada,

    media = (1/T) * suma_i  f(v_i) * (t_{i+1} - t_i),   con t_{ultimo+1} = T,

y no el promedio simple de los valores observados en los eventos.

Las funciones de este módulo aceptan cualquier lista de pares (t, valor), por
lo que sirven también para los `historial_estado` de máquinas y trabajadores,
cuyos valores son textos: basta pasar f o pred que los conviertan.
Los instantes posteriores a T se ignoran y el último valor se mantiene hasta T.
"""
from __future__ import annotations

from typing import Any, Callable, Sequence


def integral(puntos: Sequence[tuple[float, Any]], T: float,
             f: Callable[[Any], float] | None = None) -> float:
    """Integral de f(valor) sobre [0, T] de la función escalonada."""
    total = 0.0
    for i, (t, valor) in enumerate(puntos):
        inicio = max(t, 0.0)
        fin = puntos[i + 1][0] if i + 1 < len(puntos) else T
        fin = min(fin, T)
        if fin > inicio:
            total += (valor if f is None else f(valor)) * (fin - inicio)
    return total


def media(puntos: Sequence[tuple[float, Any]], T: float,
          f: Callable[[Any], float] | None = None) -> float:
    """Promedio ponderado por tiempo de f(valor) sobre [0, T]."""
    return integral(puntos, T, f) / T


def tiempo_donde(puntos: Sequence[tuple[float, Any]],
                 pred: Callable[[Any], bool], T: float) -> float:
    """Tiempo total en [0, T] durante el cual pred(valor) es verdadero."""
    return integral(puntos, T, lambda v: 1.0 if pred(v) else 0.0)


def episodios_a_cero(puntos: Sequence[tuple[float, Any]], T: float) -> int:
    """Cantidad de instantes t en (0, T] en que el valor pasa de positivo a cero."""
    n = 0
    for (_, anterior), (t, valor) in zip(puntos[:-1], puntos[1:]):
        if 0 < t <= T and anterior > 0 and valor == 0:
            n += 1
    return n


class Historial:
    """Historial (t, valor) de una variable de estado."""

    def __init__(self, valor_inicial: Any, t0: float = 0.0):
        self.puntos: list[tuple[float, Any]] = [(t0, valor_inicial)]

    @property
    def valor_actual(self) -> Any:
        return self.puntos[-1][1]

    def registrar(self, t: float, valor: Any) -> None:
        """Registra un cambio de valor en el instante t (si el valor cambió)."""
        if t < self.puntos[-1][0]:
            raise ValueError("Los instantes del historial deben ser no decrecientes.")
        if valor != self.puntos[-1][1]:
            self.puntos.append((t, valor))

    def integral(self, T: float, f=None) -> float:
        return integral(self.puntos, T, f)

    def media(self, T: float, f=None) -> float:
        return media(self.puntos, T, f)

    def tiempo_donde(self, pred, T: float) -> float:
        return tiempo_donde(self.puntos, pred, T)

    def episodios_a_cero(self, T: float) -> int:
        return episodios_a_cero(self.puntos, T)