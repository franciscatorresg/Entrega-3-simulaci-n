"""Tipos comunes para las solicitudes entre subsistemas."""

from dataclasses import dataclass
from typing import Any


@dataclass
class ResultadoSolicitud:
    """Resultado de una solicitud de un recurso."""

    estado: str
    recurso: Any = None
    espera_min: float = 0.0
    motivo: str | None = None

    @property
    def concedida(self) -> bool:
        return self.estado == "concedida"


def registrar_evento(log, event_type: str, **campos) -> None:
    """Registra un evento si se proporcionó un logger."""
    if log is None:
        return

    log.registrar(event_type, **campos)