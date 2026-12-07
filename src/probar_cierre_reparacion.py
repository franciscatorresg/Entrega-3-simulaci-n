
import simpy

from src.maquinas import SistemaMaquinas
from src.personal import SistemaPersonal


class RNGPrueba:
    def random(self):
        return 0.0


class GeometriaPrueba:
    def tiempo_desplazamiento(self, origen, destino, velocidad):
        return 0.0


class MuestreoPrueba:
    def velocidad_recepcionista(self, rng):
        return 1.0

    def velocidad_entrenador(self, rng):
        return 1.0

    def velocidad_tecnico(self, rng):
        return 1.0

    def duracion_registro(self, perfil, rng):
        return 1.0

    def duracion_reposicion(self, punto, rng):
        return 1.0

    def duracion_reparacion(self, tipo_maquina, rng):
        return 20.0


# 1. Crear sistemas.
env = simpy.Environment()
rng = RNGPrueba()
geometria = GeometriaPrueba()
muestreo = MuestreoPrueba()

maquinas = SistemaMaquinas(
    env=env,
    rng=rng,
    geometria=geometria,
    muestreo=muestreo,
    celdas_por_tipo={"treadmill": [14]},
    prob_falla={"treadmill": 0.0},
    tiempo_cierre=900,
)

personal = SistemaPersonal(
    env=env,
    rng=rng,
    geometria=geometria,
    muestreo=muestreo,
    sistema_maquinas=maquinas,
    n_recepcionistas=1,
    n_entrenadores=0,
    n_tecnicos=1,
    tiempo_cierre=900,
    limite_admision=840,
)

maquinas.tecnicos = personal

unidad = maquinas.unidades_tipo("treadmill")[0]

# La máquina comienza averiada.
unidad.cambiar_estado(env.now, "fuera_servicio")

# Preparar el evento de cierre.
cierre = env.event()
personal.iniciar_cierre(cierre)


def escenario():
    # Esperar hasta las 21:50.
    yield env.timeout(890)

    # Solicitar la reparación: tardará 20 minutos,
    # por lo que finalizará a las 22:10.
    personal.solicitar_reparacion(unidad)
    print(f"t={env.now}: reparación solicitada")

    # Esperar hasta las 22:00 y activar el cierre.
    yield env.timeout(10)
    cierre.succeed()
    print(f"t={env.now}: cierre activado")


env.process(escenario())

# Ejecutar más allá de las 22:10 para comprobar la salida.
env.run(until=925)

tecnico = personal.tecnicos[0]

print("\n--- RESULTADOS ---")
print("Historial máquina:", unidad.historial_estado)
print("Historial técnico:", tecnico.historial_estado)
print("Estado final máquina:", unidad.estado)
print("Estado final técnico:", tecnico.estado)
print("Hora salida técnico:", tecnico.hora_salida)

# Comprobaciones.
assert unidad.estado == "fuera_servicio", (
    "La máquina no debería quedar disponible hoy."
)

assert tecnico.estado == "fuera", (
    "El técnico debería haber salido del gimnasio."
)

assert tecnico.hora_salida >= 900, (
    "El técnico salió antes del cierre."
)

assert unidad.estado == "fuera_servicio"

print("\nPRUEBA DE CIERRE CON REPARACIÓN SUPERADA")

