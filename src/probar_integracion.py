
import simpy

from src.maquinas import SistemaMaquinas
from src.personal import SistemaPersonal


# --------------------------------------------------
# Componentes controlados para la prueba.
# --------------------------------------------------

class RNGPrueba:
    def random(self):
        # Fuerza la falla al finalizar el uso.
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
        return 5.0


# --------------------------------------------------
# 1. Crear los sistemas.
# --------------------------------------------------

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
    prob_falla={"treadmill": 1.0},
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

# Conectar el sistema de técnicos con las máquinas.
maquinas.tecnicos = personal


# --------------------------------------------------
# 2. Preparar el usuario y la máquina.
# --------------------------------------------------

class UsuarioPrueba:
    def __init__(self, user_id):
        self.user_id = user_id


usuario = UsuarioPrueba("U-001")
unidad = maquinas.unidades_tipo("treadmill")[0]

# Lista donde guardaremos el resultado del uso.
resultados_uso = []


# --------------------------------------------------
# 3. Simular el uso de la máquina.
# --------------------------------------------------

def escenario():
    solicitud = maquinas.crear_solicitud(
        usuario=usuario,
        tipo="treadmill",
        celda_origen=7,
    )

    resultado = yield solicitud.evento_asignacion
    maquina_asignada = resultado[0]

    assert maquina_asignada is unidad
    assert unidad.estado == "ocupada"

    print(f"t={env.now}: máquina asignada al usuario")

    # El usuario utiliza la máquina durante 10 minutos.
    yield env.timeout(10)

    resultado_uso = maquinas.finalizar_uso(
        unidad,
        usuario,
        uso_efectivo=True,
    )

    # Guardar el resultado para comprobarlo al final.
    resultados_uso.append(resultado_uso)

    print(
        f"t={env.now}: uso finalizado; "
        f"resultado={resultado_uso}"
    )
    print(f"t={env.now}: estado máquina={unidad.estado}")
    print(
        f"t={env.now}: solicitudes de reparación="
        f"{len(personal.cola_reparaciones.items)}"
    )


env.process(escenario())

# Ejecutar hasta después de terminar la reparación.
env.run(until=20)


# --------------------------------------------------
# 4. Verificar los resultados.
# --------------------------------------------------

tecnico = personal.tecnicos[0]

print("\n--- RESULTADOS ---")
print("Historial máquina:", unidad.historial_estado)
print("Historial técnico:", tecnico.historial_estado)
print("Estado final máquina:", unidad.estado)
print("Estado final técnico:", tecnico.estado)

assert resultados_uso == ["fallo"], (
    f"Resultado inesperado: {resultados_uso}"
)

assert unidad.estado == "libre", (
    f"La máquina debería estar libre, pero está {unidad.estado}"
)

assert any(
    estado == "fuera_servicio"
    for _, estado in unidad.historial_estado
), "La máquina no registró la falla."

assert any(
    estado == "libre" and tiempo >= 15
    for tiempo, estado in unidad.historial_estado
), "La máquina no volvió a estar libre después de repararse."

assert tecnico.estado == "libre", (
    f"El técnico debería estar libre, pero está {tecnico.estado}"
)

print("\nPRUEBA DE INTEGRACIÓN SUPERADA")
