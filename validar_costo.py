
"""
Validación del costo operacional total C_tot.
Ejecutar desde la carpeta raíz del repositorio.
"""

from pathlib import Path
import pandas as pd

from varianza import jornada
from src.configuraciones import X0
from src.validacion import validar_medida


# --------------------------------------------------
# CONFIGURACIÓN
# --------------------------------------------------

N_REPLICAS = 300
SEMILLA_INICIAL = 1_000_000
ALFA = 0.05

ARCHIVO_REFERENCIA = Path("datos/referencia_50.csv")
CARPETA_SALIDA = Path("resultados_validacion")

ARCHIVO_JORNADAS = CARPETA_SALIDA / "validacion_costo_jornadas.csv"
ARCHIVO_RESUMEN = CARPETA_SALIDA / "validacion_costo_resumen.csv"


def main():

    CARPETA_SALIDA.mkdir(parents=True, exist_ok=True)

    # Evitar reutilizar accidentalmente las semillas
    if ARCHIVO_JORNADAS.exists() or ARCHIVO_RESUMEN.exists():
        raise FileExistsError(
            "Ya existen resultados de esta validación. "
            "No ejecutar nuevamente con las mismas semillas."
        )

    # --------------------------------------------------
    # 1. CARGAR REFERENCIA DOCENTE
    # --------------------------------------------------

    referencia = pd.read_csv(
        ARCHIVO_REFERENCIA,
        sep=";",
        decimal=","
    )

    if "total_cost" not in referencia.columns:
        raise ValueError("No se encontró total_cost en la referencia.")

    costo_real = pd.to_numeric(
        referencia["total_cost"], errors="coerce"
    ).dropna().to_numpy()

    if len(costo_real) != 300:
        raise ValueError(
            f"Se esperaban 300 costos de referencia; "
            f"se encontraron {len(costo_real)}."
        )

    # --------------------------------------------------
    # 2. SIMULAR CONFIGURACIÓN BASE
    # --------------------------------------------------

    print("\nIniciando validación de C_tot...")
    print(f"Réplicas: {N_REPLICAS}")
    print(f"Semillas: {SEMILLA_INICIAL} a "
          f"{SEMILLA_INICIAL + N_REPLICAS - 1}")
    print(f"Configuración: {X0}\n")

    for i in range(N_REPLICAS):

        semilla = SEMILLA_INICIAL + i

        resultado = jornada(semilla, X0)

        fila = {
            "semilla": semilla,
            "C_tot": resultado["C_tot"]
        }

        # Guardar inmediatamente cada jornada
        pd.DataFrame([fila]).to_csv(
            ARCHIVO_JORNADAS,
            mode="a",
            header=not ARCHIVO_JORNADAS.exists(),
            index=False
        )

        if (i + 1) % 25 == 0:
            print(f"Jornadas completadas: {i + 1}/{N_REPLICAS}")

    # --------------------------------------------------
    # 3. RECUPERAR RESULTADOS
    # --------------------------------------------------

    simulacion = pd.read_csv(ARCHIVO_JORNADAS)

    costo_simulado = simulacion["C_tot"].to_numpy()

    # --------------------------------------------------
    # 4. VALIDACIÓN ESTADÍSTICA
    # --------------------------------------------------

    resultado = validar_medida(
        costo_real,
        costo_simulado,
        alpha=ALFA
    )

    resultado.update({
        "indicador": "C_tot",
        "semilla_inicial": SEMILLA_INICIAL,
        "semilla_final": SEMILLA_INICIAL + N_REPLICAS - 1,
        "configuracion": str(X0)
    })

    pd.DataFrame([resultado]).to_csv(
        ARCHIVO_RESUMEN,
        index=False
    )

    # --------------------------------------------------
    # 5. MOSTRAR RESULTADOS
    # --------------------------------------------------

    print("\n" + "=" * 55)
    print("RESULTADOS DE VALIDACIÓN: COSTO OPERACIONAL")
    print("=" * 55)

    print(f"\nMedia de referencia: ${resultado['media_real']:,.2f}")
    print(f"Media simulada:      ${resultado['media_sim']:,.2f}")
    print(f"Diferencia:          ${resultado['dif']:,.2f}")

    print("\nMANN-WHITNEY")
    print(f"Estadístico U: {resultado['U']:.4f}")
    print(f"p-value:       {resultado['p_mw']:.6f}")
    print(f"Rechaza H0:    {resultado['rechaza_mw']}")

    print("\nINTERVALO DE WELCH (95%)")
    print(f"IC: [{resultado['ic_inf']:,.2f}, "
          f"{resultado['ic_sup']:,.2f}]")
    print(f"Rechaza H0: {resultado['rechaza_ic']}")

    print("\nDECISIÓN FINAL")
    if resultado["validada"]:
        print("C_tot VALIDADA.")
    else:
        print("C_tot NO VALIDADA.")

    print("\nArchivos guardados:")
    print(ARCHIVO_JORNADAS)
    print(ARCHIVO_RESUMEN)


if __name__ == "__main__":
    main()
