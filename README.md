# ICS2133 — Proyecto de Simulación: Entrega 3

## Markov Fitness Club

**Integrantes:** Paula Castro, Bárbara Dablé Said y Francisca Torres Giglio.

El proyecto busca minimizar el costo diario esperado de operación de un gimnasio mediante decisiones de contratación, compra y ubicación de máquinas, sujeto a una restricción de insatisfacción de los usuarios admitidos.

## Instalación

Se requiere Python 3. Las dependencias se instalan desde la raíz del repositorio mediante:

```bash
python3 -m pip install -r requirements.txt
```

## Estructura del repositorio

| Archivo | Descripción |
|---|---|
| `src/` | Implementación del simulador. |
| `validar_costo.py` | Validación del costo total. |
| `varianza.py` | Comparación de técnicas de reducción de varianza. |
| `varianza_combinaciones.py` | Evaluación de técnicas combinadas. |
| `evaluador.py` | Evaluador común mediante postestratificación. |
| `ejecutar_sa.py` | Referencia base, experimentos de SA y gráfico de evolución. |
| `src/simulated_annealing.py` | Implementación del algoritmo SA. |
| `optuna_busqueda.py` | Optimización mediante Optuna TPE. |
| `verificacion_candidatos.py` | Verificación estadística de factibilidad. |
| `comparacion_2c.py` | Comparación de métodos y trayectorias. |
| `ranking_seleccion.py` | Selección final mediante Rinott. |
| `datos/` | Datos de entrada y referencia. |
| `resultados/` | Resultados de los experimentos. |

## Orden de ejecución

Todos los comandos deben ejecutarse desde la raíz del repositorio.

### Validación inicial

```bash
python3 validar_costo.py
```

Se compara el costo total obtenido mediante 300 jornadas independientes con los resultados de referencia.

### Parte 1: reducción de varianza

```bash
python3 varianza.py --B 500 --npiloto 50 --semilla 20261207
python3 varianza_combinaciones.py --lotes 8
```

El primer comando compara los estimadores E0 (réplicas independientes), E1 (variables de control) y E2 (postestratificación) utilizando 500 jornadas.

El segundo comando incorpora los estimadores combinados E3 y E4 y evalúa su desempeño en ocho lotes adicionales independientes.

Para la Parte 2 se utiliza E2 tanto para el costo total como para la insatisfacción. La postestratificación considera cinco estratos definidos por el número total de llegadas, con probabilidades exactas obtenidas de una distribución Poisson de media 387,41.

### Parte 2a: Simulated Annealing

```bash
python3 ejecutar_sa.py
```

Se genera o recupera la referencia base de 500 jornadas y se ejecutan dos estrategias:

- Exploración: 10 jornadas por evaluación y 200 iteraciones.
- Precisión: 50 jornadas por evaluación y 40 iteraciones.

Ambas estrategias utilizan 4.000 jornadas de búsqueda, temperatura constante de 30.000 CLP y penalización de 10.000.000 CLP.

El script reutiliza los resultados completos existentes. Para reproducir las simulaciones desde cero, se deben respaldar y retirar previamente las carpetas `resultados/SA/exploracion` y `resultados/SA/precision`, además de `referencia_base.csv` si se desea regenerar la referencia.

Los resultados y el gráfico se guardan en `resultados/SA/`.

### Parte 2b: Optuna

```bash
python3 optuna_busqueda.py
```

Se ejecutan dos estrategias mediante TPE, con 10 y 50 jornadas por evaluación, respectivamente, utilizando el mismo presupuesto de búsqueda y referencia base que SA.

### Parte 2c: verificación y comparación

```bash
python3 verificacion_candidatos.py
python3 comparacion_2c.py
```

Se verifican las alternativas seleccionadas utilizando 500 jornadas independientes por configuración e intervalos simultáneos de Bonferroni-Welch.

Posteriormente, se comparan los resultados, presupuestos, trayectorias y sensibilidad al ruido de ambos métodos.

Los resultados se guardan en `resultados/2c_verificacion/`.

### Parte 2d: Ranking & Selection

```bash
python3 ranking_seleccion.py
```

Se aplica el procedimiento de Rinott a la configuración base y las tres mejores alternativas cuya factibilidad fue respaldada en la etapa anterior.

Se utilizan bloques independientes de 50 jornadas, diez bloques piloto por configuración, significancia de 0,05 y zona de indiferencia de 10.000 CLP.

Los resultados se guardan en `resultados/2d_ranking_seleccion/`.

## Evaluador común

El archivo `evaluador.py` proporciona las funciones utilizadas por los algoritmos de optimización:

```python
import evaluador as ev

registros = ev.simular(x, semillas, procesos=1)
estimacion = ev.estimar(registros)
diferencia = ev.diferencia(
    reg_a, reg_b, "D_adm", alfa=0.05
)
```

Cada fila de los registros corresponde a una jornada simulada. Las observaciones pueden acumularse por configuración concatenando los registros.

## Reproducibilidad

Las etapas utilizan semillas disjuntas y jornadas independientes. El presupuesto se contabiliza en jornadas físicas simuladas, incluyendo las simulaciones auxiliares correspondientes.

Los archivos de resultados contienen las observaciones individuales, estimaciones acumuladas, historiales de búsqueda, parámetros y candidatos seleccionados. Estos permiten verificar los resultados presentados en el informe.