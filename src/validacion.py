"""Parte 2: validación del simulador contra las 300 jornadas reales.

Para cada una de las 20 medidas del enunciado se aplican dos procedimientos con
nivel de significancia alpha (0,05 por defecto), tomando X = datos reales e
Y = datos simulados:

  1. Test U de Mann-Whitney.
        H0: X e Y vienen de la misma distribución.   H1: no.
     Se rankean las dos muestras juntas con ranking promedio en los empates
     (hay medidas enteras, como las fallas) y la varianza lleva la corrección por
     empates. Estadístico U_X = R_X - n_X (n_X + 1) / 2 y p-value con la
     aproximación normal (n_X, n_Y >= 7). Se rechaza si p < alpha.

  2. Intervalo de confianza de Welch para zeta = mu_X - mu_Y.
        H0: mu_X = mu_Y.   H1: mu_X != mu_Y.
     IC: X_barra - Y_barra +- t_{f, 1-alpha/2} sqrt(S2_X/n + S2_Y/m), con f los
     grados de libertad de Welch. Se rechaza si el 0 no está en el IC.
     Las muestras son independientes (jornadas reales y réplicas simuladas), por
     eso el pareo del t pareado sería solo nominal; Welch no pide el mismo tamaño
     ni varianzas iguales. Los grados de libertad f son el tamaño muestral efectivo.

Una medida queda validada si al menos uno de los dos procedimientos no rechaza
(criterio de la Tabla 30 del enunciado).

Los valores NA (vacíos en el CSV) se descartan por separado en cada muestra y los
tamaños efectivos se informan en la tabla.

Uso desde la carpeta raíz del proyecto:
    python -m src.validacion
    python -m src.validacion --real datos/validar_gimnasio.csv \\
        --sim resultados_replicas.csv --salida resultados_validacion
"""
from __future__ import annotations

import argparse
import math
import os

import numpy as np
import pandas as pd
from scipy import stats

# nombre de columna -> (etiqueta con unidad). Orden del enunciado: i) a xx).
MEDIDAS = {
    "arrivals": "Llegadas por jornada",
    "rejection_rate": "Tasa de rechazo",
    "mean_occupancy": "Ocupación promedio [usuarios]",
    "proportion_at_capacity": "Proporción a capacidad máxima",
    "mean_total_wait": "Espera total promedio [min]",
    "p90_total_wait": "Percentil 90 de la espera total [min]",
    "mean_total_wait_block_5": "Espera total, franja 19:00 a 21:00 [min]",
    "routine_completion_rate": "Tasa de finalización de rutinas",
    "routine_completion_rate_express": "Finalización de rutinas, perfil express",
    "mean_dissatisfaction": "Insatisfacción promedio",
    "operational_utilization_treadmill": "Utilización de trotadoras",
    "operational_utilization_chest_fly": "Utilización de aperturas de pecho",
    "mean_queue_length_chest_fly": "Cola promedio, aperturas de pecho",
    "mean_queue_length_seated_row": "Cola promedio, remo sentado",
    "trainer_utilization": "Utilización de entrenadores",
    "water_stockout_duration": "Quiebre de agua [min]",
    "towel_stockout_duration": "Quiebre de toallas [min]",
    "machine_failures": "Fallas de máquinas",
    "mean_repair_wait": "Espera por reparación [min]",
    "post_close_operation_minutes": "Operación posterior al cierre [min]",
}

COLOR_REAL = "#2a78d6"        # categoría 1 (azul), validada con el naranja
COLOR_SIM = "#eb6834"         # categoría 2 (naranja)
TINTA = "#0b0b0b"
TINTA_SECUNDARIA = "#52514e"
GRILLA = "#e6e5e1"


# ---------------------------------------------------------------------------
# Lectura y formato
# ---------------------------------------------------------------------------
def leer(ruta: str) -> pd.DataFrame:
    """CSV con separador ';' y coma decimal (formato de referencia_50.csv)."""
    return pd.read_csv(ruta, sep=";", decimal=",", encoding="utf-8-sig")


def es(x: float, dec: int = 2) -> str:
    """Número con '.' en los miles y ',' en los decimales."""
    if x is None or (isinstance(x, float) and math.isnan(x)):
        return "NA"
    return f"{x:,.{dec}f}".replace(",", "X").replace(".", ",").replace("X", ".")


def es_p(p: float) -> str:
    if p is None or math.isnan(p):
        return "NA"
    return "<0,0001" if p < 1e-4 else es(p, 4)


def puntaje_maximo(n_validadas: int) -> int:
    """Tabla 30 del enunciado."""
    if n_validadas >= 17:
        return 60
    if n_validadas >= 13:
        return 50
    if n_validadas >= 9:
        return 40
    if n_validadas >= 5:
        return 20
    return 0


# ---------------------------------------------------------------------------
# Test U de Mann-Whitney (capítulo 6)
# ---------------------------------------------------------------------------
def mann_whitney(x, y) -> dict:
    """U de Mann-Whitney con ranking promedio y corrección por empates.

    Devuelve R_X, U_X, U = max{U_X, U_Y}, el estadístico z y el p-value de dos
    colas con la aproximación normal.
    """
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    nx, ny = len(x), len(y)
    n = nx + ny
    rangos = stats.rankdata(np.concatenate([x, y]))          # ranking promedio
    r_x = float(rangos[:nx].sum())
    u_x = r_x - nx * (nx + 1) / 2
    u_y = nx * ny - u_x
    mu = nx * ny / 2
    _, cuentas = np.unique(np.concatenate([x, y]), return_counts=True)
    ajuste_empates = float(np.sum(cuentas ** 3 - cuentas)) / (n * (n - 1))
    sigma = math.sqrt(nx * ny / 12 * ((n + 1) - ajuste_empates))
    if sigma == 0:                                            # todos los valores iguales
        z, p = 0.0, 1.0
    else:
        z = (u_x - mu) / sigma
        p = 2 * min(stats.norm.cdf(z), stats.norm.sf(z))
    return {"R_X": r_x, "U_X": u_x, "U": max(u_x, u_y), "z": z, "p": min(1.0, p)}


# ---------------------------------------------------------------------------
# IC de Welch para mu_X - mu_Y (capítulo 6)
# ---------------------------------------------------------------------------
def intervalo_welch(x, y, alpha: float = 0.05) -> dict:
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    n, m = len(x), len(y)
    dif = float(x.mean() - y.mean())
    vx, vy = float(np.var(x, ddof=1)), float(np.var(y, ddof=1))
    ex, ey = vx / n, vy / m
    if ex + ey == 0:                                          # sin variabilidad en ambas
        return {"dif": dif, "inf": dif, "sup": dif, "gl": float("nan"), "t": float("nan")}
    gl = (ex + ey) ** 2 / (ex ** 2 / (n - 1) + ey ** 2 / (m - 1))
    largo = stats.t.ppf(1 - alpha / 2, df=gl) * math.sqrt(ex + ey)
    return {"dif": dif, "inf": dif - largo, "sup": dif + largo, "gl": float(gl),
            "t": dif / math.sqrt(ex + ey)}


# ---------------------------------------------------------------------------
# Validación de una medida y de todas
# ---------------------------------------------------------------------------
def validar_medida(real, sim, alpha: float = 0.05) -> dict:
    x = np.asarray(real, dtype=float)
    y = np.asarray(sim, dtype=float)
    x, y = x[~np.isnan(x)], y[~np.isnan(y)]
    fila = {"n_real": len(x), "n_sim": len(y)}
    if len(x) < 2 or len(y) < 2:                              # no evaluable
        fila.update({k: float("nan") for k in (
            "media_real", "media_sim", "sd_real", "sd_sim", "U", "p_mw", "dif",
            "ic_inf", "ic_sup", "gl")})
        fila.update({"rechaza_mw": None, "rechaza_ic": None, "validada": False})
        return fila
    mw = mann_whitney(x, y)
    ic = intervalo_welch(x, y, alpha)
    rechaza_mw = mw["p"] < alpha
    rechaza_ic = not (ic["inf"] <= 0 <= ic["sup"])
    fila.update({
        "media_real": float(x.mean()), "media_sim": float(y.mean()),
        "sd_real": float(x.std(ddof=1)), "sd_sim": float(y.std(ddof=1)),
        "U": mw["U_X"], "p_mw": mw["p"], "rechaza_mw": bool(rechaza_mw),
        "dif": ic["dif"], "ic_inf": ic["inf"], "ic_sup": ic["sup"], "gl": ic["gl"],
        "rechaza_ic": bool(rechaza_ic),
        "validada": bool(not rechaza_mw or not rechaza_ic),   # criterio de la Tabla 30
    })
    return fila


def validar(real: pd.DataFrame, sim: pd.DataFrame, alpha: float = 0.05) -> pd.DataFrame:
    """Tabla con una fila por medida (las 20 del enunciado)."""
    faltan = [c for c in MEDIDAS if c not in real.columns or c not in sim.columns]
    if faltan:
        raise KeyError(f"Faltan columnas en los datos reales o simulados: {faltan}")
    filas = []
    for nombre, etiqueta in MEDIDAS.items():
        fila = validar_medida(real[nombre], sim[nombre], alpha)
        filas.append({"medida": nombre, "etiqueta": etiqueta, **fila})
    return pd.DataFrame(filas)


# ---------------------------------------------------------------------------
# Tablas
# ---------------------------------------------------------------------------
def _decision(rechaza) -> str:
    return "NA" if rechaza is None else ("Rechaza" if rechaza else "No rechaza")


def tabla_mann_whitney(res: pd.DataFrame) -> list[list[str]]:
    encabezado = ["Medida", "$n_X$", "$n_Y$", "Media real", "Media sim.", "$U_X$",
                  "p-value", "Decisión"]
    filas = [encabezado]
    for r in res.itertuples():
        filas.append([r.etiqueta, str(r.n_real), str(r.n_sim), es(r.media_real, 4),
                      es(r.media_sim, 4), es(r.U, 0), es_p(r.p_mw), _decision(r.rechaza_mw)])
    return filas


def tabla_ic_welch(res: pd.DataFrame, alpha: float = 0.05) -> list[list[str]]:
    nivel = es(100 * (1 - alpha), 0)
    encabezado = ["Medida", "$\\bar X-\\bar Y$", f"IC {nivel}\\%", "$f$ (g.l.)",
                  "Decisión IC", "¿Validada?"]
    filas = [encabezado]
    for r in res.itertuples():
        filas.append([r.etiqueta, es(r.dif, 4), f"[{es(r.ic_inf, 4)}; {es(r.ic_sup, 4)}]",
                      es(r.gl, 1), _decision(r.rechaza_ic), "Sí" if r.validada else "No"])
    return filas


def a_latex(filas: list[list[str]], alineacion: str) -> str:
    """Tabla como `tabular` (se pega dentro de un entorno table)."""
    def esc(t):
        return t.replace("%", "\\%") if "\\%" not in t else t
    lineas = [f"\\begin{{tabular}}{{{alineacion}}}", "\\hline",
              " & ".join(filas[0]) + " \\\\", "\\hline"]
    lineas += [" & ".join(esc(c) for c in f) + " \\\\" for f in filas[1:]]
    lineas += ["\\hline", "\\end{tabular}"]
    return "\n".join(lineas) + "\n"


# ---------------------------------------------------------------------------
# Gráficos: histogramas superpuestos (densidad, mismos intervalos)
# ---------------------------------------------------------------------------
def _formato_tick(v, _pos=None):
    if abs(v) >= 1000:
        return f"{v:,.0f}".replace(",", ".")
    return f"{v:g}".replace(".", ",")


def _bordes(x, y) -> np.ndarray:
    """Intervalos comunes; para enteros con poco recorrido, un intervalo por valor."""
    todo = np.concatenate([x, y])
    lo, hi = float(todo.min()), float(todo.max())
    if hi == lo:
        return np.array([lo - 0.5, hi + 0.5])
    if np.all(todo == np.round(todo)) and hi - lo <= 40:
        return np.arange(lo - 0.5, hi + 1.5, 1.0)
    n_int = int(min(25, max(8, round(math.sqrt(len(todo))))))
    return np.linspace(lo, hi, n_int + 1)


def graficar(real: pd.DataFrame, sim: pd.DataFrame, medidas: list[str], ruta: str,
             res: pd.DataFrame | None = None, columnas: int = 2) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    from matplotlib.ticker import FuncFormatter

    filas = math.ceil(len(medidas) / columnas)
    fig, ejes = plt.subplots(filas, columnas, figsize=(7.2, 1.95 * filas + 0.6),
                             facecolor="white")
    ejes = np.atleast_1d(ejes).ravel()
    for ax, nombre in zip(ejes, medidas):
        x = real[nombre].dropna().to_numpy(float)
        y = sim[nombre].dropna().to_numpy(float)
        bordes = _bordes(x, y)
        ancho = bordes[1] - bordes[0]
        for datos, color in ((x, COLOR_REAL), (y, COLOR_SIM)):
            if len(datos) == 0:
                continue
            ax.hist(datos, bins=bordes, density=True, histtype="stepfilled",
                    facecolor=color, alpha=0.35, linewidth=0, zorder=2)
            ax.hist(datos, bins=bordes, density=True, histtype="step",
                    edgecolor=color, linewidth=1.2, zorder=3)
            ax.axvline(datos.mean(), color=color, linestyle="--", linewidth=1.1, zorder=4)
        ax.set_title(MEDIDAS[nombre], fontsize=8.5, color=TINTA, loc="left", pad=4)
        ax.set_facecolor("white")
        ax.grid(axis="y", color=GRILLA, linewidth=0.6, zorder=0)
        for lado in ("top", "right", "left"):
            ax.spines[lado].set_visible(False)
        ax.spines["bottom"].set_color(TINTA_SECUNDARIA)
        ax.tick_params(axis="both", labelsize=7, colors=TINTA_SECUNDARIA, length=2)
        ax.set_yticks([])
        ax.xaxis.set_major_formatter(FuncFormatter(_formato_tick))
        if ancho > 0 and len(bordes) == 2:                    # medida sin variabilidad
            ax.set_xlim(bordes[0] - 1, bordes[1] + 1)
        if res is not None:
            r = res[res.medida == nombre].iloc[0]
            marca = "validada" if r.validada else "no validada"
            ptxt = es_p(r.p_mw)
            ptxt = f"p {ptxt}" if ptxt.startswith("<") else f"p = {ptxt}"
            ax.text(0.99, 0.95, f"{ptxt} · {marca}", transform=ax.transAxes,
                    ha="right", va="top", fontsize=6.8, color=TINTA_SECUNDARIA)
    for ax in ejes[len(medidas):]:
        ax.axis("off")
    manijas = [Patch(facecolor=COLOR_REAL, alpha=0.5, edgecolor=COLOR_REAL, label="Jornadas reales"),
               Patch(facecolor=COLOR_SIM, alpha=0.5, edgecolor=COLOR_SIM, label="Réplicas simuladas"),
               Line2D([0], [0], color=TINTA_SECUNDARIA, linestyle="--", linewidth=1.1,
                      label="Media")]
    fig.legend(handles=manijas, loc="upper center", ncol=3, frameon=False, fontsize=8,
               labelcolor=TINTA, bbox_to_anchor=(0.5, 1.0))
    fig.tight_layout(rect=(0, 0, 1, 0.95), h_pad=1.2)
    fig.savefig(ruta, dpi=200, facecolor="white")
    plt.close(fig)


# ---------------------------------------------------------------------------
# Programa principal
# ---------------------------------------------------------------------------
def ejecutar(ruta_real: str, ruta_sim: str, carpeta: str, alpha: float = 0.05,
             figuras: bool = True) -> pd.DataFrame:
    real, sim = leer(ruta_real), leer(ruta_sim)
    res = validar(real, sim, alpha)
    os.makedirs(carpeta, exist_ok=True)

    res.to_csv(os.path.join(carpeta, "validacion_resultados.csv"), sep=";", decimal=",",
               index=False, encoding="utf-8-sig")
    with open(os.path.join(carpeta, "tabla_mann_whitney.tex"), "w", encoding="utf-8") as f:
        f.write(a_latex(tabla_mann_whitney(res), "lrrrrrrl"))
    with open(os.path.join(carpeta, "tabla_ic_welch.tex"), "w", encoding="utf-8") as f:
        f.write(a_latex(tabla_ic_welch(res, alpha), "lrccll"))
    if figuras:
        nombres = list(MEDIDAS)
        graficar(real, sim, nombres[:10], os.path.join(carpeta, "validacion_figura_1.png"), res)
        graficar(real, sim, nombres[10:], os.path.join(carpeta, "validacion_figura_2.png"), res)
    return res


def resumen(res: pd.DataFrame) -> str:
    n = int(res.validada.sum())
    lineas = [f"Medidas validadas: {n} de {len(res)}  (puntaje máximo, Tabla 30: "
              f"{puntaje_maximo(n)} puntos{'; bonus de 5 puntos' if n == len(res) else ''})"]
    for r in res.itertuples():
        marca = "validada " if r.validada else "NO validada"
        lineas.append(f"  {marca}  {r.medida:36s} MW {_decision(r.rechaza_mw):10s} "
                      f"p={es_p(r.p_mw):>8s} | IC {_decision(r.rechaza_ic):10s} "
                      f"[{es(r.ic_inf, 4)}; {es(r.ic_sup, 4)}]")
    return "\n".join(lineas)


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description="Validación del simulador (Parte 2)")
    p.add_argument("--real", default="datos/validar_gimnasio.csv")
    p.add_argument("--sim", default="resultados_replicas.csv")
    p.add_argument("--salida", default="resultados_validacion")
    p.add_argument("--alpha", type=float, default=0.05)
    p.add_argument("--sin-figuras", action="store_true")
    args = p.parse_args(argv)
    res = ejecutar(args.real, args.sim, args.salida, args.alpha, not args.sin_figuras)
    print(resumen(res))
    print(f"\nTablas y figuras en {args.salida}/")


if __name__ == "__main__":
    main()