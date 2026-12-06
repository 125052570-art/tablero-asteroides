"""Tablero: asteroides cercanos a la Tierra (NASA NeoWs).

Consume la API NeoWs de la NASA, que requiere una llave gratuita
(https://api.nasa.gov). La llave vive en st.secrets, nunca en el código.
"""
import textwrap
from datetime import date, timedelta

import altair as alt
import numpy as np
import pandas as pd
import requests
import streamlit as st

# ----------------------------------------------------------------- Constantes
URL = "https://api.nasa.gov/neo/rest/v1/feed"
DIAS_HISTORIAL = 56          # 8 consultas de 7 días (límite de la API)
GRIS, AZUL = "#B9C3D1", "#1C4C9A"
PALETA = ["#E69F00", "#56B4E9", "#009E73", "#0072B2"]

CLASES = ["Menos de 25 m", "25 a 100 m", "100 a 500 m", "Más de 500 m"]
LIMITES = [0, 25, 100, 500, np.inf]

st.set_page_config(page_title="Asteroides cercanos a la Tierra", layout="wide")


class ErrorAPI(Exception):
    """Error con un mensaje claro para mostrar al usuario."""


# ------------------------------------------------------------------ Datos
def aplanar(respuesta: dict) -> list[dict]:
    """Convierte el JSON anidado de la API en una lista de filas planas."""
    filas = []
    for dia, objetos in respuesta.get("near_earth_objects", {}).items():
        for o in objetos:
            try:
                ap = next(
                    (a for a in o["close_approach_data"]
                     if a.get("close_approach_date") == dia),
                    o["close_approach_data"][0],
                )
                d = o["estimated_diameter"]["meters"]
                filas.append({
                    "id": o["id"],
                    "nombre": o["name"].strip("()"),
                    "fecha": dia,
                    "diametro_m": (float(d["estimated_diameter_min"])
                                   + float(d["estimated_diameter_max"])) / 2,
                    "velocidad_kms": float(ap["relative_velocity"]["kilometers_per_second"]),
                    "distancia_lunar": float(ap["miss_distance"]["lunar"]),
                    "peligroso": bool(o["is_potentially_hazardous_asteroid"]),
                })
            except (KeyError, IndexError, TypeError, ValueError):
                continue  # registro incompleto: se descarta
    return filas


def limpiar(filas: list[dict]) -> pd.DataFrame:
    df = pd.DataFrame(filas)
    if df.empty:
        return df
    df["fecha"] = pd.to_datetime(df["fecha"], errors="coerce")
    df = df.dropna().drop_duplicates(subset=["id", "fecha"])
    df = df[(df["diametro_m"] > 0) & (df["velocidad_kms"] > 0)
            & (df["distancia_lunar"] > 0)]
    df["clase"] = pd.cut(df["diametro_m"], bins=LIMITES, labels=CLASES, right=False)
    return df.reset_index(drop=True)


@st.cache_data(ttl=3600, show_spinner="Consultando la API de la NASA…")
def cargar_datos(token: str, fin_iso: str, dias: int) -> pd.DataFrame:
    """Descarga los últimos `dias` días. La caché evita repetir la petición
    cada vez que el usuario mueve un control. `dias` es argumento para que la
    caché se renueve si cambia."""
    fin = date.fromisoformat(fin_iso)
    filas = []
    for i in range(0, dias, 7):
        ini = fin - timedelta(days=dias - 1 - i)
        fin_bloque = ini + timedelta(days=6)
        try:
            r = requests.get(
                URL,
                params={"start_date": ini.isoformat(),
                        "end_date": fin_bloque.isoformat(),
                        "api_key": token},
                timeout=20,
            )
        except requests.exceptions.Timeout:
            raise ErrorAPI("La API de la NASA tardó demasiado en responder. Intenta de nuevo en unos minutos.")
        except requests.exceptions.RequestException:
            raise ErrorAPI("No se pudo conectar con la API de la NASA. Revisa tu conexión a internet.")

        if r.status_code in (401, 403):
            raise ErrorAPI("La NASA rechazó la llave: es inválida o ya agotó su límite de consultas por hora.")
        if r.status_code == 429:
            raise ErrorAPI("Se superó el límite de consultas de la API. Espera un rato e inténtalo de nuevo.")
        if r.status_code != 200:
            raise ErrorAPI(f"La API respondió con un error inesperado (código {r.status_code}).")
        try:
            filas += aplanar(r.json())
        except ValueError:
            raise ErrorAPI("La API devolvió una respuesta que no es JSON válido.")

    df = limpiar(filas)
    if df.empty:
        raise ErrorAPI("La API respondió, pero no devolvió registros utilizables.")
    return df


# ------------------------------------------------------------------ Gráficas
def titulo(texto: str) -> alt.TitleParams:
    # Sin color fijo: así se lee en tema claro y oscuro. Se parte en renglones
    # para que el título no se corte en columnas angostas.
    return alt.TitleParams(textwrap.wrap(texto, 48), anchor="start", fontSize=15)


def grafica_distribucion(df: pd.DataFrame) -> alt.Chart:
    """Distribución: ¿cómo se reparten los tamaños? ¿hay casos extremos?"""
    mediana = df["diametro_m"].median()
    maximo = df["diametro_m"].max()
    bordes = np.logspace(np.log10(df["diametro_m"].min()),
                         np.log10(maximo * 1.001), 18)
    n, _ = np.histogram(df["diametro_m"], bins=bordes)
    h = pd.DataFrame({"ini": bordes[:-1], "fin": bordes[1:], "asteroides": n})
    return (
        alt.Chart(h, title=titulo(
            f"La mitad mide menos de {mediana:,.0f} m, pero hay casos de hasta {maximo:,.0f} m"))
        .mark_bar(color=AZUL)
        .encode(
            x=alt.X("ini:Q", scale=alt.Scale(type="log"),
                    title="Diámetro estimado (metros, escala logarítmica)"),
            x2="fin:Q",
            y=alt.Y("asteroides:Q", title="Número de asteroides",
                    scale=alt.Scale(domainMin=0)),
            tooltip=[alt.Tooltip("ini:Q", title="Desde (m)", format=",.0f"),
                     alt.Tooltip("fin:Q", title="Hasta (m)", format=",.0f"),
                     alt.Tooltip("asteroides:Q", title="Asteroides")],
        )
        .properties(height=320)
    )


def grafica_comparacion(df: pd.DataFrame) -> alt.Chart:
    """Comparación: ¿qué clase de tamaño viaja más rápido?"""
    g = (df.groupby("clase", observed=True)["velocidad_kms"].mean()
         .reset_index(name="velocidad"))
    g["clase"] = g["clase"].astype(str)
    top = g.loc[g["velocidad"].idxmax()]
    g["destacado"] = g["clase"] == top["clase"]
    return (
        alt.Chart(g, title=titulo(
            f"Los de «{top['clase']}» son los más veloces: {top['velocidad']:.1f} km/s en promedio"))
        .mark_bar()
        .encode(
            y=alt.Y("clase:N", sort=CLASES, title="Clase de tamaño"),
            x=alt.X("velocidad:Q", title="Velocidad relativa promedio (km/s)"),
            color=alt.condition(alt.datum.destacado, alt.value(AZUL), alt.value(GRIS)),
            tooltip=[alt.Tooltip("clase:N", title="Clase"),
                     alt.Tooltip("velocidad:Q", title="km/s", format=".1f")],
        )
        .properties(height=320)
    )


def grafica_relacion(df: pd.DataFrame) -> alt.Chart:
    """Relación: ¿los más grandes pasan más lejos o más cerca?"""
    r = np.corrcoef(np.log10(df["diametro_m"]), np.log10(df["distancia_lunar"]))[0, 1]
    fuerza = ("casi no tienen relación" if abs(r) < 0.2
              else "tienen una relación débil" if abs(r) < 0.5
              else "tienen una relación marcada")
    d = df.assign(riesgo=np.where(df["peligroso"], "Potencialmente peligroso", "No peligroso"))
    return (
        alt.Chart(d, title=titulo(f"Tamaño y distancia {fuerza} (r = {r:.2f})"))
        .mark_circle(size=45, opacity=0.7)
        .encode(
            x=alt.X("diametro_m:Q", scale=alt.Scale(type="log"),
                    title="Diámetro estimado (m, escala log.)"),
            y=alt.Y("distancia_lunar:Q", scale=alt.Scale(type="log"),
                    title="Distancia (dist. lunares, log.)"),
            color=alt.Color("riesgo:N", title=None,
                            scale=alt.Scale(domain=["No peligroso", "Potencialmente peligroso"],
                                            range=[GRIS, AZUL]),
                            legend=alt.Legend(orient="bottom", direction="horizontal")),
            tooltip=[alt.Tooltip("nombre:N", title="Asteroide"),
                     alt.Tooltip("diametro_m:Q", title="Diámetro (m)", format=",.0f"),
                     alt.Tooltip("distancia_lunar:Q", title="Distancia (lunares)", format=",.1f")],
        )
        .properties(height=360)
    )


def grafica_evolucion(df: pd.DataFrame) -> alt.Chart:
    """Evolución: ¿cuántos asteroides pasan cada día?"""
    g = df.groupby("fecha").size().reset_index(name="asteroides")
    pico = g.loc[g["asteroides"].idxmax()]
    g["pico"] = g["fecha"] == pico["fecha"]
    return (
        alt.Chart(g, title=titulo(
            f"El {pico['fecha']:%d/%m} fue el día más concurrido: {int(pico['asteroides'])} asteroides"))
        .mark_bar()
        .encode(
            x=alt.X("fecha:T", title="Fecha de máxima aproximación", axis=alt.Axis(format="%d %b")),
            y=alt.Y("asteroides:Q", title="Asteroides por día"),
            color=alt.condition(alt.datum.pico, alt.value(AZUL), alt.value(GRIS)),
            tooltip=[alt.Tooltip("fecha:T", title="Fecha", format="%d/%m/%Y"),
                     alt.Tooltip("asteroides:Q", title="Asteroides")],
        )
        .properties(height=320)
    )


# ------------------------------------------------------------------ Interfaz
st.title("Asteroides que pasan cerca de la Tierra")
st.caption(f"Datos de la API NeoWs de la NASA · últimos {DIAS_HISTORIAL} días · "
           "la distancia se mide en «distancias lunares» (1 = la distancia Tierra–Luna).")

# 1) Token: si falta, se avisa y la app se detiene (sin pantalla roja)
try:
    TOKEN = st.secrets["mi_token"]
    if not str(TOKEN).strip():
        raise KeyError("mi_token")
except Exception:
    st.error("Falta el token de la NASA. Agrégalo como `mi_token` en "
             "`.streamlit/secrets.toml` (local) o en la sección *Secrets* de Streamlit Cloud.")
    st.stop()

# 2) Datos: errores de la API se muestran como mensaje claro
try:
    datos = cargar_datos(TOKEN, date.today().isoformat(), DIAS_HISTORIAL)
except ErrorAPI as e:
    st.error(str(e))
    st.stop()
except Exception:
    st.error("Ocurrió un problema inesperado al cargar los datos. Intenta de nuevo más tarde.")
    st.stop()

# 3) Controles de la barra lateral (los cuatro filtran los datos)
st.sidebar.header("Filtros")
f_min, f_max = datos["fecha"].min().date(), datos["fecha"].max().date()
rango = st.sidebar.date_input("Rango de fechas", value=(f_min, f_max),
                              min_value=f_min, max_value=f_max)
clases = st.sidebar.multiselect("Clase de tamaño", CLASES, default=CLASES)
riesgo = st.sidebar.radio("Clasificación NASA",
                          ["Todos", "Solo potencialmente peligrosos", "Solo no peligrosos"])
tope = max(2.0, float(np.ceil(datos["distancia_lunar"].max())))
dist_max = st.sidebar.slider("Distancia máxima (distancias lunares)",
                             1.0, tope, tope, step=1.0)

if not (isinstance(rango, (tuple, list)) and len(rango) == 2):
    st.info("Elige la fecha final del rango en el calendario para continuar.")
    st.stop()

vista = datos[(datos["fecha"].dt.date >= rango[0]) & (datos["fecha"].dt.date <= rango[1])
              & (datos["clase"].isin(clases)) & (datos["distancia_lunar"] <= dist_max)]
if riesgo == "Solo potencialmente peligrosos":
    vista = vista[vista["peligroso"]]
elif riesgo == "Solo no peligrosos":
    vista = vista[~vista["peligroso"]]

if vista.empty:
    st.warning("No hay asteroides con los filtros elegidos. Amplía el rango de fechas "
               "o quita algún filtro.")
    st.stop()

# 4) Indicadores
c1, c2, c3, c4 = st.columns(4)
c1.metric("Asteroides en la vista", f"{len(vista):,}")
c2.metric("Diámetro mediano", f"{vista['diametro_m'].median():,.0f} m")
c3.metric("Velocidad promedio", f"{vista['velocidad_kms'].mean():.1f} km/s")
c4.metric("Más cercano (distancias lunares)", f"{vista['distancia_lunar'].min():.1f}")

# 5) Gráficas (distribución, comparación, relación, evolución)
a, b = st.columns(2)
a.altair_chart(grafica_distribucion(vista), use_container_width=True)
b.altair_chart(grafica_comparacion(vista), use_container_width=True)
c, d = st.columns(2)
c.altair_chart(grafica_relacion(vista), use_container_width=True)
d.altair_chart(grafica_evolucion(vista), use_container_width=True)

st.caption("Fuente: NASA NeoWs (api.nasa.gov). Diámetro = promedio del mínimo y máximo estimados.")
