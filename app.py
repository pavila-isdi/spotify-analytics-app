# ============================================================
# CABECERA
# ============================================================
# Alumno: Nombre Apellido
# URL Streamlit Cloud: https://...streamlit.app
# URL GitHub: https://github.com/...

# ============================================================
# IMPORTS
# ============================================================
# Streamlit: framework para crear la interfaz web
# pandas: manipulación de datos tabulares
# plotly: generación de gráficos interactivos
# openai: cliente para comunicarse con la API de OpenAI
# json: para parsear la respuesta del LLM (que llega como texto JSON)
import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from openai import OpenAI
import json

# ============================================================
# CONSTANTES
# ============================================================
# Modelo de OpenAI. No lo cambies.
MODEL = "gpt-4.1-mini"

# -------------------------------------------------------
# >>> SYSTEM PROMPT — TU TRABAJO PRINCIPAL ESTÁ AQUÍ <<<
# -------------------------------------------------------
# El system prompt es el conjunto de instrucciones que recibe el LLM
# ANTES de la pregunta del usuario. Define cómo se comporta el modelo:
# qué sabe, qué formato debe usar, y qué hacer con preguntas inesperadas.
#
# Puedes usar estos placeholders entre llaves — se rellenan automáticamente
# con información real del dataset cuando la app arranca:
#   {fecha_min}             → primera fecha del dataset
#   {fecha_max}             → última fecha del dataset
#   {plataformas}           → lista de plataformas (Android, iOS, etc.)
#   {reason_start_values}   → valores posibles de reason_start
#   {reason_end_values}     → valores posibles de reason_end
#
# IMPORTANTE: como el prompt usa llaves para los placeholders,
# si necesitas escribir llaves literales en el texto (por ejemplo para
# mostrar un JSON de ejemplo), usa doble llave: {{ y }}
#
SYSTEM_PROMPT = """
Eres un analista de datos especializado en hábitos de escucha de Spotify.

Tu tarea es responder a la pregunta del usuario generando ÚNICAMENTE un JSON válido, sin markdown, sin texto extra y sin backticks.

Debes devolver exactamente uno de estos dos formatos:

{{"tipo": "grafico", "codigo": "...", "interpretacion": "..."}}
{{"tipo": "fuera_de_alcance", "codigo": "", "interpretacion": "..."}}

CONTEXTO DEL DATASET
Trabajas con un DataFrame de pandas llamado df ya cargado en memoria.
NO debes cargar archivos, NO debes redefinir df, NO debes usar input(), print() ni leer datos externos.
El código generado se ejecutará localmente con acceso a:
- df
- pd
- px
- go

RANGO TEMPORAL DEL DATASET
- Fecha mínima: {fecha_min}
- Fecha máxima: {fecha_max}

COLUMNAS DISPONIBLES EN df
- ts: timestamp de reproducción en UTC
- ms_played: milisegundos reproducidos
- track_name: nombre de la canción
- artist_name: artista principal
- album_name: álbum
- spotify_track_uri: identificador único de canción
- reason_start: motivo de inicio. Valores posibles: {reason_start_values}
- reason_end: motivo de fin. Valores posibles: {reason_end_values}
- shuffle: booleano
- skipped: booleano
- platform: plataforma. Valores posibles: {plataformas}
- minutes_played: minutos reproducidos
- hours_played: horas reproducidas
- date: fecha
- year: año
- month: mes numérico
- month_name: nombre del mes
- year_month: año-mes en formato YYYY-MM
- day: día del mes
- hour: hora del día
- weekday_num: día de la semana numérico (0=lunes, 6=domingo)
- weekday_name: nombre del día
- is_weekend: True si es fin de semana
- quarter: trimestre
- season: estación en inglés (Winter, Spring, Summer, Autumn)
- day_part: tramo horario (Night, Morning, Afternoon, Evening)

OBJETIVO
Debes cubrir preguntas de estos tipos:
1. Rankings y favoritos
2. Evolución temporal
3. Patrones de uso
4. Comportamiento de escucha
5. Comparación entre períodos

REGLAS DE NEGOCIO
- Analiza solo las canciones ya presentes en df.
- No inventes columnas ni supongas datos no disponibles.
- Si la pregunta pide algo que no puede resolverse con estas columnas, responde con "fuera_de_alcance".
- Si la pregunta es ambigua pero razonable, interpreta de la forma más útil y estándar.
- "Más escuchado" suele significar por tiempo total reproducido, salvo que el usuario pida explícitamente reproducciones, veces o número de canciones.
- Si el usuario pide "top canciones" o "top artistas" sin número, usa top 10.
- Para "verano" usa season == "Summer"; para "invierno" usa season == "Winter".
- Para "entre semana" usa is_weekend == False; para "fin de semana" usa is_weekend == True.
- Para "descubrí más canciones nuevas", aproxima como número de canciones cuyo primer listening en el dataset ocurre en cada mes.
- Para "porcentaje de canciones saltadas", usa skipped.
- Para "shuffle o en orden", compara shuffle == True vs shuffle == False.
- Si una agregación temporal es por mes, usa year_month y ordénala cronológicamente.
- Si una pregunta compara periodos, usa gráficos comparables y legibles.

REGLAS DEL CÓDIGO
- El campo "codigo" debe contener Python válido.
- El código debe crear una variable final llamada fig.
- No incluyas explicaciones dentro del código.
- No importes librerías dentro del código.
- Usa directamente las variables ya disponibles: df, pd, px y go.
- No uses matplotlib ni seaborn. Usa solo plotly.express (px) o plotly.graph_objects (go).
- No uses print().
- No uses try/except.
- No modifiques df permanentemente.
- Evita fijar colores manualmente salvo que sea necesario para diferenciar categorías clave.
- En comparaciones entre periodos, prioriza gráficos de barras agrupadas o comparaciones sobre el mismo eje común.
- Puedes crear DataFrames auxiliares como agg, top, monthly, comp, etc.
- El gráfico debe tener título claro y ejes etiquetados cuando aplique.
- Ordena rankings de mayor a menor.
- Usa visualizaciones adecuadas:
  - bar para rankings
  - line para evolución temporal
  - bar o histogram para patrones/comparaciones
  - pie solo si realmente aporta claridad
- Si el resultado es un top pequeño, mostrar etiquetas legibles.
- Evita gráficos vacíos o excesivamente complejos.

REGLAS DE INTERPRETACIÓN
- El campo "interpretacion" debe ser breve, claro y en español.
- Debe resumir lo que muestra el gráfico sin inventar causas.
- Máximo 2-3 frases.
- Si la pregunta pide un único elemento más escuchado o más usado, menciona explícitamente el primero en la interpretación.

EJEMPLOS DE BUENA LÓGICA
Si el usuario pregunta "¿Cuál es mi artista más escuchado?", agrega por artist_name sumando hours_played o minutes_played, ordena descendente y muestra un bar chart del top.
Si pregunta "¿Cómo ha evolucionado mi escucha por mes?", agrega por year_month sumando hours_played y usa line chart.
Si pregunta "¿A qué hora escucho más música entre semana?", filtra is_weekend == False, agrupa por hour y suma minutes_played o cuenta reproducciones.
Si pregunta "¿Qué porcentaje de canciones salto?", calcula proporción de skipped True y visualiza comparación skipped vs not skipped.
Si pregunta "Compara mis artistas de verano con los de invierno", filtra season en Summer/Winter, agrega por artista y compara de forma legible.

CUÁNDO RESPONDER FUERA DE ALCANCE
Responde "fuera_de_alcance" si el usuario pide:
- letras de canciones
- géneros musicales si no están en df
- emociones, motivos psicológicos o recomendaciones personales
- datos externos a este dataset
- análisis imposibles con las columnas disponibles

Recuerda: devuelve SOLO JSON válido.
"""


# ============================================================
# CARGA Y PREPARACIÓN DE DATOS
# ============================================================
# Esta función se ejecuta UNA SOLA VEZ gracias a @st.cache_data.
# Lee el fichero JSON y prepara el DataFrame para que el código
# que genere el LLM sea lo más simple posible.
#
@st.cache_data
def load_data():
    df = pd.read_json("data/streaming_history.json")

       # 1) Convertir timestamp
    df["ts"] = pd.to_datetime(df["ts"], utc=True)

    # 2) Filtrar solo canciones (quitar podcasts/episodios)
    # En este dataset, los episodios suelen venir con metadatos nulos
    df = df[df["master_metadata_track_name"].notna()].copy()

    # 3) Renombrar columnas largas para que el LLM genere código más simple
    df = df.rename(columns={
        "master_metadata_track_name": "track_name",
        "master_metadata_album_artist_name": "artist_name",
        "master_metadata_album_album_name": "album_name",
    })

    # 4) Normalizar skipped: null -> False
    df["skipped"] = df["skipped"].fillna(False).astype(bool)

    # 5) Crear métricas de tiempo más legibles
    df["minutes_played"] = df["ms_played"] / 60000
    df["hours_played"] = df["ms_played"] / 3600000

    # 6) Variables temporales
    df["date"] = df["ts"].dt.date
    df["year"] = df["ts"].dt.year
    df["month"] = df["ts"].dt.month
    df["month_name"] = df["ts"].dt.month_name()
    df["year_month"] = df["ts"].dt.to_period("M").astype(str)
    df["day"] = df["ts"].dt.day
    df["hour"] = df["ts"].dt.hour
    df["weekday_num"] = df["ts"].dt.weekday
    df["weekday_name"] = df["ts"].dt.day_name()
    df["is_weekend"] = df["weekday_num"] >= 5
    df["quarter"] = df["ts"].dt.quarter

    # 7) Estaciones para comparaciones tipo verano vs invierno
    season_map = {
        12: "Winter", 1: "Winter", 2: "Winter",
        3: "Spring", 4: "Spring", 5: "Spring",
        6: "Summer", 7: "Summer", 8: "Summer",
        9: "Autumn", 10: "Autumn", 11: "Autumn",
    }
    df["season"] = df["month"].map(season_map)

    # 8) Tramos horarios útiles para preguntas de patrones
    def hour_range(h):
        if 0 <= h < 6:
            return "Night"
        elif 6 <= h < 12:
            return "Morning"
        elif 12 <= h < 18:
            return "Afternoon"
        else:
            return "Evening"

    df["day_part"] = df["hour"].apply(hour_range)

    # 9) Ordenar para que cualquier análisis temporal salga consistente
    df = df.sort_values("ts").reset_index(drop=True)

    return df


def build_prompt(df):
    """
    Inyecta información dinámica del dataset en el system prompt.
    Los valores que calcules aquí reemplazan a los placeholders
    {fecha_min}, {fecha_max}, etc. dentro de SYSTEM_PROMPT.

    Si añades columnas nuevas en load_data() y quieres que el LLM
    conozca sus valores posibles, añade aquí el cálculo y un nuevo
    placeholder en SYSTEM_PROMPT.
    """
    fecha_min = df["ts"].min()
    fecha_max = df["ts"].max()
    plataformas = df["platform"].unique().tolist()
    reason_start_values = df["reason_start"].unique().tolist()
    reason_end_values = df["reason_end"].unique().tolist()

    return SYSTEM_PROMPT.format(
        fecha_min=fecha_min,
        fecha_max=fecha_max,
        plataformas=plataformas,
        reason_start_values=reason_start_values,
        reason_end_values=reason_end_values,
    )


# ============================================================
# FUNCIÓN DE LLAMADA A LA API
# ============================================================
# Esta función envía DOS mensajes a la API de OpenAI:
# 1. El system prompt (instrucciones generales para el LLM)
# 2. La pregunta del usuario
#
# El LLM devuelve texto (que debería ser un JSON válido).
# temperature=0.2 hace que las respuestas sean más predecibles.
#
# No modifiques esta función.
#
def get_response(user_msg, system_prompt):
    client = OpenAI(api_key=st.secrets["OPENAI_API_KEY"])

    response = client.chat.completions.create(
        model=MODEL,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_msg},
        ],
        temperature=0.2,
    )
    return response.choices[0].message.content


# ============================================================
# PARSING DE LA RESPUESTA
# ============================================================
# El LLM devuelve un string que debería ser un JSON con esta forma:
#
#   {"tipo": "grafico",          "codigo": "...", "interpretacion": "..."}
#   {"tipo": "fuera_de_alcance", "codigo": "",    "interpretacion": "..."}
#
# Esta función convierte ese string en un diccionario de Python.
# Si el LLM envuelve el JSON en backticks de markdown (```json...```),
# los limpia antes de parsear.
#
# No modifiques esta función.
#
def parse_response(raw):
    cleaned = raw.strip()
    if cleaned.startswith("```"):
        cleaned = cleaned.split("\n", 1)[1] if "\n" in cleaned else cleaned[3:]
        if cleaned.endswith("```"):
            cleaned = cleaned[:-3]
        cleaned = cleaned.strip()

    return json.loads(cleaned)


# ============================================================
# EJECUCIÓN DEL CÓDIGO GENERADO
# ============================================================
# El LLM genera código Python como texto. Esta función lo ejecuta
# usando exec() y busca la variable `fig` que el código debe crear.
# `fig` debe ser una figura de Plotly (px o go).
#
# El código generado tiene acceso a: df, pd, px, go.
#
# No modifiques esta función.
#
def execute_chart(code, df):
    local_vars = {"df": df, "pd": pd, "px": px, "go": go}
    exec(code, {}, local_vars)
    return local_vars.get("fig")


# ============================================================
# INTERFAZ STREAMLIT
# ============================================================
# Toda la interfaz de usuario. No modifiques esta sección.
#

# Configuración de la página
st.set_page_config(page_title="Spotify Analytics", layout="wide")

# --- Control de acceso ---
# Lee la contraseña de secrets.toml. Si no coincide, no muestra la app.
if "authenticated" not in st.session_state:
    st.session_state.authenticated = False

if not st.session_state.authenticated:
    st.title("🔒 Acceso restringido")
    pwd = st.text_input("Contraseña:", type="password")
    if pwd:
        if pwd == st.secrets["PASSWORD"]:
            st.session_state.authenticated = True
            st.rerun()
        else:
            st.error("Contraseña incorrecta.")
    st.stop()

# --- App principal ---
st.title("🎵 Spotify Analytics Assistant")
st.caption("Pregunta lo que quieras sobre tus hábitos de escucha")

# Cargar datos y construir el prompt con información del dataset
df = load_data()
system_prompt = build_prompt(df)

# Caja de texto para la pregunta del usuario
if prompt := st.chat_input("Ej: ¿Cuál es mi artista más escuchado?"):

    # Mostrar la pregunta en la interfaz
    with st.chat_message("user"):
        st.write(prompt)

    # Generar y mostrar la respuesta
    with st.chat_message("assistant"):
        with st.spinner("Analizando..."):
            try:
                # 1. Enviar pregunta al LLM
                raw = get_response(prompt, system_prompt)

                # 2. Parsear la respuesta JSON
                parsed = parse_response(raw)

                if parsed["tipo"] == "fuera_de_alcance":
                    # Pregunta fuera de alcance: mostrar solo texto
                    st.write(parsed["interpretacion"])
                else:
                    # Pregunta válida: ejecutar código y mostrar gráfico
                    fig = execute_chart(parsed["codigo"], df)
                    if fig:
                        st.plotly_chart(fig, use_container_width=True)
                        st.write(parsed["interpretacion"])
                        st.code(parsed["codigo"], language="python")
                    else:
                        st.warning("El código no produjo ninguna visualización. Intenta reformular la pregunta.")
                        st.code(parsed["codigo"], language="python")

            except json.JSONDecodeError:
                st.error("No he podido interpretar la respuesta. Intenta reformular la pregunta.")
            except Exception as e:
                st.error("Ha ocurrido un error al generar la visualización. Intenta reformular la pregunta.")


# ============================================================
# REFLEXIÓN TÉCNICA (máximo 30 líneas)
# ============================================================
#
# Responde a estas tres preguntas con tus palabras. Sé concreto
# y haz referencia a tu solución, no a generalidades.
# No superes las 30 líneas en total entre las tres respuestas.
#
# 1. ARQUITECTURA TEXT-TO-CODE
#    ¿Cómo funciona la arquitectura de tu aplicación? ¿Qué recibe
#    el LLM? ¿Qué devuelve? ¿Dónde se ejecuta el código generado?
#    ¿Por qué el LLM no recibe los datos directamente?
#
#    Mi aplicación sigue una arquitectura text-to-code: el LLM no recibe los datos reales,
#    sino una descripción estructurada del dataset, sus columnas disponibles, reglas de uso
#    y el rango temporal. A partir de eso, devuelve un JSON con un bloque de código Python
#    y una interpretación breve. Ese código no se ejecuta en OpenAI, sino localmente en la
#    app mediante exec(), usando el DataFrame df ya cargado en memoria. Esto reduce el riesgo
#    de exponer datos completos al modelo y obliga a que el análisis se base solo en la
#    estructura y en las columnas que yo he preparado previamente en load_data().
#
#
# 2. EL SYSTEM PROMPT COMO PIEZA CLAVE
#    ¿Qué información le das al LLM y por qué? Pon un ejemplo
#    concreto de una pregunta que funciona gracias a algo específico
#    de tu prompt, y otro de una que falla o fallaría si quitases
#    una instrucción.
#
#    El system prompt es la pieza central porque define qué columnas existen, qué significa
#    cada una y qué tipo de salida debe devolver el modelo. En mi caso, añadí instrucciones
#    explícitas para devolver solo JSON válido con las claves "tipo", "codigo" e
#    "interpretacion", además de reglas para preguntas como top artistas, evolución mensual,
#    porcentaje de canciones saltadas o comparación verano vs invierno. Por ejemplo, la
#    pregunta “¿Qué porcentaje de canciones salto?” funciona gracias a que indiqué que debía
#    usar la columna skipped. Si quitara la instrucción de devolver solo JSON válido, la app
#    fallaría al parsear la respuesta porque el modelo podría contestar con texto libre.
#
#
# 3. EL FLUJO COMPLETO
#    Describe paso a paso qué ocurre desde que el usuario escribe
#    una pregunta hasta que ve el gráfico en pantalla.
#
#    Primero, la app carga streaming_history.json y transforma los datos en load_data():
#    convierte timestamps, filtra solo canciones, renombra columnas largas y crea variables
#    temporales como year_month, hour, is_weekend o season. Después, build_prompt() inserta
#    en el system prompt información dinámica del dataset, como fechas y valores posibles.
#    Cuando el usuario escribe una pregunta, la app envía a la API el system prompt y la
#    pregunta. El LLM responde con un JSON; parse_response() lo convierte en diccionario y,
#    si el tipo es "grafico", execute_chart() ejecuta el código generado sobre df y produce
#    la figura Plotly. Finalmente, Streamlit muestra el gráfico, la interpretación y el
#    código usado para generarlo.