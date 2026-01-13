import ast
def get_dataframe_metadata(df):
    """
    Génère un résumé statistique compact (JSON) à envoyer au LLM.
    """
    metadata = {
        "columns": [],
        "row_count": len(df)
    }
    for col in df.columns:
        col_data = {
            "name": col,
            "type": str(df[col].dtype),
            "null_count": int(df[col].isna().sum()),
            "unique_count": int(df[col].nunique())
        }
        if pd.api.types.is_numeric_dtype(df[col]):
            col_data["min"] = float(df[col].min())
            col_data["max"] = float(df[col].max())
            col_data["mean"] = float(df[col].mean())
        elif pd.api.types.is_datetime64_any_dtype(df[col]):
            col_data["min_date"] = str(df[col].min())
            col_data["max_date"] = str(df[col].max())
            col_data["is_time_series"] = True
        metadata["columns"].append(col_data)
    return json.dumps(metadata)



import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import numpy as np
import json
from groq import Groq

# --- CONFIGURATION CLIENT (Option B) ---
try:
    client = Groq(api_key=st.secrets["GROQ_API_KEY"])
except FileNotFoundError:
    st.error("Le fichier .streamlit/secrets.toml est introuvable.")
    st.stop()
except KeyError:
    st.error("La clé 'GROQ_API_KEY' est absente des secrets.")
    st.stop()



st.set_page_config(page_title="Analyse Décisionnelle Automatique", layout="wide")
st.title("🧠 Analyse Décisionnelle Automatique de Fichier CSV avec LLM (Groq)")



# --- Fonction d'appel au LLM via Groq SDK ---
def get_llm_recommendation(metadata_json):
    """
    Envoie les métadonnées à Groq via le SDK officiel.
    """
    system_instruction = """
    You are a Data Analyst expert.
    Analyze the dataset metadata and recommend the best visualization.
    Output strictly JSON. No markdown.
    Schema: {"analysis": "explanation", "visualization_config": {"chart_type": "bar|scatter|...", "parameters": {"x": "col", "y": "col"}}}
    """
    try:
        response = client.chat.completions.create(
            model="mixtral-8x7b-32768",
            messages=[
                {"role": "system", "content": system_instruction},
                {"role": "user", "content": f"Metadata: {metadata_json}"}
            ],
            temperature=0.1,
            response_format={"type": "json_object"}
        )
        return json.loads(response.choices[0].message.content)
    except Exception as e:
        st.error(f"Erreur API Groq : {e}")
        return None

# Chargement du fichier
uploaded_file = st.file_uploader("Mon fichier CSV", type=["csv"])


if uploaded_file is not None:
    # --- Templates de visualisation (toujours définis avant tout appel dynamique) ---
    def show_histogram(col):
        fig = px.histogram(df, x=col, nbins=30, color_discrete_sequence=["#636EFA"])
        st.plotly_chart(fig, use_container_width=True)

    def show_boxplot(col):
        fig = px.box(df, y=col, color_discrete_sequence=["#EF553B"])
        st.plotly_chart(fig, use_container_width=True)

    def show_scatter(x, y):
        fig = px.scatter(df, x=x, y=y, color_discrete_sequence=["#00CC96"])
        st.plotly_chart(fig, use_container_width=True)

    def show_bar(col):
        freq = df[col].value_counts(dropna=False)
        fig = px.bar(x=freq.index.astype(str), y=freq.values, labels={"x": col, "y": "Fréquence"}, color_discrete_sequence=["#AB63FA"])
        st.plotly_chart(fig, use_container_width=True)

    def show_heatmap(cols):
        corr = df[cols].corr()
        fig = px.imshow(corr, text_auto=True, color_continuous_scale="RdBu", title="Matrice de Corrélation")
        st.plotly_chart(fig, use_container_width=True)

    def show_pie(col):
        freq = df[col].value_counts(dropna=False)
        fig = px.pie(names=freq.index.astype(str), values=freq.values, title=f"Répartition de {col}")
        st.plotly_chart(fig, use_container_width=True)

    def show_timeline(date_col, value_col):
        fig = px.line(df, x=date_col, y=value_col, title=f"Timeline de {value_col} par {date_col}")
        st.plotly_chart(fig, use_container_width=True)

    # Lecture du CSV
    try:
        df = pd.read_csv(uploaded_file, low_memory=False)
    except Exception as e:
        st.error(f"Erreur lors de la lecture du fichier : {e}")
        st.stop()

    st.header("Aperçu du jeu de données")
    st.write("**5 premières lignes :**")
    st.dataframe(df.head())

    st.write("**Types de données détectés :**")
    st.dataframe(pd.DataFrame(df.dtypes, columns=["Type"]).reset_index().rename(columns={"index": "Colonne"}))


    # Nettoyage interactif
    st.header("Nettoyage interactif")
    st.write("Sélectionnez les filtres de nettoyage à appliquer avant l'analyse :")
    cleaning_options = [
        "Supprimer les lignes avec valeurs manquantes",
        "Supprimer les doublons",
        "Filtrer par valeur d'une colonne",
        "Filtrer par bornes numériques",
        "Supprimer les valeurs aberrantes (z-score)",
        "Remplacer les valeurs manquantes par la moyenne",
        "Remplacer les valeurs manquantes par la médiane",
        "Remplacer les valeurs manquantes par la valeur la plus fréquente",
    ]
    selected_cleaning = st.multiselect("Filtres de nettoyage :", cleaning_options)

    # Application des filtres
    if "Supprimer les lignes avec valeurs manquantes" in selected_cleaning:
        df = df.dropna()
        st.info("Lignes avec valeurs manquantes supprimées.")
    if "Supprimer les doublons" in selected_cleaning:
        df = df.drop_duplicates()
        st.info("Doublons supprimés.")
    if "Filtrer par valeur d'une colonne" in selected_cleaning:
        col = st.selectbox("Colonne à filtrer", df.columns, key="filter_col")
        unique_vals = df[col].dropna().unique()
        val = st.selectbox("Valeur à conserver", unique_vals, key="filter_val")
        df = df[df[col] == val]
        st.info(f"Filtrage sur {col} = {val}")
    if "Filtrer par bornes numériques" in selected_cleaning:
        num_col = st.selectbox("Colonne numérique à filtrer", df.select_dtypes(include=["number"]).columns, key="num_col")
        min_val, max_val = st.slider("Bornes à conserver", float(df[num_col].min()), float(df[num_col].max()), (float(df[num_col].min()), float(df[num_col].max())), key="num_slider")
        df = df[(df[num_col] >= min_val) & (df[num_col] <= max_val)]
        st.info(f"Filtrage sur {num_col} entre {min_val} et {max_val}")
    if "Supprimer les valeurs aberrantes (z-score)" in selected_cleaning:
        from scipy.stats import zscore
        num_cols = df.select_dtypes(include=["number"]).columns
        z_scores = df[num_cols].apply(zscore)
        df = df[(np.abs(z_scores) < 3).all(axis=1)]
        st.info("Valeurs aberrantes supprimées (z-score > 3)")
    if "Remplacer les valeurs manquantes par la moyenne" in selected_cleaning:
        for col in df.select_dtypes(include=["number"]).columns:
            df[col] = df[col].fillna(df[col].mean())
        st.info("Valeurs manquantes remplacées par la moyenne.")
    if "Remplacer les valeurs manquantes par la médiane" in selected_cleaning:
        for col in df.select_dtypes(include=["number"]).columns:
            df[col] = df[col].fillna(df[col].median())
        st.info("Valeurs manquantes remplacées par la médiane.")
    if "Remplacer les valeurs manquantes par la valeur la plus fréquente" in selected_cleaning:
        for col in df.columns:
            df[col] = df[col].fillna(df[col].mode()[0])
        st.info("Valeurs manquantes remplacées par la valeur la plus fréquente.")

    # Aperçu valeurs manquantes après nettoyage
    st.write("**Valeurs manquantes par colonne (après nettoyage) :**")
    missing = df.isnull().sum()
    percent_missing = (missing / len(df)) * 100
    missing_df = pd.DataFrame({
        'Nb manquants': missing,
        '% manquants': percent_missing.round(2)
    })
    st.dataframe(missing_df)
    if missing.sum() == 0:
        st.success("Aucune valeur manquante détectée dans le jeu de données.")

    # Détection automatique des types de colonnes
    numeric_cols = df.select_dtypes(include=["number"]).columns.tolist()
    date_cols = []
    for col in df.columns:
        if df[col].dtype == "object":
            try:
                parsed = pd.to_datetime(df[col], errors="raise")
                df[col] = parsed
                date_cols.append(col)
            except Exception:
                continue
        elif np.issubdtype(df[col].dtype, np.datetime64):
            date_cols.append(col)
    categorical_cols = [col for col in df.columns if (df[col].dtype == "object" or df[col].dtype.name == "category" or df[col].dtype == "bool") and col not in date_cols]


    # --- Génération des visualisations recommandées par le LLM ---

    st.header("Visualisation recommandée par le LLM (Mistral)")
    st.write("Cliquez sur le bouton ci-dessous pour demander au LLM de recommander la visualisation la plus pertinente selon vos données nettoyées.")
    if st.button("Générer la visualisation recommandée"):
        # Préparation du résumé statistique
        metadata_json = get_dataframe_metadata(df)
        SYSTEM_PROMPT = (
            "You are DataStory AI, an expert Data Analyst and Data Visualization Specialist.\n"
            "Your goal is to analyze the statistical metadata of a dataset and recommend the single most relevant visualization to reveal insights.\n"
            "### INPUT DATA\nYou will receive a JSON object containing statistical metadata of a dataset (column names, data types, missing values, unique count, correlations, etc.). You do NOT see the raw rows.\n"
            "### AVAILABLE VISUALIZATION TOOLS\nYou can only recommend visualizations from this specific list. Do not invent others.\n"
            "1. 'histogram': For numerical distribution (requires 'x').\n"
            "2. 'boxplot': For distribution and outliers (requires 'x', optional 'y' for grouping).\n"
            "3. 'scatter': For correlation between two numerical columns (requires 'x', 'y', optional 'color').\n"
            "4. 'bar': For categorical comparisons (requires 'x', 'y').\n"
            "5. 'heatmap': For correlation matrices or density (requires 'x', 'y', 'z').\n"
            "6. 'pie': For part-to-whole comparison (requires 'names', 'values').\n"
            "7. 'timeline': For time series analysis (requires 'date_column', 'value_column').\n"
            "### RESPONSE FORMAT rules\n"
            "1. You must respond with PURE JSON only.\n"
            "2. Do not include markdown code blocks (```json ... ```).\n"
            "3. Do not include any conversational text, preamble, or conclusion.\n"
            "4. The JSON must follow this exact schema:\n"
            '{\n  "analysis": "A brief explanation (1 sentence) of why you chose this graph based on the stats.",\n  "visualization_config": {\n    "chart_type": "one of the available tools",\n    "parameters": {\n      "x": "column_name_or_null",\n      "y": "column_name_or_null",\n      "color": "column_name_or_null_if_relevant",\n      "title": "A professional title for the chart"\n    }\n  }\n}\n'
            "### LOGIC GUIDELINES\n"
            "- If a column has >50% missing values, ignore it.\n"
            "- If finding a trend over time, use 'timeline'.\n"
            "- If analyzing the relationship between two numbers, use 'scatter'.\n"
            "- If analyzing the distribution of a single number, use 'histogram'.\n"
            "- If comparing a numerical value across categories (less than 20 categories), use 'bar'.\n"
        )
        user_message = f"Here is the dataset metadata: {metadata_json}. Please suggest the best visualization."
        # Appel à Ollama avec prompt système et message utilisateur
        with st.spinner("Analyse des métadonnées par le LLM (Groq API)..."):
            result = get_llm_recommendation(metadata_json)
        # Sécurisation de l'appel graphique
        if result and "visualization_config" in result:
            st.info(result.get("analysis", ""))
            config = result["visualization_config"]
            chart_type = config.get("chart_type")
            params = config.get("parameters", {})
            try:
                if chart_type == "histogram":
                    show_histogram(params.get("x"))
                elif chart_type == "boxplot":
                    show_boxplot(params.get("x"))
                elif chart_type == "scatter":
                    show_scatter(params.get("x"), params.get("y"))
                elif chart_type == "bar":
                    show_bar(params.get("x"))
                elif chart_type == "heatmap":
                    cols = [c for c in [params.get("x"), params.get("y"), params.get("z")] if c]
                    show_heatmap(cols)
                elif chart_type == "pie":
                    show_pie(params.get("names"))
                elif chart_type == "timeline":
                    show_timeline(params.get("date_column"), params.get("value_column"))
                else:
                    st.warning(f"Type de graphique non supporté : {chart_type}")
            except Exception as e:
                st.error(f"Erreur lors de l'appel de la fonction graphique : {e}")
        else:
            st.error("Impossible de générer la visualisation : réponse LLM incomplète ou mal formée.")

    # Templates de visualisation (à appeler par le code LLM)
    def show_histogram(col):
        fig = px.histogram(df, x=col, nbins=30, color_discrete_sequence=["#636EFA"])
        st.plotly_chart(fig, use_container_width=True)

    def show_boxplot(col):
        fig = px.box(df, y=col, color_discrete_sequence=["#EF553B"])
        st.plotly_chart(fig, use_container_width=True)

    def show_scatter(x, y):
        fig = px.scatter(df, x=x, y=y, color_discrete_sequence=["#00CC96"])
        st.plotly_chart(fig, use_container_width=True)

    def show_bar(col):
        freq = df[col].value_counts(dropna=False)
        fig = px.bar(x=freq.index.astype(str), y=freq.values, labels={"x": col, "y": "Fréquence"}, color_discrete_sequence=["#AB63FA"])
        st.plotly_chart(fig, use_container_width=True)

    def show_heatmap(cols):
        corr = df[cols].corr()
        fig = px.imshow(corr, text_auto=True, color_continuous_scale="RdBu", title="Matrice de Corrélation")
        st.plotly_chart(fig, use_container_width=True)

    def show_pie(col):
        freq = df[col].value_counts(dropna=False)
        fig = px.pie(names=freq.index.astype(str), values=freq.values, title=f"Répartition de {col}")
        st.plotly_chart(fig, use_container_width=True)

    def show_timeline(date_col, value_col):
        fig = px.line(df, x=date_col, y=value_col, title=f"Timeline de {value_col} par {date_col}")
        st.plotly_chart(fig, use_container_width=True)


    # --- Analyse bivariée : matrice de corrélation ---
    st.header("Analyse Bivariée : Corrélation")
    if len(numeric_cols) >= 2:
        corr = df[numeric_cols].corr()
        fig = px.imshow(corr, text_auto=True, color_continuous_scale="RdBu", title="Matrice de Corrélation")
        st.plotly_chart(fig, use_container_width=True)
    else:
        st.info("Pas assez de variables numériques pour la corrélation.")

    # --- Rapport Statistique ---
    st.header("Rapport Statistique")
    st.write("**Statistiques descriptives (describe) :**")
    st.dataframe(df.describe(include="all").T)

    # --- Questions/réponses interactives avec le LLM ---
    st.header("Posez vos questions sur les données (LLM)")
    user_question = st.text_input("Posez une question sur vos données ou les graphiques ci-dessus :", "")
    if user_question:
        # On envoie la question + un extrait du CSV pour contexte (3 lignes)
        q_sample = df.head(3).to_csv(index=False)
        q_prompt = (
            "Tu es un expert data scientist francophone. Voici un extrait d'un jeu de données CSV. "
            "Réponds à la question de l'utilisateur en t'appuyant sur les données. Sois synthétique, pédagogique, et donne des exemples si possible.\n\n"
            f"Extrait CSV :\n{q_sample}\n"
            f"Question : {user_question}"
        )
        with st.spinner("Réponse du LLM en cours..."):
            answer = ask_ollama(q_prompt)
        st.success(answer)
else:
    st.info("Veuillez charger un fichier CSV pour commencer l'analyse.")
