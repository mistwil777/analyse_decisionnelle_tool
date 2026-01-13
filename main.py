import ast
import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import numpy as np
import json
import ftfy
from groq import Groq
from groq_model_checker import get_available_models_dynamic
from lux_recommender import get_automl_recommendation, get_all_recommendations
from data_analyzer import DataAnalyzer
from llm_engine import get_explanation_from_lux

# IMPORTANT: set_page_config() DOIT être la première commande Streamlit
st.set_page_config(page_title="Analyse Décisionnelle Automatique", layout="wide")

def get_dataframe_metadata(df):
    """
    Génère un résumé statistique enrichi (JSON) à envoyer au LLM.
    Inclut des exemples de valeurs pour aider à détecter la cohérence thématique.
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
        
        # Ajout d'exemples de valeurs pour aider le LLM à comprendre le contenu
        if df[col].nunique() > 0 and df[col].nunique() <= 10:
            # Pour les catégories, montrer toutes les valeurs uniques
            col_data["sample_values"] = df[col].dropna().unique().tolist()[:10]
        elif df[col].nunique() > 0:
            # Pour les autres, montrer quelques exemples
            col_data["sample_values"] = df[col].dropna().head(5).tolist()
        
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


# --- CONFIGURATION CLIENT (Option B) ---
try:
    client = Groq(api_key=st.secrets["GROQ_API_KEY"])
except FileNotFoundError:
    st.error("Le fichier .streamlit/secrets.toml est introuvable.")
    st.stop()
except KeyError:
    st.error("La clé 'GROQ_API_KEY' est absente des secrets.")
    st.stop()


# --- VÉRIFICATION DES MODÈLES DISPONIBLES ---
@st.cache_data(ttl=86400)  # Cache pendant 24h (les modèles ne changent pas souvent)
def get_available_models():
    """Wrapper avec cache pour la récupération dynamique des modèles."""
    return get_available_models_dynamic(client)

# Vérification au démarrage
with st.spinner("Chargement des modèles Groq disponibles..."):
    available_models = get_available_models()

if not available_models:
    st.error("❌ Aucun modèle Groq n'est disponible. Vérifiez votre clé API ou votre connexion.")
    st.stop()

# Sélecteur de modèle dans la sidebar
with st.sidebar:
    st.header("⚙️ Configuration IA")
    selected_model = st.selectbox(
        "Modèle LLM",
        available_models,
        index=0,
        help="🚀 Modèles 70b : Plus intelligents mais plus lents\n⚡ Modèles 8b : Plus rapides mais moins précis"
    )
    st.success(f"Modèle actif : **{selected_model}**")
    
    with st.expander("ℹ️ Tous les modèles disponibles"):
        for i, model in enumerate(available_models, 1):
            st.write(f"{i}. `{model}`")


st.title("🧠 Analyse Décisionnelle Automatique de Fichier CSV avec LLM (Groq)")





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

    # Lecture du CSV avec nettoyage des noms de colonnes
    try:
        df = pd.read_csv(uploaded_file, low_memory=False)
        
        # 1️⃣ NETTOYAGE DES NOMS DE COLONNES
        # Corrige l'encodage des noms de colonnes (é, à, ç, etc.)
        df.columns = [ftfy.fix_text(col) for col in df.columns]
        df.columns = df.columns.str.strip()
        
        # 2️⃣ FORMATAGE DES VALEURS TEXTUELLES (correction d'encodage)
        # Applique ftfy sur toutes les colonnes de type string/object
        for col in df.columns:
            if df[col].dtype == 'object':  # Colonnes textuelles
                # Corriger l'encodage des valeurs non-null
                df[col] = df[col].apply(lambda x: ftfy.fix_text(str(x)) if pd.notna(x) else x)
        
        st.success(f"✅ Fichier chargé et formaté : **{len(df)}** lignes, **{len(df.columns)}** colonnes")
        
    except Exception as e:
        st.error(f"❌ Erreur lors de la lecture du fichier : {e}")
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


    # --- ARCHITECTURE HYBRIDE : AutoML (Lux) + LLM ---

    st.header("🚀 Analyse Automatique avec AutoML")
    st.write("Architecture hybride : **Lux AutoML** (fondation mathématique) + **LLM** (explication pédagogique)")
    
    if st.button("✨ Analyser avec AutoML", type="primary"):
        
        # ÉTAPE 1 : Analyse statistique pour détecter les outliers thématiques
        with st.spinner("🔍 1/3 Détection des colonnes hors contexte..."):
            analyzer = DataAnalyzer(df)
            analysis_results = analyzer.analyze()
            outlier_columns = analysis_results["thematic_coherence"]["outlier_columns"]
            
            if outlier_columns:
                st.warning(f"⚠️ Colonnes exclues (hors thème) : **{', '.join(outlier_columns)}**")
                st.info(f"📊 Thème dominant détecté : **{analysis_results['thematic_coherence']['dominant_theme']}**")
        
        # ÉTAPE 2 : Lux AutoML - Recommandation mathématique
        with st.spinner("🧮 2/3 Analyse mathématique (Lux AutoML)..."):
            lux_result = get_automl_recommendation(df, exclude_columns=outlier_columns)
        
        if lux_result:
            # Debug : afficher la recommandation Lux
            with st.expander("🔬 Voir les métadonnées AutoML (Lux)"):
                st.json(lux_result)
            
            # ÉTAPE 3 : Affichage en 2 colonnes (Graphique + Insight IA)
            col_viz, col_txt = st.columns([2, 1])
            
            with col_viz:
                st.subheader(f"📊 {lux_result['intent']} Analysis")
                st.caption(f"Score de pertinence : {lux_result['score']:.2f}/1.0")
                
                # Récupération du type de graphique et des paramètres
                chart_type = lux_result['chart_type']
                params = lux_result.get('parameters', {})
                x_col = params.get('x')
                y_col = params.get('y')
                
                # Affichage du graphique avec Plotly (cohérence visuelle)
                try:
                    if chart_type == "histogram" and x_col:
                        show_histogram(x_col)
                    elif chart_type == "boxplot" and x_col:
                        show_boxplot(x_col)
                    elif chart_type == "scatter" and x_col and y_col:
                        show_scatter(x_col, y_col)
                    elif chart_type == "bar" and x_col:
                        show_bar(x_col)
                    elif chart_type == "heatmap":
                        # Pour heatmap, on utilise toutes les colonnes numériques
                        show_heatmap(numeric_cols)
                    elif chart_type == "pie" and x_col:
                        show_pie(x_col)
                    elif chart_type == "timeline" and x_col and y_col:
                        show_timeline(x_col, y_col)
                    else:
                        st.warning(f"⚠️ Type de graphique '{chart_type}' non supporté ou paramètres manquants.")
                except Exception as e:
                    st.error(f"❌ Erreur lors de l'affichage du graphique : {e}")
            
            with col_txt:
                # ÉTAPE 4 : LLM explique la trouvaille mathématique
                with st.spinner("🧠 3/3 Génération de l'insight IA..."):
                    insight = get_explanation_from_lux(
                        client=client,
                        lux_config=lux_result,
                        model_name=selected_model
                    )
                
                st.info(f"💡 **Insight IA**\n\n{insight}")
                
                # Affichage de la justification mathématique
                with st.expander("📐 Justification mathématique"):
                    st.write(lux_result.get('rationale', 'Aucune justification disponible'))
            
            # Afficher toutes les recommandations alternatives
            with st.expander("🔍 Voir toutes les recommandations AutoML"):
                all_recs = get_all_recommendations(df, exclude_columns=outlier_columns)
                if all_recs:
                    for i, rec in enumerate(all_recs[:5], 1):
                        st.write(f"**#{i}** - {rec['chart_type']} ({rec['intent']}) - Score: {rec['score']:.2f}")
                        st.caption(rec['rationale'])
                else:
                    st.write("Aucune recommandation alternative.")
        
        else:
            st.warning("⚠️ Lux AutoML n'a pas trouvé de corrélation ou tendance évidente. Essayez d'explorer manuellement les graphiques ci-dessous.")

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
            try:
                response = client.chat.completions.create(
                    model=selected_model,
                    messages=[{"role": "user", "content": q_prompt}],
                    temperature=0.7,
                    max_tokens=800
                )
                answer = response.choices[0].message.content
                st.success(answer)
            except Exception as e:
                st.error(f"❌ Erreur lors de l'appel au LLM : {e}")
else:
    st.info("Veuillez charger un fichier CSV pour commencer l'analyse.")
