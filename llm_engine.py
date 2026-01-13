"""
Module de gestion des appels LLM pour l'analyse de données.
Le LLM intervient EN DERNIER, après l'analyse mathématique.
Son rôle : EXPLIQUER et CONTEXTUALISER les recommandations, pas les créer.
"""

import json
from groq import Groq
import streamlit as st


def get_explanation_from_lux(client: Groq, lux_config: dict, model_name: str, temperature: float = 0.3) -> str:
    """
    Génère une courte explication métier basée sur la trouvaille mathématique de Lux.
    
    Args:
        client: Instance du client Groq
        lux_config: Configuration retournée par Lux AutoML
        model_name: Nom du modèle Groq à utiliser
        temperature: Température (plus haute = plus créatif)
    
    Returns:
        str: Explication en langage naturel
    """
    system_prompt = """Tu es un Data Storyteller expert.

CONTEXTE :
Un algorithme statistique (Lux) a analysé les données et identifié une visualisation pertinente.
Ton rôle est d'expliquer POURQUOI cette relation est intéressante pour un utilisateur métier, 
sans utiliser de jargon technique complexe (évite de parler de "score Lux" ou de "Pearson").

RÈGLES :
1. Sois concis (max 2-3 phrases).
2. Parle français.
3. Adopte un ton professionnel et perspicace.
4. Réponds UNIQUEMENT par le texte de l'explication (pas de JSON, pas de Markdown inutile).
5. Concentre-toi sur la VALEUR MÉTIER de cette découverte."""

    # Extraire les informations pertinentes
    chart_type = lux_config.get('chart_type', 'unknown')
    x_col = lux_config.get('parameters', {}).get('x', 'N/A')
    y_col = lux_config.get('parameters', {}).get('y', 'N/A')
    intent = lux_config.get('intent', 'Analysis')
    score = lux_config.get('score', 0.0)
    
    user_message = f"""Données analysées :
- Type de graphique : {chart_type}
- Axe X : {x_col}
- Axe Y : {y_col}
- Intention statistique : {intent} (ex: Correlation détecte des relations, Distribution montre la répartition)
- Score de pertinence : {score:.2f}/1.0

Génère un insight métier qui explique pourquoi cette visualisation est utile."""

    try:
        response = client.chat.completions.create(
            model=model_name,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_message}
            ],
            temperature=temperature,
            max_tokens=200  # Garder concis
        )
        
        explanation = response.choices[0].message.content.strip()
        
        # Nettoyage des possibles artefacts markdown
        explanation = explanation.replace("**", "").replace("```", "")
        
        return explanation
        
    except Exception as e:
        st.error(f"❌ Erreur lors de la génération de l'explication : {e}")
        # Fallback sur la justification mathématique
        return lux_config.get('rationale', 'Analyse statistique recommandée par AutoML.')


def build_decision_prompt(analysis_results: dict, recommendations: list) -> tuple[str, str]:
    """
    DEPRECATED - Conservé pour compatibilité.
    Utilise get_explanation_from_lux() pour la nouvelle architecture.
    """
    system_prompt = """You are a Data Storytelling Expert.

**YOUR ROLE:**
You do NOT choose visualizations - the statistical analysis has already done that.
Your job is to EXPLAIN and CONTEXTUALIZE the top recommendation in a pedagogical way."""

    top_recommendation = recommendations[0] if recommendations else None
    
    user_message = f"""The statistical analysis has been completed. Here are the results:

**DATASET OVERVIEW:**
- Rows: {analysis_results['overview']['row_count']}
- Columns: {analysis_results['overview']['column_count']}
- Quality score: {analysis_results['quality_score']['overall_score']:.1f}/100

**TOP RECOMMENDATION:**
{json.dumps(top_recommendation, indent=2)}

**YOUR TASK:**
Explain the TOP recommendation in a clear, pedagogical way."""

    return system_prompt, user_message


def get_explanation_from_llm(
    client: Groq,
    analysis_results: dict,
    recommendations: list,
    model: str,
    temperature: float = 0.3
) -> dict:
    """
    DEPRECATED - Conservé pour compatibilité.
    Utilise get_explanation_from_lux() pour la nouvelle architecture.
    """
    if not recommendations:
        return {
            "analysis": "No valid visualization could be recommended due to insufficient data quality.",
            "visualization_config": None
        }
    
    system_prompt, user_message = build_decision_prompt(analysis_results, recommendations)
    
    try:
        response = client.chat.completions.create(
            model=model,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_message}
            ],
            temperature=temperature,
            response_format={"type": "json_object"}
        )
        
        result = json.loads(response.choices[0].message.content)
        
        if "visualization_config" not in result:
            st.warning("⚠️ LLM response incomplete - using statistical recommendation directly")
            result["visualization_config"] = {
                "chart_type": recommendations[0]["chart_type"],
                "parameters": recommendations[0]["parameters"]
            }
        
        return result
        
    except json.JSONDecodeError as e:
        st.error(f"❌ JSON parsing error: {e}")
        return {
            "analysis": recommendations[0]["rationale"],
            "visualization_config": {
                "chart_type": recommendations[0]["chart_type"],
                "parameters": recommendations[0]["parameters"]
            }
        }
    except Exception as e:
        st.error(f"❌ Groq API error: {e}")
        return None


def validate_visualization_config(config: dict, available_columns: list) -> tuple[bool, str]:
    """
    Valide que la configuration de visualisation utilise des colonnes existantes.
    
    Args:
        config: Configuration de visualisation retournée par le LLM
        available_columns: Liste des noms de colonnes réellement disponibles
    
    Returns:
        tuple: (is_valid, error_message)
    """
    if not config or "visualization_config" not in config:
        return False, "Configuration manquante"
    
    viz_config = config["visualization_config"]
    params = viz_config.get("parameters", {})
    
    # Vérifier que les colonnes référencées existent
    for param_name in ["x", "y", "names", "date_column", "value_column"]:
        if param_name in params and params[param_name]:
            col_name = params[param_name]
            if col_name not in available_columns:
                return False, f"Colonne '{col_name}' n'existe pas. Le LLM a halluciné !"
    
    return True, ""
