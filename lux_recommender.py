"""
Module d'intégration avec Lux AutoML pour la recommandation de visualisations.
Lux utilise des algorithmes statistiques pour recommander automatiquement les meilleures visualisations.

IMPORTANT : Lux est utilisé UNIQUEMENT comme moteur de recommandation.
Le rendu des graphiques est fait avec Plotly (cohérence visuelle).

Basé sur les recommandations de Gemini pour une architecture hybride robuste.
"""

import lux
import pandas as pd
import numpy as np
from typing import Dict, List, Optional
import streamlit as st


def _prepare_dataframe_for_lux(df: pd.DataFrame) -> pd.DataFrame:
    """
    Prépare le DataFrame pour Lux en filtrant les colonnes incompatibles.
    
    Lux ne peut pas travailler avec :
    - Colonnes textuelles longues/variées (descriptions, noms uniques)
    - Colonnes avec trop de valeurs uniques (IDs)
    - Colonnes avec types mixtes
    
    Args:
        df: DataFrame à nettoyer
    
    Returns:
        DataFrame nettoyé, prêt pour Lux
    """
    cleaned_df = df.copy()
    columns_to_drop = []
    
    for col in cleaned_df.columns:
        # Ignorer les colonnes avec trop peu de données
        if cleaned_df[col].notna().sum() < 3:
            columns_to_drop.append(col)
            continue
        
        # Gérer les colonnes object/string
        if cleaned_df[col].dtype == 'object':
            unique_count = cleaned_df[col].nunique()
            total_count = len(cleaned_df[col].dropna())
            
            # Si presque toutes les valeurs sont uniques (IDs, descriptions) -> Exclure
            if unique_count / total_count > 0.95 and unique_count > 10:
                columns_to_drop.append(col)
                continue
            
            # Si les valeurs sont trop longues (descriptions) -> Exclure
            avg_length = cleaned_df[col].dropna().astype(str).str.len().mean()
            if avg_length > 50:
                columns_to_drop.append(col)
                continue
            
            # Sinon, c'est une catégorie valide -> la garder comme categorical
            if unique_count <= 20:  # Limite raisonnable pour une catégorie
                cleaned_df[col] = cleaned_df[col].astype('category')
        
        # Convertir les colonnes datetime en timestamp numérique pour Lux
        elif pd.api.types.is_datetime64_any_dtype(cleaned_df[col]):
            # Lux peut gérer les datetime, mais parfois il a des problèmes
            # On garde la colonne telle quelle pour l'instant
            pass
    
    # Supprimer les colonnes problématiques
    if columns_to_drop:
        cleaned_df = cleaned_df.drop(columns=columns_to_drop)
        st.info(f"🧹 Colonnes exclues de l'analyse AutoML (incompatibles) : {', '.join(columns_to_drop)}")
    
    # Vérification finale
    if len(cleaned_df.columns) == 0:
        st.error(f"❌ Toutes les colonnes ont été exclues ({len(columns_to_drop)} colonnes). Votre dataset contient uniquement des colonnes textuelles/IDs.")
    
    return cleaned_df


def get_automl_recommendation(df: pd.DataFrame, exclude_columns: Optional[List[str]] = None) -> Optional[Dict]:
    """
    Utilise Lux pour identifier la visualisation mathématiquement la plus pertinente.
    
    Args:
        df: DataFrame pandas à analyser
        exclude_columns: Colonnes à exclure (outliers thématiques)
    
    Returns:
        Dict avec la recommandation structurée ou None si aucune recommandation
    """
    try:
        # Créer une copie sans les colonnes outliers
        working_df = df.copy()
        if exclude_columns:
            working_df = working_df.drop(columns=exclude_columns, errors='ignore')
        
        # PRÉTRAITEMENT : Filtrer pour garder uniquement les colonnes analysables par Lux
        # Lux ne peut pas travailler avec des colonnes textuelles longues
        working_df = _prepare_dataframe_for_lux(working_df)
        
        if working_df.empty or len(working_df.columns) < 2:
            st.warning("⚠️ Pas assez de colonnes numériques/catégorielles pour l'analyse AutoML")
            return None
        
        # Forcer le calcul des recommandations Lux
        working_df.maintain_metadata()  # Important pour que Lux analyse le DataFrame
        
        # Lux génère automatiquement des recommandations dans df.recommendation
        recs = working_df.recommendation
        
        if not recs or all(len(recs.get(cat, [])) == 0 for cat in ["Correlation", "Distribution", "Occurrence", "Temporal"]):
            st.info("ℹ️ Lux AutoML n'a pas trouvé de corrélation ou tendance évidente. Essayez d'explorer manuellement les graphiques ci-dessous.")
            return None
        
        best_rec = None
        category = None
        
        # Stratégie de priorisation (Règle métier - Gemini's recommendation)
        # Prioriser : Corrélation > Distribution > Occurrence > Temporal
        if recs.get("Correlation") and len(recs["Correlation"]) > 0:
            best_rec = recs["Correlation"][0]  # La plus forte corrélation
            category = "Correlation"
        elif recs.get("Distribution") and len(recs["Distribution"]) > 0:
            best_rec = recs["Distribution"][0]  # La distribution la plus "skewed"
            category = "Distribution"
        elif recs.get("Occurrence") and len(recs["Occurrence"]) > 0:
            best_rec = recs["Occurrence"][0]
            category = "Occurrence"
        elif recs.get("Temporal") and len(recs["Temporal"]) > 0:
            best_rec = recs["Temporal"][0]
            category = "Temporal"
        
        if not best_rec:
            return None
        
        # Extraction des données pour notre usage (Standardisation)
        # Traduire l'objet Lux en format simple pour Plotly
        recommendation = {
            "intent": category,
            "score": float(best_rec.score) if hasattr(best_rec, 'score') else 0.0,
            "chart_type": best_rec.mark if hasattr(best_rec, 'mark') else 'unknown',
            "rationale": _generate_rationale(category, best_rec),
            "parameters": {}
        }
        
        # Extraire les colonnes X et Y
        if hasattr(best_rec, '_inferred_intent'):
            for clause in best_rec._inferred_intent:
                if clause.channel == 'x':
                    recommendation["parameters"]["x"] = clause.attribute
                elif clause.channel == 'y':
                    recommendation["parameters"]["y"] = clause.attribute
                elif clause.channel == 'color':
                    recommendation["parameters"]["color"] = clause.attribute
        
        # Mapping Lux -> Plotly chart types
        recommendation["chart_type"] = _map_lux_to_plotly(recommendation["chart_type"])
        
        return recommendation
        
    except Exception as e:
        st.warning(f"⚠️ Lux AutoML n'a pas pu analyser le dataset : {e}")
        return None


def get_all_recommendations(df: pd.DataFrame, exclude_columns: Optional[List[str]] = None) -> List[Dict]:
    """
    Récupère TOUTES les recommandations Lux (pas seulement la meilleure).
    
    Args:
        df: DataFrame pandas à analyser
        exclude_columns: Colonnes à exclure
    
    Returns:
        Liste de toutes les recommandations triées par score
    """
    try:
        working_df = df.copy()
        if exclude_columns:
            working_df = working_df.drop(columns=exclude_columns, errors='ignore')
        
        # Prétraitement identique à get_automl_recommendation
        working_df = _prepare_dataframe_for_lux(working_df)
        
        if working_df.empty or len(working_df.columns) < 2:
            return []
        
        working_df.maintain_metadata()
        recs = working_df.recommendation
        
        all_recommendations = []
        
        # Parcourir toutes les catégories
        for category in ["Correlation", "Distribution", "Occurrence", "Temporal"]:
            if recs.get(category):
                for vis in recs[category]:
                    rec = {
                        "intent": category,
                        "score": float(vis.score) if hasattr(vis, 'score') else 0.0,
                        "chart_type": _map_lux_to_plotly(vis.mark if hasattr(vis, 'mark') else 'unknown'),
                        "rationale": _generate_rationale(category, vis),
                        "parameters": {}
                    }
                    
                    # Extraire colonnes
                    if hasattr(vis, '_inferred_intent'):
                        for clause in vis._inferred_intent:
                            if clause.channel == 'x':
                                rec["parameters"]["x"] = clause.attribute
                            elif clause.channel == 'y':
                                rec["parameters"]["y"] = clause.attribute
                            elif clause.channel == 'color':
                                rec["parameters"]["color"] = clause.attribute
                    
                    all_recommendations.append(rec)
        
        # Trier par score décroissant
        all_recommendations.sort(key=lambda x: x["score"], reverse=True)
        
        return all_recommendations
        
    except Exception as e:
        st.warning(f"⚠️ Lux AutoML error: {e}")
        return []


def _map_lux_to_plotly(lux_chart_type: str) -> str:
    """
    Convertit les types de graphiques Lux vers les types Plotly que nous utilisons.
    """
    mapping = {
        "scatter": "scatter",
        "bar": "bar",
        "histogram": "histogram",
        "heatmap": "heatmap",
        "line": "timeline",
        "geographical": "map",
        "box": "boxplot"
    }
    return mapping.get(lux_chart_type, lux_chart_type)


def _generate_rationale(category: str, vis) -> str:
    """
    Génère une justification basée sur la catégorie Lux et les métadonnées de la visualisation.
    """
    rationales = {
        "Correlation": "Strong statistical correlation detected",
        "Distribution": "Interesting distribution pattern worth visualizing",
        "Occurrence": "Significant frequency patterns in categorical data",
        "Temporal": "Time-based trends detected in the data"
    }
    
    base = rationales.get(category, "Recommended by AutoML analysis")
    
    # Ajouter les colonnes si disponibles
    if hasattr(vis, '_inferred_intent'):
        cols = [c.attribute for c in vis._inferred_intent if hasattr(c, 'attribute')]
        if cols:
            base += f" ({', '.join(cols)})"
    
    # Ajouter le score
    if hasattr(vis, 'score'):
        base += f" - Score: {vis.score:.2f}"
    
    return base


def analyze_with_lux(df: pd.DataFrame, outlier_columns: List[str]) -> Dict:
    """
    Fonction principale d'intégration : combine l'analyse de cohérence thématique avec Lux AutoML.
    
    Args:
        df: DataFrame à analyser
        outlier_columns: Colonnes détectées comme outliers thématiques (à exclure)
    
    Returns:
        Dict contenant la meilleure recommandation et des statistiques
    """
    best_rec = get_automl_recommendation(df, exclude_columns=outlier_columns)
    all_recs = get_all_recommendations(df, exclude_columns=outlier_columns)
    
    return {
        "best_recommendation": best_rec,
        "all_recommendations": all_recs[:5],  # Top 5
        "total_recommendations": len(all_recs),
        "excluded_columns": outlier_columns
    }
