"""
Module d'intégration avec Lux AutoML pour la recommandation de visualisations.
Lux utilise des algorithmes statistiques pour recommander automatiquement les meilleures visualisations.
"""

import pandas as pd
import lux
from typing import List, Dict, Optional


class LuxAutoMLRecommender:
    """
    Utilise Lux AutoML pour générer des recommandations de visualisations
    basées sur des algorithmes statistiques éprouvés.
    """
    
    def __init__(self, df: pd.DataFrame):
        """
        Initialise le recommender avec un DataFrame.
        
        Args:
            df: DataFrame pandas à analyser
        """
        # Activer Lux sur le DataFrame
        self.df = df
        
        # Nettoyer les colonnes outliers détectées manuellement (optionnel)
        self.cleaned_df = df.copy()
        
    def get_recommendations(self, exclude_columns: Optional[List[str]] = None) -> List[Dict]:
        """
        Obtient les recommandations de visualisations de Lux.
        
        Args:
            exclude_columns: Liste optionnelle de colonnes à exclure (outliers thématiques)
        
        Returns:
            Liste de recommandations avec scores et configurations
        """
        # Créer un DataFrame nettoyé si nécessaire
        working_df = self.df.copy()
        if exclude_columns:
            working_df = working_df.drop(columns=exclude_columns, errors='ignore')
        
        # Activer Lux
        working_df._ipython_display_ = lambda: None  # Désactive l'affichage auto
        
        # Générer les recommandations Lux
        working_df._repr_html_()  # Force Lux à analyser le DataFrame
        
        recommendations = []
        
        # Lux génère plusieurs catégories de recommandations
        if hasattr(working_df, 'recommendation'):
            # Correlation (scatter plots)
            if 'Correlation' in working_df.recommendation:
                for vis in working_df.recommendation['Correlation']:
                    recommendations.append(self._convert_lux_to_config(vis, 'correlation'))
            
            # Distribution (histograms)
            if 'Distribution' in working_df.recommendation:
                for vis in working_df.recommendation['Distribution']:
                    recommendations.append(self._convert_lux_to_config(vis, 'distribution'))
            
            # Occurrence (bar charts)
            if 'Occurrence' in working_df.recommendation:
                for vis in working_df.recommendation['Occurrence']:
                    recommendations.append(self._convert_lux_to_config(vis, 'occurrence'))
            
            # Temporal (time series)
            if 'Temporal' in working_df.recommendation:
                for vis in working_df.recommendation['Temporal']:
                    recommendations.append(self._convert_lux_to_config(vis, 'temporal'))
        
        # Trier par score Lux
        recommendations.sort(key=lambda x: x.get('score', 0), reverse=True)
        
        return recommendations
    
    def _convert_lux_to_config(self, lux_vis, category: str) -> Dict:
        """
        Convertit une visualisation Lux en configuration utilisable par notre système.
        
        Args:
            lux_vis: Objet Vis de Lux
            category: Catégorie de la visualisation
        
        Returns:
            Configuration de visualisation standardisée
        """
        config = {
            "score": lux_vis.score if hasattr(lux_vis, 'score') else 0,
            "category": category,
            "lux_object": lux_vis
        }
        
        # Extraire les attributs de la visualisation
        if hasattr(lux_vis, '_inferred_intent'):
            intent = lux_vis._inferred_intent
            
            # Identifier le type de graphique
            mark_type = lux_vis.mark if hasattr(lux_vis, 'mark') else 'unknown'
            
            if mark_type == 'scatter':
                config['chart_type'] = 'scatter'
                config['parameters'] = self._extract_scatter_params(intent)
            elif mark_type == 'bar':
                config['chart_type'] = 'bar'
                config['parameters'] = self._extract_bar_params(intent)
            elif mark_type == 'histogram':
                config['chart_type'] = 'histogram'
                config['parameters'] = self._extract_histogram_params(intent)
            elif mark_type == 'line':
                config['chart_type'] = 'timeline'
                config['parameters'] = self._extract_line_params(intent)
            else:
                config['chart_type'] = mark_type
                config['parameters'] = {}
            
            # Générer une justification basée sur la catégorie Lux
            config['rationale'] = self._generate_rationale(category, intent, lux_vis.score)
            config['insight'] = f"AutoML score: {lux_vis.score:.2f} - Recommended by Lux statistical analysis"
        
        return config
    
    def _extract_scatter_params(self, intent) -> Dict:
        """Extrait les paramètres pour un scatter plot."""
        params = {}
        for clause in intent:
            if clause.channel == 'x':
                params['x'] = clause.attribute
            elif clause.channel == 'y':
                params['y'] = clause.attribute
            elif clause.channel == 'color':
                params['color'] = clause.attribute
        return params
    
    def _extract_bar_params(self, intent) -> Dict:
        """Extrait les paramètres pour un bar chart."""
        params = {}
        for clause in intent:
            if clause.channel == 'x' or clause.data_type == 'nominal':
                params['x'] = clause.attribute
            elif clause.channel == 'y' or clause.data_type == 'quantitative':
                params['y'] = clause.attribute
        return params
    
    def _extract_histogram_params(self, intent) -> Dict:
        """Extrait les paramètres pour un histogramme."""
        params = {}
        for clause in intent:
            if clause.channel == 'x' or clause.data_type == 'quantitative':
                params['x'] = clause.attribute
        return params
    
    def _extract_line_params(self, intent) -> Dict:
        """Extrait les paramètres pour un line chart (time series)."""
        params = {}
        for clause in intent:
            if clause.data_type == 'temporal':
                params['date_column'] = clause.attribute
            elif clause.data_type == 'quantitative':
                params['value_column'] = clause.attribute
        return params
    
    def _generate_rationale(self, category: str, intent, score: float) -> str:
        """Génère une justification basée sur la catégorie Lux."""
        rationales = {
            'correlation': "Strong statistical correlation detected between variables",
            'distribution': "Interesting distribution pattern worth visualizing",
            'occurrence': "Significant frequency patterns in categorical data",
            'temporal': "Time-based trends detected in the data"
        }
        
        base_rationale = rationales.get(category, "Recommended by AutoML analysis")
        
        # Ajouter les colonnes impliquées
        columns = [clause.attribute for clause in intent if hasattr(clause, 'attribute')]
        if columns:
            base_rationale += f" ({', '.join(columns)})"
        
        return base_rationale
    
    def get_top_recommendation(self, exclude_columns: Optional[List[str]] = None) -> Optional[Dict]:
        """
        Retourne la meilleure recommandation selon Lux AutoML.
        
        Args:
            exclude_columns: Colonnes à exclure
        
        Returns:
            Configuration de la meilleure visualisation
        """
        recommendations = self.get_recommendations(exclude_columns)
        return recommendations[0] if recommendations else None


def integrate_with_existing_analyzer(df: pd.DataFrame, outlier_columns: List[str]) -> List[Dict]:
    """
    Fonction d'intégration facile : combine Lux AutoML avec la détection d'outliers existante.
    
    Args:
        df: DataFrame à analyser
        outlier_columns: Colonnes détectées comme outliers thématiques
    
    Returns:
        Liste de recommandations Lux, sans les colonnes outliers
    """
    recommender = LuxAutoMLRecommender(df)
    return recommender.get_recommendations(exclude_columns=outlier_columns)
