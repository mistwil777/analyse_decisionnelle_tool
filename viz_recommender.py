"""
Module de recommandation de visualisations basé sur des règles statistiques.
Implémente la logique mathématique AVANT l'intervention du LLM.
"""

import pandas as pd
from typing import Dict, List, Tuple
from data_analyzer import DataAnalyzer


class VizRecommender:
    """
    Recommande des visualisations basées sur des règles mathématiques et statistiques.
    Cette approche ne dépend PAS du LLM - c'est de la logique pure.
    """
    
    def __init__(self, df: pd.DataFrame, analysis_results: Dict):
        self.df = df
        self.analysis = analysis_results
        self.recommendations = []
    
    def recommend(self) -> List[Dict]:
        """
        Génère une liste de recommandations de visualisations avec scores.
        Retourne une liste triée par pertinence (score décroissant).
        """
        self.recommendations = []
        
        # Filtrer les colonnes exploitables (exclure outliers thématiques et colonnes ID)
        usable_columns = self._get_usable_columns()
        
        # Règles de recommandation
        self._recommend_univariate(usable_columns)
        self._recommend_bivariate(usable_columns)
        self._recommend_multivariate(usable_columns)
        self._recommend_temporal(usable_columns)
        
        # Trier par score
        self.recommendations.sort(key=lambda x: x["score"], reverse=True)
        
        return self.recommendations
    
    def _get_usable_columns(self) -> Dict[str, List[str]]:
        """Filtre les colonnes exploitables en excluant les outliers et identifiants."""
        outliers = self.analysis["thematic_coherence"]["outlier_columns"]
        
        usable = {
            "numeric": [],
            "categorical": [],
            "datetime": []
        }
        
        for col_info in self.analysis["columns_analysis"]:
            col_name = col_info["name"]
            
            # Exclure les outliers thématiques
            if col_name in outliers:
                continue
            
            # Exclure les identifiants
            if col_info["cardinality"] == "identifier":
                continue
            
            # Exclure les colonnes avec trop de valeurs manquantes
            if col_info["missing_percentage"] > 50:
                continue
            
            # Catégoriser
            col_type = col_info["column_type"]
            if col_type == "numeric" and col_info.get("is_valid", False):
                usable["numeric"].append(col_name)
            elif col_type == "categorical" and col_info.get("is_valid", False):
                # Exclure les catégories trop nombreuses
                if col_info["cardinality"] in ["low", "medium"]:
                    usable["categorical"].append(col_name)
            elif col_type == "datetime" and col_info.get("is_valid", False):
                usable["datetime"].append(col_name)
        
        return usable
    
    def _recommend_univariate(self, usable_columns: Dict[str, List[str]]):
        """Recommandations pour l'analyse univariée (une seule variable)."""
        
        # RÈGLE 1: Histogramme pour distributions numériques
        for col in usable_columns["numeric"]:
            col_info = self._get_column_info(col)
            
            score = 70  # Score de base
            
            # Bonus si la distribution est intéressante
            if col_info.get("skewness", 0) != 0:
                score += 10  # Distribution asymétrique = intéressant
            
            # Bonus s'il y a des outliers
            if col_info.get("outliers_percentage", 0) > 5:
                score += 15  # Outliers visibles = histogram utile
            
            self.recommendations.append({
                "chart_type": "histogram",
                "score": score,
                "parameters": {
                    "x": col,
                    "nbins": col_info.get("optimal_bins", 30)
                },
                "rationale": f"Distribution of {col} (skewness: {col_info.get('skewness', 0):.2f})",
                "insight": self._generate_insight_histogram(col_info)
            })
        
        # RÈGLE 2: Boxplot pour détecter outliers
        for col in usable_columns["numeric"]:
            col_info = self._get_column_info(col)
            
            if col_info.get("outliers_count", 0) > 0:
                score = 75 + min(col_info.get("outliers_percentage", 0), 20)
                
                self.recommendations.append({
                    "chart_type": "boxplot",
                    "score": score,
                    "parameters": {"y": col},
                    "rationale": f"Outlier detection for {col} ({col_info.get('outliers_count', 0)} outliers detected)",
                    "insight": f"{col_info.get('outliers_percentage', 0):.1f}% of values are statistical outliers"
                })
        
        # RÈGLE 3: Bar chart pour catégories (si cardinalité faible)
        for col in usable_columns["categorical"]:
            col_info = self._get_column_info(col)
            
            if col_info.get("unique_count", 0) <= 20:
                score = 80
                
                # Bonus si la distribution est déséquilibrée (plus intéressant visuellement)
                if not col_info.get("is_balanced", True):
                    score += 10
                
                self.recommendations.append({
                    "chart_type": "bar",
                    "score": score,
                    "parameters": {"x": col},
                    "rationale": f"Categorical distribution of {col} ({col_info.get('unique_count', 0)} categories)",
                    "insight": f"Most frequent: {col_info.get('most_frequent_value', 'N/A')} ({col_info.get('most_frequent_percentage', 0):.1f}%)"
                })
        
        # RÈGLE 4: Pie chart (seulement si ≤7 catégories et distribution intéressante)
        for col in usable_columns["categorical"]:
            col_info = self._get_column_info(col)
            
            if 2 <= col_info.get("unique_count", 0) <= 7:
                score = 60  # Score plus faible que bar (moins informatif)
                
                self.recommendations.append({
                    "chart_type": "pie",
                    "score": score,
                    "parameters": {"names": col},
                    "rationale": f"Part-to-whole comparison of {col}",
                    "insight": "Shows proportional breakdown"
                })
    
    def _recommend_bivariate(self, usable_columns: Dict[str, List[str]]):
        """Recommandations pour l'analyse bivariée (relation entre 2 variables)."""
        
        # RÈGLE 5: Scatter plot pour corrélations numériques
        correlations = self.analysis["correlations"]
        if correlations["has_correlations"]:
            for corr_pair in correlations["pairs"]:
                score = 90 if corr_pair["strength"] == "strong" else 75
                
                self.recommendations.append({
                    "chart_type": "scatter",
                    "score": score,
                    "parameters": {
                        "x": corr_pair["column1"],
                        "y": corr_pair["column2"]
                    },
                    "rationale": f"{corr_pair['strength'].capitalize()} correlation detected (r={corr_pair['correlation']:.2f})",
                    "insight": f"{'Positive' if corr_pair['correlation'] > 0 else 'Negative'} relationship: as {corr_pair['column1']} increases, {corr_pair['column2']} {'increases' if corr_pair['correlation'] > 0 else 'decreases'}"
                })
        
        # RÈGLE 6: Boxplot groupé (numérique vs catégoriel)
        for num_col in usable_columns["numeric"]:
            for cat_col in usable_columns["categorical"]:
                cat_info = self._get_column_info(cat_col)
                
                # Seulement si peu de catégories
                if cat_info.get("unique_count", 0) <= 10:
                    score = 70
                    
                    self.recommendations.append({
                        "chart_type": "boxplot_grouped",
                        "score": score,
                        "parameters": {
                            "x": cat_col,
                            "y": num_col
                        },
                        "rationale": f"Compare {num_col} distribution across {cat_col} categories",
                        "insight": f"Reveals how {num_col} varies by {cat_col}"
                    })
    
    def _recommend_multivariate(self, usable_columns: Dict[str, List[str]]):
        """Recommandations pour l'analyse multivariée (3+ variables)."""
        
        # RÈGLE 7: Heatmap de corrélation (si ≥3 variables numériques)
        if len(usable_columns["numeric"]) >= 3:
            score = 85
            
            self.recommendations.append({
                "chart_type": "heatmap",
                "score": score,
                "parameters": {
                    "columns": usable_columns["numeric"]
                },
                "rationale": f"Correlation matrix of {len(usable_columns['numeric'])} numerical variables",
                "insight": "Shows all pairwise correlations simultaneously"
            })
    
    def _recommend_temporal(self, usable_columns: Dict[str, List[str]]):
        """Recommandations pour l'analyse temporelle."""
        
        # RÈGLE 8: Timeline pour séries temporelles
        for date_col in usable_columns["datetime"]:
            for num_col in usable_columns["numeric"]:
                score = 95  # Score très élevé pour les time series
                
                date_info = self._get_column_info(date_col)
                
                self.recommendations.append({
                    "chart_type": "timeline",
                    "score": score,
                    "parameters": {
                        "date_column": date_col,
                        "value_column": num_col
                    },
                    "rationale": f"Time series analysis of {num_col} over {date_col}",
                    "insight": f"Track trends over {date_info.get('time_span_days', 0)} days ({date_info.get('frequency', 'unknown')} frequency)"
                })
    
    def _get_column_info(self, col_name: str) -> Dict:
        """Récupère les informations d'analyse d'une colonne."""
        for col_info in self.analysis["columns_analysis"]:
            if col_info["name"] == col_name:
                return col_info
        return {}
    
    def _generate_insight_histogram(self, col_info: Dict) -> str:
        """Génère un insight automatique pour un histogramme."""
        skew = col_info.get("skewness", 0)
        
        if skew > 1:
            return "Distribution is right-skewed (tail extends to the right)"
        elif skew < -1:
            return "Distribution is left-skewed (tail extends to the left)"
        elif col_info.get("is_normal_distribution", False):
            return "Distribution follows a normal (bell curve) pattern"
        else:
            return "Distribution shows interesting patterns worth exploring"
    
    def get_top_recommendation(self) -> Dict:
        """Retourne la meilleure recommandation (score le plus élevé)."""
        if self.recommendations:
            return self.recommendations[0]
        return None
