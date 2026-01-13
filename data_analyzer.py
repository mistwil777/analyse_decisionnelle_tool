"""
Module d'analyse statistique des données.
Fournit une base mathématique objective pour les recommandations de visualisation.
"""

import pandas as pd
import numpy as np
from scipy import stats
from typing import Dict, List, Tuple, Optional


class DataAnalyzer:
    """Analyse statistique approfondie d'un DataFrame."""
    
    def __init__(self, df: pd.DataFrame):
        self.df = df
        self.analysis_results = {}
        
    def analyze(self) -> Dict:
        """
        Effectue une analyse complète du dataset.
        Retourne un dictionnaire avec tous les résultats statistiques.
        """
        # Protection contre DataFrame vide
        if len(self.df) == 0 or len(self.df.columns) == 0:
            return {
                "overview": {"error": "DataFrame vide"},
                "columns_analysis": [],
                "correlations": {},
                "thematic_coherence": {"outlier_columns": []},
                "quality_score": 0.0
            }
        
        self.analysis_results = {
            "overview": self._analyze_overview(),
            "columns_analysis": self._analyze_columns(),
            "correlations": self._analyze_correlations(),
            "thematic_coherence": self._detect_thematic_coherence(),
            "quality_score": self._compute_quality_score()
        }
        return self.analysis_results
    
    def _analyze_overview(self) -> Dict:
        """Analyse générale du dataset."""
        return {
            "row_count": len(self.df),
            "column_count": len(self.df.columns),
            "memory_usage_mb": self.df.memory_usage(deep=True).sum() / 1024**2,
            "missing_percentage": (self.df.isnull().sum().sum() / (len(self.df) * len(self.df.columns))) * 100,
            "duplicates_count": self.df.duplicated().sum()
        }
    
    def _analyze_columns(self) -> List[Dict]:
        """Analyse détaillée de chaque colonne."""
        columns_info = []
        
        for col in self.df.columns:
            col_info = {
                "name": col,
                "dtype": str(self.df[col].dtype),
                "missing_count": int(self.df[col].isnull().sum()),
                "missing_percentage": (self.df[col].isnull().sum() / len(self.df)) * 100,
                "unique_count": int(self.df[col].nunique()),
                "cardinality": self._classify_cardinality(col)
            }
            
            # Analyse spécifique selon le type
            if pd.api.types.is_numeric_dtype(self.df[col]):
                col_info.update(self._analyze_numeric_column(col))
            elif pd.api.types.is_datetime64_any_dtype(self.df[col]):
                col_info.update(self._analyze_datetime_column(col))
            else:
                col_info.update(self._analyze_categorical_column(col))
            
            columns_info.append(col_info)
        
        return columns_info
    
    def _classify_cardinality(self, col: str) -> str:
        """Classifie la cardinalité d'une colonne."""
        # Protection contre DataFrame vide
        if len(self.df) == 0:
            return "unknown"
        
        unique_ratio = self.df[col].nunique() / len(self.df)
        
        if unique_ratio > 0.95:
            return "identifier"  # ID, clé primaire
        elif unique_ratio > 0.5:
            return "high"  # Texte libre, noms
        elif self.df[col].nunique() <= 20:
            return "low"  # Catégories
        else:
            return "medium"
    
    def _analyze_numeric_column(self, col: str) -> Dict:
        """Analyse statistique d'une colonne numérique."""
        data = self.df[col].dropna()
        
        if len(data) == 0:
            return {"column_type": "numeric", "is_valid": False}
        
        # Statistiques descriptives
        stats_dict = {
            "column_type": "numeric",
            "is_valid": True,
            "min": float(data.min()),
            "max": float(data.max()),
            "mean": float(data.mean()),
            "median": float(data.median()),
            "std": float(data.std()),
            "skewness": float(data.skew()),
            "kurtosis": float(data.kurtosis())
        }
        
        # Détection d'outliers (méthode IQR)
        Q1 = data.quantile(0.25)
        Q3 = data.quantile(0.75)
        IQR = Q3 - Q1
        outliers = ((data < (Q1 - 1.5 * IQR)) | (data > (Q3 + 1.5 * IQR))).sum()
        stats_dict["outliers_count"] = int(outliers)
        stats_dict["outliers_percentage"] = (outliers / len(data)) * 100
        
        # Distribution normale ?
        if len(data) > 8:  # shapiro-wilk nécessite au moins 8 valeurs
            _, p_value = stats.shapiro(data.sample(min(5000, len(data))))
            stats_dict["is_normal_distribution"] = p_value > 0.05
        
        # Nombre de bins optimal pour histogramme (règle de Sturges)
        stats_dict["optimal_bins"] = int(np.ceil(np.log2(len(data)) + 1))
        
        return stats_dict
    
    def _analyze_categorical_column(self, col: str) -> Dict:
        """Analyse d'une colonne catégorielle."""
        data = self.df[col].dropna()
        
        if len(data) == 0:
            return {"column_type": "categorical", "is_valid": False}
        
        value_counts = data.value_counts()
        
        return {
            "column_type": "categorical",
            "is_valid": True,
            "most_frequent_value": str(value_counts.index[0]),
            "most_frequent_count": int(value_counts.iloc[0]),
            "most_frequent_percentage": (value_counts.iloc[0] / len(data)) * 100,
            "top_5_values": value_counts.head(5).to_dict(),
            "is_balanced": value_counts.std() / value_counts.mean() < 0.5  # Distribution équilibrée ?
        }
    
    def _analyze_datetime_column(self, col: str) -> Dict:
        """Analyse d'une colonne temporelle."""
        data = self.df[col].dropna()
        
        if len(data) == 0:
            return {"column_type": "datetime", "is_valid": False}
        
        return {
            "column_type": "datetime",
            "is_valid": True,
            "min_date": str(data.min()),
            "max_date": str(data.max()),
            "time_span_days": (data.max() - data.min()).days,
            "is_time_series": True,
            "frequency": self._detect_frequency(data)
        }
    
    def _detect_frequency(self, dates: pd.Series) -> str:
        """Détecte la fréquence d'une série temporelle."""
        if len(dates) < 2:
            return "unknown"
        
        sorted_dates = dates.sort_values()
        diffs = sorted_dates.diff().dropna()
        median_diff = diffs.median()
        
        if median_diff <= pd.Timedelta(days=1):
            return "daily"
        elif median_diff <= pd.Timedelta(days=7):
            return "weekly"
        elif median_diff <= pd.Timedelta(days=31):
            return "monthly"
        elif median_diff <= pd.Timedelta(days=365):
            return "yearly"
        else:
            return "irregular"
    
    def _analyze_correlations(self) -> Dict:
        """Analyse les corrélations entre colonnes numériques."""
        numeric_cols = self.df.select_dtypes(include=[np.number]).columns
        
        if len(numeric_cols) < 2:
            return {"has_correlations": False, "pairs": []}
        
        corr_matrix = self.df[numeric_cols].corr()
        
        # Trouver les paires fortement corrélées (|r| > 0.5)
        strong_correlations = []
        for i in range(len(corr_matrix.columns)):
            for j in range(i+1, len(corr_matrix.columns)):
                corr_value = corr_matrix.iloc[i, j]
                if abs(corr_value) > 0.5:
                    strong_correlations.append({
                        "column1": corr_matrix.columns[i],
                        "column2": corr_matrix.columns[j],
                        "correlation": float(corr_value),
                        "strength": "strong" if abs(corr_value) > 0.7 else "moderate"
                    })
        
        return {
            "has_correlations": len(strong_correlations) > 0,
            "pairs": strong_correlations,
            "matrix": corr_matrix.to_dict()
        }
    
    def _detect_thematic_coherence(self) -> Dict:
        """
        Détecte les colonnes qui semblent hors contexte par rapport au thème principal.
        Utilise l'analyse de contenu des valeurs (pas seulement les noms).
        """
        columns_themes = []
        
        for col in self.df.columns:
            # Extraction d'échantillons de valeurs
            sample = self.df[col].dropna().astype(str).head(10).tolist()
            
            # Analyse sémantique basique par mots-clés
            themes = {
                "automotive": ["car", "vehicle", "model", "brand", "engine", "wheel", "speed", "fuel"],
                "health": ["health", "disease", "medical", "patient", "symptom", "diagnosis", "allergic"],
                "finance": ["price", "cost", "revenue", "profit", "payment", "balance", "account"],
                "geography": ["country", "city", "region", "location", "address", "postal"],
                "temporal": ["date", "time", "year", "month", "day", "timestamp"]
            }
            
            detected_themes = []
            col_lower = col.lower()
            sample_text = " ".join([str(v).lower() for v in sample])
            
            for theme_name, keywords in themes.items():
                if any(keyword in col_lower or keyword in sample_text for keyword in keywords):
                    detected_themes.append(theme_name)
            
            columns_themes.append({
                "column": col,
                "detected_themes": detected_themes if detected_themes else ["generic"]
            })
        
        # Identifier le thème dominant
        all_themes = [theme for col_data in columns_themes for theme in col_data["detected_themes"]]
        if all_themes:
            theme_counts = pd.Series(all_themes).value_counts()
            dominant_theme = theme_counts.index[0] if theme_counts.iloc[0] > 1 else "mixed"
        else:
            dominant_theme = "generic"
        
        # Identifier les colonnes outliers
        outlier_columns = []
        if dominant_theme != "mixed" and dominant_theme != "generic":
            for col_data in columns_themes:
                themes = col_data["detected_themes"]
                if dominant_theme not in themes and "generic" not in themes:
                    outlier_columns.append(col_data["column"])
        
        return {
            "dominant_theme": dominant_theme,
            "columns_themes": columns_themes,
            "outlier_columns": outlier_columns,
            "is_coherent": len(outlier_columns) == 0
        }
    
    def _compute_quality_score(self) -> Dict:
        """Calcule un score de qualité global du dataset."""
        missing_rate = (self.df.isnull().sum().sum() / (len(self.df) * len(self.df.columns)))
        duplicate_rate = self.df.duplicated().sum() / len(self.df)
        
        quality_score = 100 - (missing_rate * 50) - (duplicate_rate * 30)
        
        return {
            "overall_score": max(0, min(100, quality_score)),
            "missing_data_penalty": missing_rate * 50,
            "duplicate_penalty": duplicate_rate * 30,
            "rating": "excellent" if quality_score > 90 else "good" if quality_score > 70 else "fair" if quality_score > 50 else "poor"
        }
