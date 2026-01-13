"""
Module de vérification des modèles Groq disponibles.
Utilise l'API officielle pour lister les modèles actifs dynamiquement.
"""

from groq import Groq, APIConnectionError, AuthenticationError
from typing import List, Optional
import streamlit as st


def get_available_models_dynamic(client: Groq, filter_keywords: Optional[List[str]] = None) -> List[str]:
    """
    Récupère la liste dynamique des modèles actifs depuis l'API Groq.
    
    Args:
        client: Instance du client Groq initialisé avec une clé API
        filter_keywords: Mots-clés optionnels pour filtrer les modèles (ex: ['llama', 'mixtral'])
    
    Returns:
        list: Liste des IDs de modèles disponibles, triés par préférence (70b > 8b)
    
    Raises:
        Affiche des erreurs Streamlit et peut stopper l'app en cas d'erreur critique
    """
    if filter_keywords is None:
        filter_keywords = ["llama", "mixtral", "gemma"]
    
    try:
        # Récupère la liste officielle des modèles depuis l'API
        models_response = client.models.list()
        
        # Filtre pour ne garder que les modèles de chat (exclut whisper, etc.)
        available_ids = []
        for model in models_response.data:
            # Vérifie si le modèle contient un des mots-clés
            if any(keyword in model.id.lower() for keyword in filter_keywords):
                available_ids.append(model.id)
        
        # Tri par préférence : modèles "70b" et "versatile" en premier
        def model_priority(model_id: str) -> int:
            """Score de priorité : plus le score est bas, plus prioritaire"""
            score = 0
            if "70b" in model_id:
                score -= 100
            elif "8b" in model_id:
                score += 50
            if "versatile" in model_id:
                score -= 10
            if "instant" in model_id:
                score += 20
            return score
        
        available_ids.sort(key=model_priority)
        
        return available_ids

    except AuthenticationError:
        st.error("⛔ **Erreur critique** : Clé API Groq invalide. Vérifiez votre fichier `.streamlit/secrets.toml`.")
        st.stop()
    except APIConnectionError:
        st.error("📡 **Erreur de connexion** : Impossible de joindre l'API Groq. Vérifiez votre connexion Internet.")
        return []
    except Exception as e:
        st.error(f"❌ **Erreur inattendue** lors de la récupération des modèles : {e}")
        return []


# Conserve l'ancienne fonction pour compatibilité (deprecated)
def check_available_models(client, models_to_test=None):
    """
    DEPRECATED: Utilise get_available_models_dynamic() à la place.
    Cette fonction fait des appels d'inférence inutiles.
    """
    st.warning("⚠️ Utilisation de l'ancienne méthode de vérification (lente). Migration recommandée.")
    return get_available_models_dynamic(client)


def get_active_model(client, filter_keywords=None):
    """
    Retourne le premier modèle disponible (le plus performant).
    
    Args:
        client: Instance du client Groq initialisé avec une clé API
        filter_keywords: Mots-clés optionnels pour filtrer les modèles
    
    Returns:
        str or None: Nom du meilleur modèle disponible, ou None si aucun n'est disponible
    """
    available = get_available_models_dynamic(client, filter_keywords)
    return available[0] if available else None

