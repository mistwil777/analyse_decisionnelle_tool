# Analyse Décisionnelle Automatique

Application Streamlit pour l'analyse automatique de fichiers CSV avec intelligence artificielle.

## Installation

1. Créer l'environnement virtuel :
```bash
python -m venv .venv
```

2. Activer l'environnement virtuel :
```bash
# Windows
.venv\Scripts\activate

# Linux/Mac
source .venv/bin/activate
```

3. Installer les dépendances :
```bash
pip install -r requirements.txt
```

4. Configurer les secrets :
Créer le fichier `.streamlit/secrets.toml` avec votre clé API Groq :
```toml
GROQ_API_KEY = "votre_clé_api_ici"
```

## Utilisation

```bash
streamlit run main.py
```

## Fonctionnalités

- Upload de fichiers CSV
- Analyse automatique avec IA (Groq)
- Visualisations interactives avec Plotly
- Interface utilisateur intuitive

## Structure du projet

```
test_csv_streamlit/
├── .venv/              # Environnement virtuel
├── .streamlit/         # Configuration Streamlit
│   └── secrets.toml    # Clés API (non versionné)
├── main.py             # Application principale
├── requirements.txt    # Dépendances Python
├── .gitignore         # Fichiers à ignorer par Git
└── README.md          # Documentation
```
