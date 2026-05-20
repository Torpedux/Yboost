import os
from flask import Flask, render_template
import pandas as pd
import json
from pathlib import Path

app = Flask(__name__)

# Configuration des chemins
BASE_DIR = Path(__file__).parent
CSV_PATH = BASE_DIR / "outputs" / "predictions_9_mois_2025.csv"
MAPPING_PATH = BASE_DIR / "models" / "stations_mapping.json"

def get_crowd_logic(val):
    """Associe un label et un poids (1-5) pour le tri."""
    if val < 20:   return "Très Faible", 1
    if val < 100:  return "Faible", 2
    if val < 250:  return "Modéré", 3
    if val < 500:  return "Élevé", 4
    return "Critique", 5

@app.route('/')
def index():
    if not CSV_PATH.exists():
        return "<h1>Fichier CSV introuvable. Veuillez relancer l'IA.</h1>"
    
    # Chargement du mapping
    mapping = {}
    if MAPPING_PATH.exists():
        with open(MAPPING_PATH, "r", encoding="utf-8") as f:
            mapping = json.load(f)

    # Lecture des données (10 000 lignes pour tester le tri sans ramer)
    df = pd.read_csv(CSV_PATH, sep=";", nrows=10000)
    
    # Application du mapping et de la logique de tri
    df['nom_gare'] = df['code_stif_arret'].astype(str).map(mapping).fillna("Gare inconnue")
    
    # On génère les labels et les poids
    res = df['pred_nb_vald_horaire'].apply(get_crowd_logic)
    df['niveau_affluence'] = [x[0] for x in res]
    df['niveau_poids'] = [x[1] for x in res]
    
    stations_data = df.to_dict(orient='records')
    return render_template('index.html', stations=stations_data)

if __name__ == '__main__':
    print(f"\nDashboard IA actif sur : http://127.0.0.1:5000\n")
    app.run(debug=True, port=5000)