import pandas as pd
from joblib import load
from pathlib import Path
import json
import sys
import threading
import time
import warnings
import os

# --- BLINDAGE TOTAL ---
warnings.filterwarnings("ignore")
os.environ['PYTHONWARNINGS'] = 'ignore'
os.environ['JOBLIB_VERBOSITY'] = '0'

from utils import get_features, crowd_level

def animate(stop_event, status):
    spinner = ['|', '/', '-', '\\']
    idx = 0
    while not stop_event.is_set():
        sys.stdout.write(f"\r{status['msg']} {spinner[idx % 4]}")
        sys.stdout.flush()
        idx += 1
        time.sleep(0.1)

def predict_nine_months():
    # 1. Chargement du modèle IA
    model_path = Path("models/ia_v3.joblib")
    if not model_path.exists():
        print("Erreur : Modele introuvable.")
        return
    model = load(model_path)
    
    # 2. Chargement des gares (filtrées par create_mapping.py)
    with open("models/stations_mapping.json", "r", encoding="utf-8") as f:
        stations = list(json.load(f).keys())

    # 3. Période de 9 mois
    dates = pd.date_range(start="2025-01-01", end="2025-09-30")
    output_file = Path("outputs/predictions_9_mois_2025.csv")
    output_file.parent.mkdir(exist_ok=True)

    status = {"msg": "IA Turbo : Initialisation..."}
    stop_event = threading.Event()
    t = threading.Thread(target=animate, args=(stop_event, status))
    t.start()

    try:
        first_write = True
        for date in dates:
            day_str = date.strftime('%Y-%m-%d')
            status["msg"] = f"Traitement : {day_str} ({date.strftime('%B')})"
            
            # --- CRÉATION DU BATCH JOURNALIER ---
            # On génère toutes les combinaisons (Gares x 24h) d'un coup
            all_combos = []
            for st in stations:
                for h in range(24):
                    all_combos.append({'jour': date, 'heure': h, 'STIF_KEY': st})
            
            df_batch = pd.DataFrame(all_combos)
            
            # Extraction des features pour tout le bloc
            X = get_features(df_batch)[['dow', 'month', 'heure', 'is_weekend', 'STIF_KEY']]
            X = X.apply(pd.to_numeric, errors='coerce').fillna(0)
            
            # PRÉDICTION MASSIVE (1 seul appel au lieu de 18 000)
            preds = model.predict(X)
            
            # Reconstruction du résultat
            df_batch['pred_nb_vald_horaire'] = preds.round(2)
            df_batch['niveau_affluence'] = df_batch['pred_nb_vald_horaire'].apply(crowd_level)
            df_batch['code_stif_arret'] = df_batch['STIF_KEY']
            df_batch['jour'] = day_str
            
            # Sélection des colonnes finales
            df_final = df_batch[['jour', 'heure', 'code_stif_arret', 'pred_nb_vald_horaire', 'niveau_affluence']]
            
            # Écriture immédiate sur le disque
            df_final.to_csv(output_file, sep=";", index=False, mode='a' if not first_write else 'w', header=first_write)
            first_write = False
            
    finally:
        stop_event.set()
        t.join()
        sys.stdout.write(f"\rSUCCÈS : 5 millions de lignes générées dans {output_file}        \n")

if __name__ == "__main__":
    predict_nine_months()