import pandas as pd
import numpy as np
from pathlib import Path
from sklearn.ensemble import RandomForestRegressor
from joblib import dump
from utils import get_features, extract_hour, get_cat_jour
import os
os.environ['PYTHONWARNINGS'] = 'ignore'
os.environ['JOBLIB_VERBOSITY'] = '0' # Force Joblib au silence total

def main():
    all_data = []
    print("Fusion des 31M de lignes en cours...")
    for t in [1, 2, 3]:
        path_nv, path_ph = Path(f"data/validation_2025/NV-{t}T.csv"), Path(f"data/horraires_2025/PH-{t}T.csv")
        if not path_nv.exists(): continue
        df_nv, df_ph = pd.read_csv(path_nv, sep=";"), pd.read_csv(path_ph, sep=";")
        
        df_nv['STIF_KEY'] = df_nv['CODE_STIF_ARRET'].astype(str).str.strip()
        df_ph['STIF_KEY'] = df_ph['CODE_STIF_ARRET'].astype(str).str.strip()
        df_nv['CAT'] = pd.to_datetime(df_nv['JOUR']).apply(get_cat_jour)
        df_ph['CAT'] = df_ph['CAT_JOUR'].astype(str).str.strip()

        df_merged = df_nv.merge(df_ph, on=['STIF_KEY', 'CAT'])
        v = pd.to_numeric(df_merged['NB_VALD' if 'NB_VALD' in df_merged.columns else 'NB_VAL'], errors='coerce').fillna(0)
        p = pd.to_numeric(df_merged['Pourcentage_validations'], errors='coerce').fillna(0)
        df_merged['nb_heure'] = (v * p) / 100
        df_merged['heure'] = df_merged['TRNC_HORR_60'].apply(extract_hour)
        df_merged['jour'] = pd.to_datetime(df_merged['JOUR'])
        all_data.append(df_merged[['jour', 'heure', 'STIF_KEY', 'nb_heure']])

    df_final = pd.concat(all_data)
    df_final = df_final[df_final['STIF_KEY'].str.isdigit()] # Double sécurité anti-ND
    
    X = get_features(df_final)[['dow', 'month', 'heure', 'is_weekend', 'STIF_KEY']]
    X = X.apply(pd.to_numeric).astype(np.float32) # Optimisation RAM
    y = df_final['nb_heure'].astype(np.float32)

    print("Entraînement de l'IA (Expertise 9 mois)...")
    model = RandomForestRegressor(n_estimators=30, max_depth=15, n_jobs=-1, random_state=42)
    model.fit(X, y)
    dump(model, "models/ia_v3.joblib")
    print("Modèle ia_v3.joblib généré.")

if __name__ == "__main__":
    main()