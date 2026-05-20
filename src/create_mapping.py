import pandas as pd
import json
from pathlib import Path

def main():
    df = pd.read_csv("data/horraires_2025/PH-1T.csv", sep=";")
    mapping = {}
    for code, nom in zip(df.CODE_STIF_ARRET, df.LIBELLE_ARRET):
        s_code = str(code).strip()
        # On ne garde que les vrais codes (chiffres uniquement)
        if s_code.isdigit():
            mapping[s_code] = str(nom).strip()
    
    Path("models").mkdir(exist_ok=True)
    with open("models/stations_mapping.json", "w", encoding="utf-8") as f:
        json.dump(mapping, f, ensure_ascii=False, indent=4)
    print(f"Référentiel créé : {len(mapping)} stations valides (ND supprimés).")

if __name__ == "__main__":
    main()