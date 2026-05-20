import subprocess
import sys
from pathlib import Path

def run_script(script_path, description):
    print(f"\n" + "="*60)
    print(f" ACTION : {description}")
    print("="*60)
    try:
        # Exécution du script avec redirection des erreurs pour un terminal propre
        subprocess.run([sys.executable, script_path], check=True)
        return True
    except subprocess.CalledProcessError as e:
        print(f"\n [!] ERREUR CRITIQUE lors de : {description}")
        return False

def main():
    # 1. Nettoyage et création du mapping (Indispensable pour supprimer les 'ND')
    # Assure-toi que src/create_mapping.py est la version qui utilise .isdigit()
    if not run_script("src/create_mapping.py", "Nettoyage du referentiel (Suppression des stations invalides)"):
        return

    # 2. Entrainement (Seulement si le modele n'existe pas)
    model_path = Path("models/ia_v3.joblib")
    if not model_path.exists():
        if not run_script("src/train_v3.py", "Entrainement lourd (31 Millions de lignes)"):
            return
    else:
        print("\n -> Modele ia_v3.joblib deja detecte. On passe a la suite.")

    # 3. Prediction massive des 9 mois avec Spinner
    # Utilise la version de predict_hourly.py avec le threading pour le spinner
    if not run_script("src/predict_hourly.py", "IA : Generation des 9 mois"):
        return

    # 4. Rapport final
    print("\n" + "!"*60)
    print(" SUCCES TOTAL : Toutes les donnees sont dans outputs/")
    print("!"*60)
    
    if Path("src/dashboard.py").exists():
        run_script("src/dashboard.py", "Affichage de l'apercu final")

if __name__ == "__main__":
    main()