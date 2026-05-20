import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path

def generate_visuals():
    file_path = Path("outputs/predictions_9_mois_2025.csv")
    if not file_path.exists():
        print("Erreur : Le fichier de predictions est introuvable.")
        return

    print("Chargement des 5 millions de lignes pour l'affichage...")
    # On charge uniquement les colonnes necessaires pour gagner de la RAM
    df = pd.read_csv(file_path, sep=";", usecols=['jour', 'pred_nb_vald_horaire', 'code_stif_arret'])
    
    # 1. Conversion de la date
    df['jour'] = pd.to_datetime(df['jour'])
    df['mois'] = df['jour'].dt.strftime('%m - %B')

    # --- GRAPHIQUE 1 : EVOLUTION MENSUELLE GLOBALE ---
    plt.figure(figsize=(12, 6))
    monthly_trend = df.groupby('mois')['pred_nb_vald_horaire'].sum()
    monthly_trend.plot(kind='line', marker='o', color='#2ecc71', linewidth=3)
    
    plt.title("Évolution de l'Affluence Totale du Réseau (9 mois - 2025)", fontsize=14)
    plt.ylabel("Nombre total de validations")
    plt.xlabel("Mois")
    plt.grid(True, linestyle='--', alpha=0.7)
    plt.savefig("outputs/evolution_9_mois.png")
    print("-> Graphique d'evolution sauvegarde : outputs/evolution_9_mois.png")

    # --- GRAPHIQUE 2 : TOP 10 DES GARES LES PLUS FREQUENTEES ---
    plt.figure(figsize=(12, 6))
    top_stations = df.groupby('code_stif_arret')['pred_nb_vald_horaire'].sum().nlargest(10)
    
    # On essaie de remettre les noms des gares si le mapping est dispo
    import json
    try:
        with open("models/stations_mapping.json", "r", encoding="utf-8") as f:
            mapping = json.load(f)
        top_stations.index = [f"{mapping.get(str(idx), idx)}" for idx in top_stations.index]
    except:
        pass

    sns.barplot(x=top_stations.values, y=top_stations.index, palette="viridis")
    plt.title("Top 10 des Gares les plus fréquentées (Prévisions IA)", fontsize=14)
    plt.xlabel("Total des validations sur 9 mois")
    plt.savefig("outputs/top_10_gares.png")
    print("-> Graphique Top 10 sauvegarde : outputs/top_10_gares.png")
    
    plt.show()

if __name__ == "__main__":
    generate_visuals()