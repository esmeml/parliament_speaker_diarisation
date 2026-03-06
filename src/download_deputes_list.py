import pandas as pd
from pathlib import Path

def download_raw_deputes():
    # URL officielle (17ème législature - Janvier 2026)
    url = "https://data.assemblee-nationale.fr/static/openData/repository/17/amo/deputes_actifs_csv_opendata/liste_deputes_excel.csv"
    
    # Chemin vers ton dossier data/raw
    output_path = Path(r"C:\Users\noara\OneDrive\Documents\3I\ProjetNN\data\raw\liste_deputes_raw.csv")
    
    # Création du dossier si nécessaire
    output_path.parent.mkdir(parents=True, exist_ok=True)

    try:
        print(f"📡 Téléchargement du fichier brut...")
        
        # Lecture brute (on garde l'encodage latin-1 car c'est le standard de l'AN)
        df = pd.read_csv(url, sep=';', encoding='latin-1')
        
        # Sauvegarde directe sans modification
        df.to_csv(output_path, index=False, sep=';', encoding='utf-8-sig')
        
        print(f"✅ Fichier sauvegardé avec succès dans : {output_path}")
        print(f"📊 Nombre de lignes récupérées : {len(df)}")
        return df

    except Exception as e:
        print(f"❌ Erreur lors du téléchargement : {e}")
        return None

# Lancer la récupération
#download_raw_deputes()