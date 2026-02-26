import os
import io
import json
import requests
import pandas as pd
import numpy as np
import yt_dlp
from pathlib import Path
from lxml import etree

# ==========================================
# 1. CONFIGURATION DES CHEMINS
# ==========================================
ROOT_DIR = Path(r"C:\Users\noara\OneDrive\Documents\3I\ProjetNN")
RAW_DIR = ROOT_DIR / "data" / "raw"
PROCESSED_DIR = ROOT_DIR / "data" / "processed"
AUDIO_RAW_DIR = RAW_DIR / "audio"

# Fichiers
FILE_MANUEL = RAW_DIR / "infos_seances_manuel_janvier.csv"
FILE_DEPUTES_RAW = RAW_DIR / "liste_deputes_raw.csv"
FILE_DATASET_FINAL = PROCESSED_DIR / "dataset_janvier_final.csv"

# URLs
URL_LISTE_DEPUTES = "https://data.assemblee-nationale.fr/static/openData/repository/17/amo/deputes_actifs_csv_opendata/liste_deputes_excel.csv"
NS = {'ns': 'http://schemas.assemblee-nationale.fr/referentiel'}

# ==========================================
# 2. FONCTIONS DE PRÉPARATION
# ==========================================

def initialisation_environnement():
    """Crée l'arborescence de dossiers."""
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    AUDIO_RAW_DIR.mkdir(parents=True, exist_ok=True)
    print("✅ Dossiers créés.")

def recuperer_referentiel_deputes():
    """Télécharge la liste brute des députés."""
    print(f"📡 Téléchargement des députés...")
    try:
        response = requests.get(URL_LISTE_DEPUTES, timeout=20)
        response.raise_for_status()
        with open(FILE_DEPUTES_RAW, 'wb') as f:
            f.write(response.content)
        print(f"✅ Référentiel sauvegardé.")
    except Exception as e:
        print(f"❌ Erreur députés : {e}")

def extraire_donnees_seance(uid):
    """Analyse le XML pour extraire les orateurs et métadonnées."""
    url = f"https://www.assemblee-nationale.fr/dyn/opendata/{uid}.xml"
    try:
        r = requests.get(url, timeout=15)
        r.raise_for_status()
        tree = etree.parse(io.BytesIO(r.content))
        
        # Orateurs ordonnés
        nodes = tree.xpath('//ns:orateur', namespaces=NS)
        ordered_speakers = []
        seen = set()
        order = 1
        for n in nodes:
            nom = n.xpath('./ns:nom/text()', namespaces=NS)
            id_act = n.xpath('./ns:id/text()', namespaces=NS)
            n_str = nom[0].replace('\xa0', ' ') if nom else "Inconnu"
            i_str = id_act[0] if id_act else "N/A"
            if i_str not in seen:
                ordered_speakers.append({"ordre": order, "nom": n_str, "id": i_str})
                seen.add(i_str)
                order += 1

        stimes = [float(s) for s in tree.xpath('//@stime') if s]
        duration = (max(stimes) - min(stimes)) / 60 if stimes else 0
        return {
            "nb_orateurs": len(ordered_speakers),
            "orateurs_details": json.dumps(ordered_speakers, ensure_ascii=False),
            "duree_min": round(duration, 2),
            "nb_interventions": len(stimes)
        }
    except:
        return {"nb_orateurs": 0, "orateurs_details": "[]", "duree_min": 0, "nb_interventions": 0}

def traiter_dataset_seances():
    """Génère le dataset enrichi dans processed/."""
    if not FILE_MANUEL.exists():
        print(f"❌ {FILE_MANUEL.name} absent.")
        return False
    
    df = pd.read_csv(FILE_MANUEL, sep=';', dtype={'uid': str})
    df = df.loc[:, ~df.columns.str.contains('^Unnamed')]
    
    results = [extraire_donnees_seance(uid) for uid in df['uid']]
    df_enriched = pd.concat([df, pd.DataFrame(results)], axis=1)
    df_enriched.to_csv(FILE_DATASET_FINAL, index=False, sep=';', encoding='utf-8-sig')
    print(f"✨ Dataset final généré.")
    return True

# ==========================================
# 3. FONCTION DE TÉLÉCHARGEMENT AUDIO
# ==========================================

def telecharger_audio_depuis_dataset():
    """Parcourt le dataset final et télécharge les WAV."""
    if not FILE_DATASET_FINAL.exists():
        print("❌ Dataset introuvable pour le téléchargement.")
        return

    df = pd.read_csv(FILE_DATASET_FINAL, sep=';')
    df_valid = df[df['url_vidéo'].notna()]

    for _, row in df_valid.iterrows():
        uid = row['uid']
        url = row['url_vidéo']
        dest = AUDIO_RAW_DIR / f"{uid}.wav"

        if dest.exists():
            continue

        print(f"📥 Téléchargement : {uid}")
        ydl_opts = {
            'format': 'bestaudio/best',
            'postprocessors': [{'key': 'FFmpegExtractAudio','preferredcodec': 'wav'}],
            'postprocessor_args': ['-ar', '16000', '-ac', '1'],
            'outtmpl': str(AUDIO_RAW_DIR / uid),
            'quiet': True,
        }
        try:
            with yt_dlp.YoutubeDL(ydl_opts) as ydl:
                ydl.download([url])
        except Exception as e:
            print(f"❌ Erreur {uid}: {e}")

# ==========================================
# 4. POINT D'ENTRÉE (MAIN)
# ==========================================

def main():
    print("=== DÉMARRAGE DU PIPELINE ===")
    initialisation_environnement()
    recuperer_referentiel_deputes()
    
    if traiter_dataset_seances():
        telecharger_audio_depuis_dataset()
    
    print("=== PIPELINE TERMINÉ ===")

if __name__ == "__main__":
    main()