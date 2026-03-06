import os
import io
import json
import requests
import pandas as pd
import numpy as np
import yt_dlp
from pathlib import Path
from lxml import etree

import csv
# ==========================================
# 1. RECUPERATION DES FONCTIONS
# ==========================================
from download_deputes_list import download_raw_deputes
from enrich_manual_database import enrich_dataset_with_ordered_speakers
from video_download import download_single_wav
from segmentation import extract_timestamps_from_xml, process_audio_to_chunks, build_sincnet_dataset
# ==========================================
# 1. CONFIGURATION DES CHEMINS
# ==========================================
ROOT_DIR = Path(r"C:\Users\noara\OneDrive\Documents\3I\ProjetNN")  # A CHANGER !!!!! 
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

def get_metadata_safely(filepath):
    """Lit le CSV de manière robuste pour récupérer l'UID et l'URL."""
    metadata = []
    with open(filepath, 'r', encoding='utf-8-sig') as f:
        first_line = f.readline()
        sep = ';' if ';' in first_line else ','
        f.seek(0)
        
        reader = csv.reader(f, delimiter=sep)
        header = next(reader)
        
        col_uid = -1
        col_url = -1
        
        for i, col in enumerate(header):
            col_clean = col.strip().lower()
            if 'uid' in col_clean:
                col_uid = i
            elif any(mot in col_clean for mot in ['url', 'lien', 'video', 'vidéo']):
                col_url = i
                
        if col_uid == -1:
            raise ValueError("La colonne 'uid' est introuvable dans le CSV.")
            
        for row in reader:
            if len(row) > col_uid:
                uid = row[col_uid].strip()
                url = row[col_url].strip() if col_url != -1 and len(row) > col_url else ""
                if uid:
                    metadata.append({'uid': uid, 'url': url})
    return metadata
# ==========================================
# 4. (MAIN)
# ==========================================

# ==========================================
# 4. LE CŒUR DU PROGRAMME (MAIN)
# ==========================================
def main():
    print("=== DÉMARRAGE DU PIPELINE COMPLET ===")
    
    # 1. Création de l'arborescence
    initialisation_environnement()
    
    # 2. Téléchargement et enrichissement des données
    download_raw_deputes()
    enrich_dataset_with_ordered_speakers()
    print("✅ Base de données enrichie et prête.")
    
    if FILE_DATASET_FINAL.exists():
        try:
            metadata = get_metadata_safely(FILE_DATASET_FINAL)
        except Exception as e:
            print(f"❌ Erreur lors de la lecture du CSV : {e}")
            return
            
        nb_videos = min(10, len(metadata))
        print(f"\n🚀 Lancement du traitement en chaîne pour {nb_videos} vidéos...")
        uids_traites = []
        
        # 3. Boucle principale
        for i in range(nb_videos):
            uid = metadata[i]['uid']
            url = metadata[i]['url']
            uids_traites.append(uid)
            
            chemin_sortie = AUDIO_RAW_DIR / f"{uid}.wav"
            
            print(f"\n" + "="*60)
            print(f"🎬 TRAITEMENT VIDÉO {i+1}/{nb_videos} | Séance : {uid}")
            if url: print(f"🔗 Lien trouvé : {url}")
            print("="*60)
            
            try:
                # --- ÉTAPE A : TÉLÉCHARGEMENT ---
                if not chemin_sortie.exists(): # Évite de re-télécharger si ça a déjà planté après
                    if url:
                        download_single_wav(url, chemin_sortie)
                    else:
                        print(f"⚠️ Aucun lien trouvé pour {uid}, impossible de télécharger.")
                        continue
                else:
                    print(f"✅ Audio déjà présent : {uid}.wav")
                
                # --- ÉTAPE B : EXTRACTION DES TIMESTAMPS XML ---
                print(f"📜 Récupération des données XML...")
                segments = extract_timestamps_from_xml(uid)
                
                if not segments:
                    print(f"⚠️ Aucun locuteur trouvé pour {uid}, passage à la suite...")
                    continue
                
                # --- ÉTAPE C : SEGMENTATION AUDIO ---
                print(f"✂️ Découpage de l'audio en cours...")
                process_audio_to_chunks(uid, segments)
                
            except Exception as e:
                print(f"⚠️ Erreur critique sur la vidéo {uid} : {e}")
                print("➡️ Passage à la vidéo suivante...")
                continue
        
        # 4. Construction finale du Dataset pour SincNet
        build_sincnet_dataset()
        
    else:
        print(f"❌ Le fichier {FILE_DATASET_FINAL} est introuvable !")
            
    print("=== 🎉 PIPELINE TOTALEMENT TERMINÉ ! ===")

if __name__ == "__main__":
    main()