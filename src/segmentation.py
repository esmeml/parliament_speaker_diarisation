import os
import json
import io
import requests
import soundfile as sf
import librosa
import pandas as pd
import numpy as np
from tqdm import tqdm
from pathlib import Path
from lxml import etree

# ==========================================
# CONFIGURATION DES CHEMINS
# ==========================================
ROOT_DIR = Path(r"C:\Users\noara\OneDrive\Documents\3I\ProjetNN")
AUDIO_RAW_DIR = ROOT_DIR / "data" / "raw" / "audio"
CSV_SEANCES = ROOT_DIR / "data" / "processed" / "dataset_janvier_final.csv"

OUTPUT_DIR = ROOT_DIR / "data" / "processed" / "dataset_sincnet"
WAVS_DIR = OUTPUT_DIR / "wavs"

TARGET_SR = 16000
CHUNK_DURATION = 3.0
CHUNK_SAMPLES = int(TARGET_SR * CHUNK_DURATION)
NS = {'ns': 'http://schemas.assemblee-nationale.fr/referentiel'}

def extract_timestamps_from_xml(uid):
    """Extrait les timestamps, l'ID ET le nom de l'orateur."""
    url = f"https://www.assemblee-nationale.fr/dyn/opendata/{uid}.xml"
    try:
        r = requests.get(url, timeout=15)
        r.raise_for_status()
        tree = etree.parse(io.BytesIO(r.content))
        
        elements_with_stime = tree.xpath('//*[@stime]', namespaces=NS)
        
        segments = []
        current_speaker = "INCONNU"
        current_name = "Inconnu"
        
        for i, el in enumerate(elements_with_stime):
            stime = float(el.get('stime'))
            
            # 1. On cherche ID et Nom dans le paragraphe actuel
            orateur_id = el.xpath('.//ns:orateur/ns:id/text() | ancestor::ns:paragraphe//ns:orateur/ns:id/text()', namespaces=NS)
            orateur_nom = el.xpath('.//ns:orateur/ns:nom/text() | ancestor::ns:paragraphe//ns:orateur/ns:nom/text()', namespaces=NS)
            
            if orateur_id:
                current_speaker = orateur_id[-1]
                current_name = orateur_nom[-1] if orateur_nom else "Inconnu"
            else:
                # 2. Sinon, on prend le dernier locuteur apparu AVANT
                preceding_orateur = el.xpath('preceding::ns:orateur/ns:id/text()', namespaces=NS)
                preceding_nom = el.xpath('preceding::ns:orateur/ns:nom/text()', namespaces=NS)
                if preceding_orateur:
                    current_speaker = preceding_orateur[-1]
                    current_name = preceding_nom[-1] if preceding_nom else "Inconnu"
                
            if i + 1 < len(elements_with_stime):
                next_stime = float(elements_with_stime[i+1].get('stime'))
            else:
                next_stime = stime + 10.0 
                
            if next_stime > stime and current_speaker != "INCONNU":
                # On nettoie le nom (suppression des espaces insécables)
                clean_name = current_name.replace('\xa0', ' ')
                segments.append({
                    'speaker': current_speaker,
                    'speaker_name': clean_name,
                    'start': stime,
                    'end': next_stime
                })
                
        return segments
    except Exception as e:
        print(f"   ❌ Erreur XML : {e}")
        return []

def process_audio_to_chunks(uid, segments):
    audio_file = AUDIO_RAW_DIR / f"{uid}.wav"
    
    if not audio_file.exists():
        print(f"   ❌ Audio introuvable : {audio_file}")
        return []

    try:
        info = sf.info(audio_file)
        native_sr = info.samplerate
    except Exception as e:
        print(f"   ❌ Erreur lecture audio : {e}")
        return []

    chunks_metadata = []
    
    for seg in tqdm(segments, desc=f"   Découpage {uid}", leave=False):
        start_sec, end_sec = seg['start'], seg['end']
        speaker_id, speaker_name = seg['speaker'], seg['speaker_name']
        duration = end_sec - start_sec

        if duration < 1.0: 
            continue

        start_frame = int(start_sec * native_sr)
        frames_to_read = int(duration * native_sr)

        try:
            audio_clip, _ = sf.read(audio_file, start=start_frame, frames=frames_to_read, always_2d=True)
            audio_clip = np.mean(audio_clip, axis=1) if audio_clip.shape[1] > 1 else audio_clip.flatten()
            
            if native_sr != TARGET_SR:
                audio_clip = librosa.resample(audio_clip, orig_sr=native_sr, target_sr=TARGET_SR)

            intervals = librosa.effects.split(audio_clip, top_db=25)
            if len(intervals) == 0:
                continue
            audio_clean = np.concatenate([audio_clip[s:e] for s, e in intervals])

            nb_chunks = len(audio_clean) // CHUNK_SAMPLES
            
            speaker_dir = WAVS_DIR / speaker_id
            speaker_dir.mkdir(parents=True, exist_ok=True)

            for c in range(nb_chunks):
                chunk_data = audio_clean[c * CHUNK_SAMPLES : (c + 1) * CHUNK_SAMPLES]
                chunk_name = f"{uid}_{speaker_id}_{int(start_sec)}_{c}.wav"
                chunk_path = speaker_dir / chunk_name
                
                sf.write(chunk_path, chunk_data, TARGET_SR)
                chunks_metadata.append({
                    "uid_seance": uid,
                    "speaker_id": speaker_id,
                    "speaker_name": speaker_name,
                    "chunk_path": f"{speaker_id}/{chunk_name}",
                    "duration": 3.0
                })

        except Exception as e:
            continue

    print(f"   ✅ {len(chunks_metadata)} morceaux générés pour {uid}")
    return chunks_metadata

def build_sincnet_dataset():
    if not CSV_SEANCES.exists():
        print(f"❌ Fichier CSV introuvable : {CSV_SEANCES}")
        return

    df_seances = pd.read_csv(CSV_SEANCES, sep=';')
    all_chunks = []

    print("\n🚀 DÉMARRAGE DE LA GÉNÉRATION DU DATASET SINCNET")
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    # --- SÉPARATION TRAIN / VAL ---
    # On récupère les UIDs et on limite à 10 maximum
    uids_to_process = df_seances['uid'].dropna().tolist()[:10]
    
    # 8 pour l'entraînement, 2 pour la validation
    train_uids = uids_to_process[:8]
    val_uids = uids_to_process[8:10]

    for uid in uids_to_process:
        print(f"▶️ Traitement de la séance : {uid}")
        segments = extract_timestamps_from_xml(uid)
        
        if not segments:
            print("   ⏩ Séance ignorée (aucun timestamp)")
            continue
            
        chunks = process_audio_to_chunks(uid, segments)
        all_chunks.extend(chunks)

    if not all_chunks:
        print("\n⚠️ Aucun chunk généré.")
        return

    df_chunks = pd.DataFrame(all_chunks)
    df_chunks.to_csv(OUTPUT_DIR / 'metadata_chunks.csv', index=False, sep=';', encoding='utf-8-sig')

    # --- LABEL MAPPING AVEC NOMS ---
    label_map = {}
    
    # On isole chaque député unique avec son nom
    unique_speakers = df_chunks[['speaker_id', 'speaker_name']].drop_duplicates(subset=['speaker_id'])
    
    # Création du dictionnaire
    for idx, row in enumerate(unique_speakers.itertuples()):
        label_map[str(row.speaker_id)] = {
            "index": idx,
            "name": row.speaker_name
        }
    
    # Sauvegarde en UTF-8 pour garder les accents (é, à, etc.)
    with open(OUTPUT_DIR / 'label_mapping.json', 'w', encoding='utf-8') as f:
        json.dump(label_map, f, indent=4, ensure_ascii=False)

    # --- CRÉATION DE TRAIN.TXT ET VAL.TXT ---
    train_count = 0
    val_count = 0
    
    # On ouvre les deux fichiers en même temps
    with open(OUTPUT_DIR / 'train.txt', 'w', encoding='utf-8') as f_train, \
         open(OUTPUT_DIR / 'val.txt', 'w', encoding='utf-8') as f_val:
        
        for _, row in df_chunks.iterrows():
            # On récupère l'index entier du député via le label_map
            label_idx = label_map[str(row['speaker_id'])]["index"]
            ligne = f"{row['chunk_path']} {label_idx}\n"
            
            # On vérifie dans quelle liste se trouve l'UID de ce morceau
            if row['uid_seance'] in train_uids:
                f_train.write(ligne)
                train_count += 1
            elif row['uid_seance'] in val_uids:
                f_val.write(ligne)
                val_count += 1

    print("\n" + "="*50)
    print("✨ DATASET PRÊT POUR L'ENTRAÎNEMENT !")
    print(f"📁 Chunks générés  : {len(df_chunks)} (Train: {train_count} | Val: {val_count})")
    print(f"👥 Locuteurs (K)   : {len(unique_speakers)}")
    print(f"📄 Mapping Labels  : {OUTPUT_DIR / 'label_mapping.json'}")
    print("="*50)

#if __name__ == "__main__":
 #   build_sincnet_dataset()
#pas parfaite complétmenet ex C:\Users\noara\OneDrive\Documents\3I\ProjetNN\data\processed\dataset_sincnet\wavs\721908\CRSANR5L17S2026O1N102_721908_1112_1.wav
#avec deux locuteurs différents dans la même séance, il peut y avoir des morceaux attribués au même locuteur alors que ce n'est pas le cas.