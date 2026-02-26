import librosa
import soundfile as sf
import numpy as np
from pathlib import Path

# Configuration des chemins
ROOT_DIR = Path(r"C:\Users\noara\OneDrive\Documents\3I\ProjetNN")
AUDIO_RAW_DIR = ROOT_DIR / "data" / "raw" / "audio"
AUDIO_CLEAN_DIR = ROOT_DIR / "data" / "processed" / "audio_clean"

def apply_vad_and_clean(uid):
    """
    Supprime les silences et les bruits de fond non-vocaux d'un fichier WAV.
    """
    input_file = AUDIO_RAW_DIR / f"{uid}.wav"
    output_file = AUDIO_CLEAN_DIR / f"{uid}_clean.wav"
    
    if not input_file.exists():
        print(f"❌ Fichier source introuvable : {input_file}")
        return

    AUDIO_CLEAN_DIR.mkdir(parents=True, exist_ok=True)

    print(f"🎙️ Traitement VAD pour {uid}...")
    
    # 1. Chargement de l'audio (déjà en 16kHz via ton téléchargement)
    y, sr = librosa.load(input_file, sr=16000)

    # 2. Détection des intervalles non-silencieux
    # top_db=20 : plus c'est bas, plus c'est sensible. 
    # À ajuster selon le bruit de fond de l'hémicycle.
    intervals = librosa.effects.split(y, top_db=25)

    # 3. Reconstruction du signal uniquement avec les segments de voix
    y_clean = np.concatenate([y[start:end] for start, end in intervals])

    # 4. Sauvegarde du fichier nettoyé
    sf.write(output_file, y_clean, sr)
    
    reduction = (1 - len(y_clean)/len(y)) * 100
    print(f"✅ Nettoyage terminé. Taille réduite de {reduction:.1f}%")
    print(f"📁 Sauvegardé : {output_file.name}")

# Exemple d'appel :
apply_vad_and_clean("CRSANR5L17S2026O1N102")