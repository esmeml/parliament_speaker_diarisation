import pandas as pd
import yt_dlp
from pathlib import Path

# ==========================================
# CONFIGURATION DES CHEMINS
# ==========================================
# Chemin vers ton dataset généré
DATASET_PATH = Path(r"C:\Users\noara\OneDrive\Documents\3I\ProjetNN\data\processed\dataset_janvier_final.csv")
# Dossier où sera enregistré le test
OUTPUT_DIR = Path(r"C:\Users\noara\OneDrive\Documents\3I\ProjetNN\data\raw\audio")

def download_single_wav(url, output_path):
    """Fonction unitaire de téléchargement et conversion."""
    ydl_opts = {
        'format': 'bestaudio/best',
        'postprocessors': [{
            'key': 'FFmpegExtractAudio',
            'preferredcodec': 'wav',
        }],
        'postprocessor_args': [
            '-ar', '16000', # 16kHz pour SincNet
            '-ac', '1',     # Mono
        ],
        'outtmpl': str(output_path.with_suffix('')), # Nom sans extension pour yt-dlp
        'quiet': False,
    }

    try:
        with yt_dlp.YoutubeDL(ydl_opts) as ydl:
            ydl.download([url])
        return True
    except Exception as e:
        print(f"❌ Erreur : {e}")
        return False

def run_unit_test(nb_ligne=0):
    # 1. Vérifier si le dataset existe
    if not DATASET_PATH.exists():
        print(f"❌ Erreur : Le fichier {DATASET_PATH} n'existe pas. Lance d'abord ton main.py.")
        return

    # 2. Lire le dataset
    df = pd.read_csv(DATASET_PATH, sep=';')
    
    # 3. Récupérer la première ligne valide
    first_row = df[df['url_vidéo'].notna()].iloc[nb_ligne]
    
    uid = first_row['uid']
    url = first_row['url_vidéo']
    
    # Construction du nom de fichier : uid.wav
    dest_path = OUTPUT_DIR / f"{uid}.wav"
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    print(f"🧪 DÉMARRAGE DU TEST UNITAIRE")
    print(f"   - Séance : {uid}")
    print(f"   - URL    : {url}")
    print(f"   - Cible  : {dest_path}\n")

    success = download_single_wav(url, dest_path)

    if success:
        print(f"\n✅ TEST RÉUSSI : Le fichier {uid}.wav est prêt pour l'analyse.")
    else:
        print(f"\n❌ TEST ÉCHOUÉ : Vérifie ta connexion ou l'installation de FFmpeg.")

#if __name__ == "__main__":
 #   run_unit_test(1)

