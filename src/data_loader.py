import torch
from torch.utils.data import Dataset, DataLoader
import soundfile as sf
import numpy as np
from pathlib import Path

# ==========================================
# CONFIGURATION DES CHEMINS
# ==========================================
# Adapté pour fonctionner sur Windows et serveur Linux
ROOT_DIR = Path(".")
DATASET_DIR = ROOT_DIR / "data" / "processed" / "dataset_sincnet"
TRAIN_LIST = DATASET_DIR / "train.txt"
VAL_LIST = DATASET_DIR / "val.txt"  # Préparation pour la validation
WAVS_DIR = DATASET_DIR / "wavs"

class AssembleeDataset(Dataset):
    """
    Classe PyTorch personnalisée pour lire notre dataset SincNet.
    """
    def __init__(self, list_file, data_dir=WAVS_DIR):
        self.data_dir = Path(data_dir)
        self.data_list = []
        self.labels = []
        
        print(f"📖 Chargement de la liste : {list_file.name}...")
        if not list_file.exists():
            raise FileNotFoundError(f"❌ Le fichier {list_file} est introuvable. Lance d'abord main.py.")

        with open(list_file, 'r', encoding='utf-8') as f:
            lines = f.readlines()
            for line in lines:
                # On sépare par l'espace. Le label est toujours le dernier élément.
                parts = line.strip().split(' ')
                if len(parts) >= 2:
                    # Si le chemin contient des espaces, on recolle tout sauf le dernier élément
                    path_str = " ".join(parts[:-1]) 
                    label_int = int(parts[-1])
                    
                    self.data_list.append(path_str)
                    self.labels.append(label_int)
                    
        print(f"✅ {len(self.data_list)} fichiers audio prêts à être chargés.")

    def __len__(self):
        # Indique à PyTorch la taille totale du dataset
        return len(self.data_list)

    def __getitem__(self, idx):
        # PyTorch appelle cette fonction pour récupérer un fichier précis
        chemin_fichier = Path(self.data_list[idx])
        
        # Sécurité : Si le chemin n'est pas absolu, on le combine avec data_dir
        if not chemin_fichier.is_absolute():
            chemin_fichier = self.data_dir / chemin_fichier

        label = self.labels[idx]

        # 1. Chargement de l'audio
        try:
            audio, _ = sf.read(chemin_fichier)
        except Exception as e:
            # Sécurité anti-crash si un fichier est corrompu
            audio = np.zeros(48000)

        # 2. Forcer la taille exacte à 48 000 (3 secondes à 16kHz)
        target_length = 48000
        if len(audio) < target_length:
            # On comble avec des zéros (padding) si c'est trop court
            pad_width = target_length - len(audio)
            audio = np.pad(audio, (0, pad_width), mode='constant')
        elif len(audio) > target_length:
            # On coupe si c'est trop long
            audio = audio[:target_length]

        # 3. Conversion en Tensor PyTorch (Float32)
        audio_tensor = torch.from_numpy(audio).float()
        
        # SincNet attend une forme (Batch, 1 canal, 48000)
        # On ajoute la dimension du canal "mono" : (1, 48000)
        audio_tensor = audio_tensor.unsqueeze(0) 

        return audio_tensor, label

# --- TEST UNITAIRE ---
if __name__ == "__main__":
    print("=== TEST DU DATALOADER ===")
    
    if not TRAIN_LIST.exists():
        print(f"❌ Erreur : {TRAIN_LIST} n'existe pas. Lance d'abord ton main.py pour générer le dataset.")
    else:
        # 1. On instancie notre Dataset
        dataset = AssembleeDataset(TRAIN_LIST, WAVS_DIR)
        
        if len(dataset) > 0:
            # 2. On crée le DataLoader (mélange les données, groupes de 32)
            dataloader = DataLoader(dataset, batch_size=32, shuffle=True)
            
            # 3. On simule la récupération du premier "lot"
            for audios, labels in dataloader:
                print(f"\n📦 Forme du batch audio : {audios.shape}") 
                print(f"🏷️ Forme des labels     : {labels.shape}") 
                print(f"🔢 Labels de ce batch   : {labels.tolist()}")
                print("\n✅ Le DataLoader fonctionne parfaitement ! Prêt pour l'entraînement.")
                break # On s'arrête après le premier batch
        else:
            print("⚠️ Le dataset est vide. Vérifie tes fichiers train.txt.")