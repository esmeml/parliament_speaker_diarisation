import os
import json
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from pathlib import Path
from tqdm import tqdm

# Importation de tes propres fichiers !
from data_loader import AssembleeDataset
from model import SpeakerSincNet

# ==========================================
# 1. CONFIGURATION DES HYPERPARAMÈTRES
# ==========================================
# Adapté pour fonctionner n'importe où
ROOT_DIR = Path(".") 
DATASET_DIR = ROOT_DIR / "data" / "processed" / "dataset_sincnet"

TRAIN_LIST = DATASET_DIR / "train.txt"
VAL_LIST = DATASET_DIR / "val.txt"  # ⬅️ AJOUT DE LA LISTE DE VALIDATION

WAVS_DIR = DATASET_DIR / "wavs"
JSON_MAP = DATASET_DIR / "label_mapping.json"
MODELS_DIR = ROOT_DIR / "models"

# Paramètres d'apprentissage
BATCH_SIZE = 32
EPOCHS = 10         # On monte un peu les epochs maintenant qu'on a la validation
LEARNING_RATE = 0.001

def train():
    MODELS_DIR.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"🚀 Entraînement lancé sur : {device.type.upper()}")

    with open(JSON_MAP, 'r', encoding='utf-8') as f:
        mapping = json.load(f)
        num_classes = len(mapping)

    # ==========================================
    # 2. PRÉPARATION DES DATALOADERS
    # ==========================================
    print("\n📦 Chargement des données d'entraînement...")
    train_dataset = AssembleeDataset(TRAIN_LIST, WAVS_DIR)
    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
    
    print("🎯 Chargement des données de validation...")
    val_dataset = AssembleeDataset(VAL_LIST, WAVS_DIR)
    # Pas besoin de mélanger (shuffle=False) pour tester, c'est plus rapide
    val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False)

    model = SpeakerSincNet(num_classes=num_classes).to(device)
    criterion = nn.NLLLoss() 
    optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)

    # ==========================================
    # 3. LA GRANDE BOUCLE (EPOCHS)
    # ==========================================
    print("\n🔥 DÉBUT DE L'ENTRAÎNEMENT 🔥")
    
    # Mémoire pour garder une trace du meilleur modèle
    best_val_acc = 0.0
    
    for epoch in range(1, EPOCHS + 1):
        
        # --- PHASE 1 : ENTRAÎNEMENT (TRAIN) ---
        model.train() # Mode apprentissage activé
        train_loss = 0.0
        train_correct = 0
        train_total = 0
        
        progress_bar = tqdm(train_loader, desc=f"Epoch {epoch}/{EPOCHS} [TRAIN]")
        
        for audios, labels in progress_bar:
            audios, labels = audios.to(device), labels.to(device)
            
            optimizer.zero_grad()
            outputs = model(audios)
            loss = criterion(outputs, labels)
            loss.backward()  
            optimizer.step() 
            
            train_loss += loss.item()
            _, predicted = torch.max(outputs.data, 1)
            train_total += labels.size(0)
            train_correct += (predicted == labels).sum().item()
            
            current_acc = (train_correct / train_total) * 100
            progress_bar.set_postfix(loss=f"{loss.item():.4f}", acc=f"{current_acc:.1f}%")

        epoch_train_loss = train_loss / len(train_loader)
        epoch_train_acc = (train_correct / train_total) * 100

        # --- PHASE 2 : VALIDATION (EVALUATION) ---
        model.eval() # ⬅️ Mode évaluation (fige les poids du réseau)
        val_loss = 0.0
        val_correct = 0
        val_total = 0
        
        # torch.no_grad() désactive le calcul des dérivées : ça va plus vite et prend moins de RAM
        with torch.no_grad():
            for audios, labels in tqdm(val_loader, desc=f"Epoch {epoch}/{EPOCHS} [VAL]  ", leave=False):
                audios, labels = audios.to(device), labels.to(device)
                
                outputs = model(audios)
                loss = criterion(outputs, labels)
                
                val_loss += loss.item()
                _, predicted = torch.max(outputs.data, 1)
                val_total += labels.size(0)
                val_correct += (predicted == labels).sum().item()
                
        epoch_val_loss = val_loss / len(val_loader)
        epoch_val_acc = (val_correct / val_total) * 100

        # --- RÉSUMÉ DE L'EPOCH ---
        print(f"📊 Bilan Epoch {epoch} :")
        print(f"   - TRAIN | Loss : {epoch_train_loss:.4f} | Précision : {epoch_train_acc:.2f}%")
        print(f"   - VAL   | Loss : {epoch_val_loss:.4f} | Précision : {epoch_val_acc:.2f}%")

        # --- SAUVEGARDE DU MEILLEUR MODÈLE ---
        # On ne sauvegarde que si l'IA s'est améliorée sur les données qu'elle ne connaît pas !
        if epoch_val_acc > best_val_acc:
            best_val_acc = epoch_val_acc
            save_path = MODELS_DIR / "sincnet_assemblee_best.pth"
            torch.save(model.state_dict(), save_path)
            print(f"   ⭐ Nouveau meilleur modèle sauvegardé ! (Précision Val: {best_val_acc:.2f}%)")
        print("-" * 50)

    print(f"\n🎉 ENTRAÎNEMENT TERMINÉ ! Le meilleur modèle culmine à : {best_val_acc:.2f}% sur la validation.")

if __name__ == "__main__":
    train()