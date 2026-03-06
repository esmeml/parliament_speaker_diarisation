import pandas as pd
import requests
from lxml import etree
import io
import json
import numpy as np
from pathlib import Path

def enrich_dataset_with_ordered_speakers():
    # 1. Chemins (Ajustés à ton environnement Windows)
    input_path = Path(r"C:\Users\noara\OneDrive\Documents\3I\ProjetNN\data\raw\infos_seances_manuel_janvier.csv")
    output_path = Path(r"C:\Users\noara\OneDrive\Documents\3I\ProjetNN\data\processed\dataset_janvier_final.csv")

    if not input_path.exists():
        print(f"❌ Erreur : Fichier introuvable à {input_path}")
        return

    # Chargement du fichier (dtype str pour éviter la notation scientifique des UIDs)
    df = pd.read_csv(input_path, sep=';', dtype={'uid': str})
    df = df.loc[:, ~df.columns.str.contains('^Unnamed')]
    
    ns = {'ns': 'http://schemas.assemblee-nationale.fr/referentiel'}
    all_new_features = []

    print(f"🚀 Extraction des orateurs par ordre d'apparition...")

    for uid in df['uid']:
        url = f"https://www.assemblee-nationale.fr/dyn/opendata/{uid}.xml"
        
        try:
            r = requests.get(url, timeout=15)
            r.raise_for_status()
            tree = etree.parse(io.BytesIO(r.content))
            
            # --- EXTRACTION DYNAMIQUE ---
            
            # On parcourt tous les nœuds 'orateur' dans l'ordre du document
            orateur_nodes = tree.xpath('//ns:orateur', namespaces=ns)
            
            ordered_speakers = []
            seen_ids = set()
            appearance_order = 1
            
            for o in orateur_nodes:
                nom = o.xpath('./ns:nom/text()', namespaces=ns)
                id_acteur = o.xpath('./ns:id/text()', namespaces=ns)
                
                nom_str = nom[0].replace('\xa0', ' ') if nom else "Inconnu"
                id_str = id_acteur[0] if id_acteur else "N/A"
                
                # On ajoute l'orateur s'il est nouveau pour cette séance
                if id_str not in seen_ids:
                    ordered_speakers.append({
                        "ordre": appearance_order,
                        "nom": nom_str,
                        "id": id_str
                    })
                    seen_ids.add(id_str)
                    appearance_order += 1

            # Extraction du président (souvent le premier orateur)
            pres = tree.xpath('//ns:presidentSeance/text()', namespaces=ns)
            president = pres[0].replace('\xa0', ' ') if pres else "Inconnu"

            # Extraction du nombre total d'interventions pour la densité
            nb_interventions = len(tree.xpath('//@stime'))

            all_new_features.append({
                "president": president,
                "nb_orateurs": len(ordered_speakers),
                "orateurs_details": json.dumps(ordered_speakers, ensure_ascii=False),
                "nb_interventions": nb_interventions
            })
            print(f"✅ {uid} : {len(ordered_speakers)} orateurs indexés par ordre.")

        except Exception as e:
            print(f"⚠️ Erreur sur {uid} : {e}")
            all_new_features.append({
                "president": np.nan, "nb_orateurs": 0, 
                "orateurs_details": "[]", "nb_interventions": 0
            })

    # 4. Fusion et sauvegarde
    df_features = pd.DataFrame(all_new_features)
    df_final = pd.concat([df, df_features], axis=1)
    
    df_final.to_csv(output_path, index=False, sep=';', encoding='utf-8-sig')
    print(f"\n✨ Dataset final généré avec succès !")

#UTILISATION
#enrich_dataset_with_ordered_speakers()