"""Chargement d'OrganMNIST3D (MedMNIST v3).

11 organes à reconnaître dans de petits volumes de scanner (CT) de 28 x 28 x 28 voxels,
issus du jeu public LiTS. Découpage officiel : 971 volumes d'entraînement,
161 de validation, 610 de test. Le premier appel télécharge environ 30 Mo dans data/.
"""
from pathlib import Path

import numpy as np

RACINE = Path(__file__).resolve().parents[1]
DOSSIER = RACINE / "data"

ORGANES = ["foie", "rein droit", "rein gauche", "fémur droit", "fémur gauche",
           "vessie", "cœur", "poumon droit", "poumon gauche", "rate", "pancréas"]


def charger():
    """Renvoie {split: (volumes float32 dans [0, 1], forme (n, 28, 28, 28), étiquettes int64)}."""
    fichier = DOSSIER / "organmnist3d.npz"
    if not fichier.exists():
        from medmnist import OrganMNIST3D
        DOSSIER.mkdir(exist_ok=True)
        OrganMNIST3D(split="train", download=True, root=str(DOSSIER))
    npz = np.load(fichier)
    sortie = {}
    for split in ("train", "val", "test"):
        x = npz[f"{split}_images"].astype(np.float32)
        if x.max() > 1.5:          # volumes stockés en 0-255
            x /= 255.0
        y = npz[f"{split}_labels"].reshape(-1).astype(np.int64)
        sortie[split] = (x, y)
    return sortie


if __name__ == "__main__":
    d = charger()
    for split, (x, y) in d.items():
        print(f"{split:5s} : {x.shape}, intensités [{x.min():.2f}, {x.max():.2f}], "
              f"effectifs par organe {np.bincount(y, minlength=11).tolist()}")
