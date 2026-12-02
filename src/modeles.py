"""Les quatre méthodes comparées.

  reg_logistique : référence sans deep learning. Volumes réduits à 14 x 14 x 14
                   (moyenne de 2 x 2 x 2 voxels), puis régression logistique (scikit-learn).
  cnn2d_coupe    : CNN 2D sur la seule coupe centrale. Ce que verrait un modèle 2D classique.
  cnn25d         : CNN 2D qui reçoit les 28 coupes comme 28 canaux (« 2,5D »).
                   Il voit tout le volume, mais ses filtres ne glissent pas dans la profondeur.
  cnn3d          : CNN 3D, filtres 3 x 3 x 3 qui glissent dans les trois directions.

Les trois CNN ont la même architecture : 3 blocs convolution, normalisation, ReLU,
max-pooling (28 -> 14 -> 7 -> 3), puis une couche dense.
On n'utilise pas de pooling global à la fin : il effacerait la position dans l'image,
et c'est la position qui distingue un rein droit d'un rein gauche.
Pour la même raison, pas d'augmentation par symétrie gauche-droite.
"""
import torch
from torch import nn


def bloc(conv, bn, pool, c_in, c_out):
    return [conv(c_in, c_out, 3, padding=1), bn(c_out), nn.ReLU(inplace=True), pool(2)]


class CNN(nn.Module):
    def __init__(self, dim, canaux_entree, n_classes=11, largeurs=(16, 32, 64)):
        super().__init__()
        conv, bn, pool = ((nn.Conv3d, nn.BatchNorm3d, nn.MaxPool3d) if dim == 3
                          else (nn.Conv2d, nn.BatchNorm2d, nn.MaxPool2d))
        couches, c = [], canaux_entree
        for w in largeurs:
            couches += bloc(conv, bn, pool, c, w)
            c = w
        self.extraction = nn.Sequential(*couches)
        self.tete = nn.Sequential(nn.Flatten(), nn.Dropout(0.3),
                                  nn.Linear(c * 3 ** dim, n_classes))

    def forward(self, x):
        return self.tete(self.extraction(x))


def preparer(nom, volumes):
    """Met les volumes (n, 28, 28, 28) au format d'entrée de chaque CNN."""
    if nom == "cnn2d_coupe":
        return volumes[:, None, volumes.shape[1] // 2]      # (n, 1, 28, 28) : coupe centrale
    if nom == "cnn25d":
        return volumes                                      # (n, 28, 28, 28) : 28 canaux
    return volumes[:, None]                                 # (n, 1, 28, 28, 28)


def construire(nom):
    return {"cnn2d_coupe": lambda: CNN(2, 1),
            "cnn25d": lambda: CNN(2, 28),
            "cnn3d": lambda: CNN(3, 1)}[nom]()


def nb_parametres(modele):
    return sum(p.numel() for p in modele.parameters())


def reduire(volumes):
    """28^3 -> 14^3 par moyenne de blocs 2 x 2 x 2, puis aplatissement (pour la régression)."""
    n = len(volumes)
    return volumes.reshape(n, 14, 2, 14, 2, 14, 2).mean(axis=(2, 4, 6)).reshape(n, -1)


if __name__ == "__main__":
    for nom in ("cnn2d_coupe", "cnn25d", "cnn3d"):
        m = construire(nom)
        x = preparer(nom, torch.zeros(2, 28, 28, 28))
        print(f"{nom:12s} entrée {tuple(x.shape)} -> sortie {tuple(m(x).shape)}, "
              f"{nb_parametres(m):,} paramètres".replace(",", " "))
