# Reconnaître des organes dans des volumes de scanner : 2D, 2,5D ou 3D ?

Classer 11 organes (foie, reins, fémurs, vessie, cœur, poumons, rate, pancréas) dans de petits volumes de scanner (CT) en PyTorch, et mesurer ce qu'apporte vraiment la troisième dimension.

La question : **un CNN 3D fait-il mieux qu'un CNN 2D sur une coupe, ou qu'un CNN 2D qui reçoit toutes les coupes ? Et à quel coût ?**

## Données

[OrganMNIST3D](https://medmnist.com/) (MedMNIST v3) : volumes de 28 × 28 × 28 voxels, extraits des scanners abdominaux du jeu public LiTS. Découpage officiel : 971 volumes d'entraînement, 161 de validation, 610 de test. Environ 30 Mo, téléchargés au premier lancement dans `data/`.

Les organes pairs (reins, fémurs, poumons) existent en version droite et gauche. Seule la position dans le volume les distingue.

## Méthodes (`src/modeles.py`)

| méthode | entrée | principe |
|---|---|---|
| régression logistique | volume réduit à 14³ | référence sans deep learning (scikit-learn) |
| CNN 2D, coupe centrale | 1 coupe de 28 × 28 | ce que verrait un modèle 2D classique |
| CNN 2,5D | les 28 coupes comme 28 canaux | voit tout le volume, mais ses filtres ne glissent pas dans la profondeur |
| CNN 3D | volume 28 × 28 × 28 | filtres 3 × 3 × 3 qui glissent dans les trois directions |

Les trois CNN ont la même architecture : 3 blocs (convolution, normalisation, ReLU, max-pooling), puis une couche dense. Deux choix viennent des organes pairs :
- pas de pooling global à la fin, car il effacerait la position, et c'est elle qui distingue droite et gauche ;
- pas d'augmentation par symétrie gauche-droite, qui transformerait un rein droit en rein gauche.

## Protocole (`src/experience.py`)

- Entraînement sur train (Adam, 40 époques, lots de 32), choix de la meilleure époque sur val, **une seule évaluation sur test**.
- **3 graines** par méthode : avec 971 volumes, le hasard de l'initialisation compte.
- **Métriques** : précision, précision équilibrée (moyenne des rappels par organe), AUC macro, rappel par organe, et part des erreurs « bon organe, mauvais côté ».
- **Robustesse** : on perturbe le test sans réentraîner (bruit gaussien, décalage du volume de 2 ou 4 voxels).
- **Coût** : nombre de paramètres, temps d'entraînement, énergie estimée (CodeCarbon).

## Utilisation

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
make donnees       # télécharge et décrit les données
make modeles       # affiche la taille des 3 CNN
make rapide        # 1 graine, 3 époques : vérifie que tout tourne
make experience    # la vraie expérience
```

Sur Kaggle (GPU gratuit) : `notebooks/kaggle.ipynb`, avec l'accélérateur GPU et Internet activés. Le code utilise le GPU s'il en trouve un.

Sorties dans `results/` : `resultats.csv` (détail par graine), `synthese.csv`, `rappel_par_organe.csv`, `robustesse.csv`, `figures.png`.

## Résultats

*À compléter après exécution.*

## Limites

- Volumes de 28³ : une résolution très faible par rapport à un vrai scanner (512 × 512 × des centaines de coupes). Les conclusions ne se transposent pas telles quelles.
- La tâche est une classification d'organe déjà centré, pas une détection ni une segmentation.

## Auteur

Salifou Abdou Sakirou, Master CHPS (Calcul Haute Performance et Simulation), Université de Perpignan Via Domitia
