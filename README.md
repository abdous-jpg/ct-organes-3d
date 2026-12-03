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

Kaggle, GPU Tesla T4 (la régression logistique tourne sur CPU). 3 graines par méthode, 40 époques, meilleure époque choisie sur val. Relancé deux fois : les précisions sont identiques au chiffre près, seuls les temps et l'énergie varient un peu.

| méthode | précision | précision équilibrée | écart entre graines | AUC macro | paramètres | temps d'entraînement | énergie |
|---|---|---|---|---|---|---|---|
| régression logistique | 0,752 | 0,778 | 0 | 0,964 | 30 195 | 31,5 s (CPU) | 0,485 Wh |
| CNN 2D, coupe centrale | 0,648 | 0,672 | 0,020 | 0,955 | 29 867 | 5,6 s | 0,100 Wh |
| CNN 2,5D | 0,860 | 0,881 | 0,009 | 0,989 | 33 755 | 3,8 s | 0,084 Wh |
| **CNN 3D** | **0,912** | **0,917** | 0,028 | **0,996** | 88 907 | 26,7 s | 0,736 Wh |

Précision équilibrée par graine : CNN 3D 0,934 / 0,932 / 0,884 ; CNN 2,5D 0,891 / 0,880 / 0,873 ; CNN 2D 0,677 / 0,689 / 0,650.

Rappel par organe (part des volumes de chaque organe bien reconnus, moyenne des graines) :

| organe | rég. logistique | CNN 2D | CNN 2,5D | CNN 3D |
|---|---|---|---|---|
| foie | 0,96 | 0,84 | 0,98 | **1,00** |
| rein droit | 0,66 | 0,55 | 0,78 | **0,84** |
| rein gauche | 0,55 | 0,54 | 0,66 | **0,80** |
| fémur droit | 0,82 | 0,55 | 0,89 | **0,94** |
| fémur gauche | 0,69 | 0,39 | 0,85 | **0,91** |
| vessie | 0,71 | 0,84 | 0,84 | **0,92** |
| cœur | 0,71 | 0,67 | **0,93** | 0,85 |
| poumon droit | 0,95 | 0,83 | **1,00** | **1,00** |
| poumon gauche | **1,00** | 0,86 | **1,00** | 0,95 |
| rate | 0,77 | 0,60 | 0,86 | **0,90** |
| pancréas | 0,74 | 0,73 | 0,92 | **0,97** |

Robustesse : précision équilibrée sur le test perturbé, sans réentraîner.

| méthode | aucune | bruit 0,05 | bruit 0,1 | bruit 0,2 | décalage 2 vx | décalage 4 vx |
|---|---|---|---|---|---|---|
| régression logistique | 0,778 | 0,773 | 0,774 | 0,759 | 0,393 | 0,155 |
| CNN 2D, coupe centrale | 0,672 | 0,638 | 0,518 | 0,266 | 0,457 | 0,289 |
| CNN 2,5D | 0,881 | 0,879 | **0,866** | **0,776** | 0,765 | 0,483 |
| CNN 3D | **0,917** | **0,891** | 0,751 | 0,457 | **0,839** | **0,583** |

![Matrices de confusion et robustesse](results/figures.png)

### Ce que montrent ces mesures

**1. Le CNN 3D est le plus précis.** Précision équilibrée 0,917, AUC 0,996. Il gagne 3,6 points sur le 2,5D. Mais l'écart entre graines est plus grand (0,028) : avec la graine 2, il tombe à 0,884, au niveau du 2,5D. Le gain est réel sur 2 graines sur 3, pas garanti.

**2. Voir tout le volume compte plus que la convolution 3D.** Passer d'une coupe à 28 coupes fait gagner 21 points (0,672 → 0,881). Les filtres 3D en ajoutent 3,6. Même la régression logistique, qui voit tout le volume réduit, bat le CNN 2D sur une coupe (0,778 contre 0,672).

**3. Ce gain a un coût.** Le CNN 3D a 2,6 fois plus de paramètres que le 2,5D, met 7 fois plus de temps à s'entraîner et consomme près de 9 fois plus d'énergie (0,736 Wh contre 0,084).

**4. Une seule coupe ne suffit pas pour la droite et la gauche.** Les trois quarts des erreurs du CNN 2D sur les organes pairs consistent à prendre le bon organe du mauvais côté. Pour les fémurs, il répond presque au hasard (rappel 0,55 et 0,39). Le CNN 3D monte à 0,94 et 0,91. Une hypothèse, non vérifiée : sur une coupe, un fémur droit et un fémur gauche se ressemblent comme dans un miroir. Il faudrait refaire le 2D avec des coupes selon les deux autres axes pour le confirmer. Les reins restent les organes les plus difficiles, même en 3D (0,84 et 0,80).

**5. Aucun modèle n'est robuste à tout.**
- Le CNN 3D résiste le mieux aux décalages du volume, mais il est fragile au bruit fort : 0,917 → 0,457 avec un bruit de 0,2. Il n'a jamais vu de bruit à l'entraînement.
- Le 2,5D tient bien mieux le bruit (0,776).
- La régression logistique ignore presque le bruit, car la réduction à 14³ moyenne les voxels. Mais un décalage de 4 voxels la détruit (0,155) : elle a appris chaque voxel à une position fixe.
- Suite logique : entraîner avec du bruit et des petits décalages (augmentation), puis remesurer.

**6. Le CNN 3D apprend vite, puis sur-apprend.** Sa meilleure époque sur val est la 8e à la 12e sur 40. Pour les CNN 2D et 2,5D, c'est entre la 20e et la 35e. Avec 971 volumes, choisir l'époque sur la validation est indispensable. Mais la validation est petite (161 volumes) et vite saturée : le CNN 3D y atteint 1,00 avec deux graines, puis 0,93 sur le test. Elle suffit pour arrêter l'entraînement, pas pour juger un modèle.

**Mesure de l'énergie :** CodeCarbon estime la consommation du CPU, du GPU et de la mémoire. La régression logistique tourne sur CPU et les CNN sur GPU : leurs temps et leurs énergies ne se comparent pas directement.

## Limites

- Volumes de 28³ : une résolution très faible par rapport à un vrai scanner (512 × 512 × des centaines de coupes). Les conclusions ne se transposent pas telles quelles.
- La tâche est une classification d'organe déjà centré, pas une détection ni une segmentation.
- 3 graines et 610 volumes de test : un écart de 1 à 2 points entre deux méthodes n'est pas significatif.
- Pas d'augmentation de données ni de réglage des hyperparamètres : les mêmes réglages pour tous les CNN.

## Auteur

Salifou Abdou Sakirou, Master CHPS (Calcul Haute Performance et Simulation), Université de Perpignan Via Domitia
