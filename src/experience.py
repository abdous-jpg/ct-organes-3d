"""Expérience complète : 4 méthodes, plusieurs graines, test de robustesse.

Usage :
  python3 src/experience.py              # 3 graines, 40 époques (la vraie expérience)
  python3 src/experience.py --rapide     # 1 graine, 3 époques (vérifier que tout tourne)

Protocole :
  - entraînement sur train, choix de la meilleure époque sur val (précision équilibrée),
    une seule évaluation sur test ;
  - plusieurs graines, car avec 971 volumes d'entraînement le hasard de l'initialisation compte ;
  - métriques test : précision, précision équilibrée (moyenne des rappels par organe), AUC macro ;
  - robustesse : on perturbe les volumes de test sans réentraîner
      bruit gaussien (écart-type 0,05 / 0,1 / 0,2, intensités dans [0, 1]),
      décalage du volume de 2 ou 4 voxels selon un axe, avec des zéros sur le bord ;
  - coût : temps d'entraînement, nombre de paramètres, énergie estimée (CodeCarbon si installé).
"""
import copy
import os
import sys
import time
import warnings

import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, confusion_matrix,
                             recall_score, roc_auc_score)
from sklearn.preprocessing import StandardScaler

from donnees import ORGANES, RACINE, charger
from modeles import construire, nb_parametres, preparer, reduire

warnings.filterwarnings("ignore")
torch.set_num_threads(os.cpu_count() or 1)
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
torch.backends.cudnn.deterministic = True      # résultats reproductibles sur GPU
torch.backends.cudnn.benchmark = False
RAPIDE = "--rapide" in sys.argv
GRAINES = [0] if RAPIDE else [0, 1, 2]
EPOQUES = 3 if RAPIDE else 40
LOT = 32
BRUITS = (0.05, 0.1, 0.2)
DECALAGES = (2, 4)
PAIRES = [(1, 2), (3, 4), (7, 8)]       # organes pairs : droit / gauche
RES = RACINE / "results"


# ---------- Mesure de l'énergie (facultative) ----------

class Energie:
    def __enter__(self):
        self.wh = float("nan")
        try:
            from codecarbon import OfflineEmissionsTracker
            self.t = OfflineEmissionsTracker(country_iso_code="FRA", log_level="error",
                                             save_to_file=False)
            self.t.start()
        except Exception:
            self.t = None
        self.debut = time.perf_counter()
        return self

    def __exit__(self, *_):
        self.secondes = time.perf_counter() - self.debut
        if self.t is not None:
            self.t.stop()
            self.wh = self.t.final_emissions_data.energy_consumed * 1000   # kWh -> Wh


# ---------- Perturbations de test ----------

def bruiter(x, sigma, graine=123):
    rng = np.random.default_rng(graine)
    return np.clip(x + rng.normal(0, sigma, x.shape).astype(np.float32), 0, 1)


def decaler(x, d):
    """Décale chaque volume de d voxels selon le dernier axe ; le bord libéré est mis à zéro."""
    y = np.zeros_like(x)
    y[..., d:] = x[..., :-d]
    return y


def perturbations(x):
    yield "aucune", x
    for s in BRUITS:
        yield f"bruit {s}", bruiter(x, s)
    for d in DECALAGES:
        yield f"décalage {d} vx", decaler(x, d)


# ---------- Métriques ----------

def metriques(y, proba):
    pred = proba.argmax(1)
    return {"precision": accuracy_score(y, pred),
            "precision_equilibree": balanced_accuracy_score(y, pred),
            "auc_macro": roc_auc_score(y, proba, multi_class="ovr", average="macro")}


def part_gauche_droite(y, pred):
    """Parmi les erreurs sur les organes pairs, part où le modèle a choisi le bon organe
    du mauvais côté (rein droit pris pour rein gauche, etc.)."""
    cote = {a: b for a, b in PAIRES} | {b: a for a, b in PAIRES}
    erreurs = [(v, p) for v, p in zip(y, pred) if v in cote and p != v]
    if not erreurs:
        return 0.0
    return sum(p == cote[v] for v, p in erreurs) / len(erreurs)


# ---------- Deep learning ----------

def predire(modele, x):
    modele.eval()
    out = []
    with torch.no_grad():
        for i in range(0, len(x), 128):
            out.append(torch.softmax(modele(x[i:i + 128].to(DEVICE)), 1).cpu())
    return torch.cat(out).numpy()


def entrainer_cnn(nom, d, graine):
    torch.manual_seed(graine)
    np.random.seed(graine)
    xtr, ytr = d["train"]
    xva, yva = d["val"]
    Xtr = preparer(nom, torch.from_numpy(xtr))
    Xva = preparer(nom, torch.from_numpy(xva))
    Xtr, Ytr = Xtr.to(DEVICE), torch.from_numpy(ytr).to(DEVICE)
    modele = construire(nom).to(DEVICE)
    opt = torch.optim.Adam(modele.parameters(), lr=1e-3, weight_decay=1e-4)
    perte = torch.nn.CrossEntropyLoss()
    g = torch.Generator().manual_seed(graine)
    meilleur, etat, epoque_ret = -1.0, None, 0
    for ep in range(1, EPOQUES + 1):
        modele.train()
        ordre = torch.randperm(len(Xtr), generator=g).to(DEVICE)
        for i in range(0, len(ordre), LOT):
            idx = ordre[i:i + LOT]
            opt.zero_grad()
            perte(modele(Xtr[idx]), Ytr[idx]).backward()
            opt.step()
        score = balanced_accuracy_score(yva, predire(modele, Xva).argmax(1))
        if score > meilleur:
            meilleur, etat, epoque_ret = score, copy.deepcopy(modele.state_dict()), ep
    modele.load_state_dict(etat)
    return modele, epoque_ret, meilleur


def main():
    d = charger()
    xte, yte = d["test"]
    nom_device = torch.cuda.get_device_name(0) if DEVICE.type == "cuda" else f"CPU, {os.cpu_count()} cœurs"
    print(f"Matériel : {nom_device}")
    print(f"Données : {len(d['train'][1])} / {len(d['val'][1])} / {len(yte)} volumes "
          f"(train / val / test), {EPOQUES} époques, graines {GRAINES}\n")
    lignes, rappels, robust, confusions = [], [], [], {}

    # Référence : régression logistique (déterministe, une seule exécution suffit)
    sc = StandardScaler()
    with Energie() as e:
        Xtr = sc.fit_transform(reduire(d["train"][0]))
        reg = LogisticRegression(max_iter=3000, C=0.05).fit(Xtr, d["train"][1])
    for graine in GRAINES:
        proba = reg.predict_proba(sc.transform(reduire(xte)))
        lignes.append({"methode": "reg_logistique", "graine": graine,
                       "parametres": reg.coef_.size + reg.intercept_.size, "epoque_retenue": None,
                       "val_precision_equilibree": balanced_accuracy_score(
                           d["val"][1], reg.predict(sc.transform(reduire(d["val"][0])))),
                       "temps_s": e.secondes, "energie_Wh": e.wh,
                       "gauche_droite": part_gauche_droite(yte, proba.argmax(1)),
                       **metriques(yte, proba)})
        rappels.append(("reg_logistique", recall_score(yte, proba.argmax(1), average=None,
                                                       labels=range(11), zero_division=0)))
        for nom_p, xp in perturbations(xte):
            p = reg.predict_proba(sc.transform(reduire(xp)))
            robust.append({"methode": "reg_logistique", "graine": graine, "perturbation": nom_p,
                           "precision_equilibree": balanced_accuracy_score(yte, p.argmax(1))})
    print(f"{'reg_logistique':14s} terminé en {e.secondes:6.1f} s")

    for nom in ("cnn2d_coupe", "cnn25d", "cnn3d"):
        for graine in GRAINES:
            with Energie() as e:
                modele, ep, val = entrainer_cnn(nom, d, graine)
            proba = predire(modele, preparer(nom, torch.from_numpy(xte)))
            pred = proba.argmax(1)
            lignes.append({"methode": nom, "graine": graine, "parametres": nb_parametres(modele),
                           "epoque_retenue": ep, "val_precision_equilibree": val,
                           "temps_s": e.secondes, "energie_Wh": e.wh,
                           "gauche_droite": part_gauche_droite(yte, pred),
                           **metriques(yte, proba)})
            rappels.append((nom, recall_score(yte, pred, average=None, labels=range(11),
                                              zero_division=0)))
            if graine == GRAINES[0]:
                confusions[nom] = confusion_matrix(yte, pred, labels=range(11))
            for nom_p, xp in perturbations(xte):
                p = predire(modele, preparer(nom, torch.from_numpy(xp)))
                robust.append({"methode": nom, "graine": graine, "perturbation": nom_p,
                               "precision_equilibree": balanced_accuracy_score(yte, p.argmax(1))})
            print(f"{nom:14s} graine {graine} : {e.secondes:6.1f} s, époque retenue {ep:2d}, "
                  f"précision équilibrée test {lignes[-1]['precision_equilibree']:.3f}")

    RES.mkdir(exist_ok=True)
    res = pd.DataFrame(lignes)
    res.to_csv(RES / "resultats.csv", index=False)

    cols = ["precision", "precision_equilibree", "auc_macro", "gauche_droite",
            "parametres", "temps_s", "energie_Wh"]
    moy = res.groupby("methode", sort=False)[cols].mean()
    ect = res.groupby("methode", sort=False)[["precision_equilibree"]].std()
    moy.insert(2, "ecart_type_graines", ect["precision_equilibree"])
    print(f"\nTest, moyenne sur {len(GRAINES)} graine(s) :\n")
    print(moy.round(3).to_string())
    moy.round(4).to_csv(RES / "synthese.csv")

    r = pd.DataFrame([dict(methode=m, **dict(zip(ORGANES, v))) for m, v in rappels])
    r = r.groupby("methode", sort=False).mean().T
    print("\nRappel par organe (part des volumes de chaque organe bien reconnus) :\n")
    print(r.round(2).to_string())
    r.round(4).to_csv(RES / "rappel_par_organe.csv")

    rb = pd.DataFrame(robust).pivot_table(index="methode", columns="perturbation",
                                          values="precision_equilibree", sort=False)
    print("\nRobustesse : précision équilibrée sur le test perturbé (sans réentraîner) :\n")
    print(rb.round(3).to_string())
    rb.round(4).to_csv(RES / "robustesse.csv")

    tracer(confusions, rb)


def tracer(confusions, rb):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    noms = [n for n in ("cnn2d_coupe", "cnn3d") if n in confusions]
    fig, axes = plt.subplots(1, len(noms) + 1, figsize=(6 * len(noms) + 6, 5.4))
    for ax, nom in zip(axes, noms):
        c = confusions[nom]
        c = c / c.sum(1, keepdims=True)
        ax.imshow(c, cmap="Blues", vmin=0, vmax=1)
        ax.set_xticks(range(11), ORGANES, rotation=60, ha="right", fontsize=8)
        ax.set_yticks(range(11), ORGANES, fontsize=8)
        for i in range(11):
            for j in range(11):
                if c[i, j] >= 0.05:
                    ax.text(j, i, f"{c[i, j]:.2f}", ha="center", va="center", fontsize=6,
                            color="white" if c[i, j] > 0.5 else "black")
        ax.set_xlabel("organe prédit")
        ax.set_ylabel("vrai organe")
        ax.set_title(f"{nom} : matrice de confusion (graine 0)")
    ax = axes[-1]
    for nom, ligne in rb.iterrows():
        ax.plot(range(len(ligne)), ligne.values, marker="o", label=nom)
    ax.set_xticks(range(len(rb.columns)), rb.columns, rotation=30, ha="right", fontsize=8)
    ax.set_ylabel("précision équilibrée (test)")
    ax.set_title("Robustesse aux perturbations")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(RES / "figures.png", dpi=120)


if __name__ == "__main__":
    main()
