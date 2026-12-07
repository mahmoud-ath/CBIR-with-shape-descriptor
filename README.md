# CBIR — Recherche d'images par la forme et le squelette

Système de Content-Based Image Retrieval (CBIR) fondé **exclusivement** sur des
descripteurs géométriques, morphologiques et topologiques (aucun CNN, aucun
apprentissage, aucun embedding).

Dataset : dossier `Formes` — 180 silhouettes binaires (JPEG) réparties en
10 catégories déduites du nom de fichier.

---

## 1. Installation

```bash
# Python 3.10+ requis
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
# ou, avec uv :
uv venv --python /usr/bin/python3.10 .venv
uv pip install --python .venv/bin/python -r requirements.txt
```

Dépendances : `numpy`, `opencv-python-headless`, `scikit-image`, `scipy`,
`scikit-learn`, `matplotlib` (aucune autre).

## 2. Exécution

```bash
# Pipeline complet : analyse → extraction → index → évaluation → démonstration
.venv/bin/python main.py

# Étapes séparées
.venv/bin/python src/dataset_analysis.py --dataset Formes --results results
.venv/bin/python src/feature_extraction.py --dataset Formes --results results
.venv/bin/python src/evaluation.py --features results/features --results results

# Recherche d'une image requête
.venv/bin/python src/retrieval.py --query Formes/bat-3.jpg --vector C --metric manhattan --k 10

# Tests unitaires
.venv/bin/python -m pytest tests -v
```

## 3. Organisation

```
devoir-indiv/
├── Formes/                     # dataset (180 JPEG)
├── src/
│   ├── dataset_analysis.py     # analyse exploratoire mesurée
│   ├── preprocessing.py        # binarisation, nettoyage, ACP, normalisation
│   ├── shape_descriptors.py    # vecteur A (15 descripteurs)
│   ├── skeleton_descriptors.py # vecteur B (8 descripteurs)
│   ├── feature_extraction.py   # vecteurs A/B/C + normalisation z-score
│   ├── indexing.py             # index + distances L2 / L1 / cosinus
│   ├── retrieval.py            # moteur de recherche + montage image
│   └── evaluation.py           # P@K, R@K, F1@K, AP, mAP
├── tests/test_pipeline.py      # 24 tests (formes synthétiques analytiques)
├── results/
│   ├── features/               # features.csv, features.npz, normalization.json
│   ├── retrieval/              # classements CSV + montages + évaluations
│   ├── plots/                  # figures du rapport
│   └── ANALYSE_DATASET.md      # synthèse de l'analyse exploratoire
├── rapport/
│   ├── rapport.typ             # rapport Typst
│   ├── rapport-typst.pdf       # PDF compilé (Typst)
│   ├── rapport.tex             # rapport LaTeX
│   └── rapport-latex.pdf       # PDF compilé (LaTeX)
├── main.py                     # pipeline CLI complet
├── webapp.py                   # interface web (stdlib, sans dépendance)
├── requirements.txt
└── README.md
```

## 4. Modèle de description

| Vecteur | Contenu | Dimensions |
|---|---|---|
| **A** | forme et contour : aire, périmètre, circularité, convexité, solidité, excentricité, rapport d'aspect, rectangularité, 7 moments de Hu | 15 |
| **B** | squelette : longueur/diamètre, extrémités, branchements, branches, longueur moyenne/max des branches, densité, CV des longueurs | 8 |
| **C** | fusion `[A ; B]` après standardisation z-score de chaque bloc | 23 |

## 5. Résultats (leave-one-out, 179 requêtes, classe `car` exclue)

| Vecteur | Distance | mAP | P@1 | P@10 | P@20 |
|---|---|---|---|---|---|
| A | euclidienne | 0,810 | 0,955 | 0,847 | 0,705 |
| A | Manhattan | 0,851 | 0,972 | 0,899 | 0,747 |
| B | euclidienne | 0,707 | 0,944 | 0,779 | 0,637 |
| B | Manhattan | 0,700 | 0,967 | 0,770 | 0,622 |
| C | euclidienne | 0,858 | 0,972 | 0,912 | 0,760 |
| **C** | **Manhattan** | **0,884** | **0,972** | **0,925** | **0,796** |

Le squelette seul est moins performant que la forme, mais il **complète**
utilement celle-ci : la fusion C obtient le meilleur mAP.

## 6. Compilation des rapports

Deux sources équivalentes (même contenu, mêmes chiffres) sont fournies :

```bash
cd rapport

# --- Version Typst (recommandée : compilation instantanée) ---
typst compile --root .. rapport.typ rapport-typst.pdf

# --- Version LaTeX ---
pdflatex rapport.tex && pdflatex rapport.tex && mv rapport.pdf rapport-latex.pdf
# ou, sans TeX Live complet :
tectonic rapport.tex && mv rapport.pdf rapport-latex.pdf
```

> `--root ..` est obligatoire avec Typst : les figures sont dans
> `../results/plots/`, en dehors du dossier `rapport/`.

Les deux PDF déjà compilés sont livrés : `rapport/rapport-typst.pdf` et
`rapport/rapport-latex.pdf`.

---

## 7. Interface web

Une interface web **simple et sans dépendance** (bibliothèque standard
`http.server` — aucun Flask/Streamlit à installer) est fournie.

```bash
.venv/bin/python webapp.py                  # http://127.0.0.1:8000
.venv/bin/python webapp.py --port 8080      # autre port
.venv/bin/python webapp.py --host 0.0.0.0   # accessible depuis le réseau
```

Ouvrir ensuite <http://127.0.0.1:8000>. L'interface permet de :

- choisir le **vecteur** (A forme / B squelette / C fusion), la **distance**
  (Manhattan / Euclidienne / Cosinus) et le nombre de résultats `k` ;
- partir d'une **image du dataset** ou **téléverser** une image requête ;
- visualiser les vignettes classées (vert = même catégorie, rouge = autre),
  la distance, la catégorie et le **mAP attendu** (leave-one-out) ;
- relancer immédiatement une autre combinaison vecteur/distance.

L'interface réutilise exactement le même index et les mêmes fonctions que le
reste du projet (`ShapeIndex`, `vectorize_image`, `search`) : les résultats sont
identiques à ceux de la ligne de commande.
