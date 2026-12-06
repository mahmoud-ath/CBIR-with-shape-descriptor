"""
indexing.py
===========
Construction de l'index et calcul des distances pour la recherche CBIR.

Un « index » est ici simplement l'ensemble des vecteurs normalisés de la base,
assorti des métadonnées (chemin, catégorie) et des paramètres de normalisation
nécessaires pour transformer une image requête de la même façon.

Distances implémentées
----------------------
Soient x et y deux vecteurs de dimension d.

    Euclidienne :  d2(x, y) = sqrt( sum_i (x_i - y_i)^2 )
    Manhattan   :  d1(x, y) = sum_i |x_i - y_i|
    Cosinus     :  dcos(x, y) = 1 - (x . y) / (||x|| ||y||)

L'euclidienne et la Manhattan sont les deux distances demandées ; la distance
cosinus est proposée en complément car elle ignore la norme des vecteurs (utile
si l'on pense que seule la *direction* du profil de descripteurs importe).

Complexité
----------
Le calcul se fait par produit matriciel (``scipy.spatial.distance.cdist``),
donc en O(n * d) par requête pour n = 180 images et d = 15/8/23 : totalement
instantané, aucun index spatial n'est nécessaire.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from scipy.spatial.distance import cdist

sys.path.insert(0, str(Path(__file__).resolve().parent))

METRICS = {
    "euclidean": "Distance euclidienne (L2)",
    "manhattan": "Distance de Manhattan (L1)",
    "cosine": "Distance cosinus",
}

# Correspondance entre nos noms et ceux de scipy.spatial.distance.cdist
_SCIPY_METRIC = {
    "euclidean": "euclidean",
    "manhattan": "cityblock",      # scipy nomme la L1 « cityblock »
    "cosine": "cosine",
}

VECTOR_NAMES = {
    "A": "Vecteur A — forme et contour",
    "B": "Vecteur B — squelette",
    "C": "Vecteur C — fusion A+B",
}


class ShapeIndex:
    """
    Index de formes : vecteurs normalisés + métadonnées + requêtes top-k.

    Paramètres
    ----------
    vectors : dict {"A": (n, dA), "B": (n, dB), "C": (n, dC)}
    paths, filenames, categories : métadonnées (longueur n)
    scalers : paramètres de normalisation (pour vectoriser une requête)
    """

    def __init__(self, vectors: dict, paths: list[str], filenames: list[str],
                 categories: list[str], scalers: dict,
                 feature_names: dict | None = None):
        self.vectors = {k: np.asarray(v, dtype=np.float64) for k, v in vectors.items()}
        self.paths = list(paths)
        self.filenames = list(filenames)
        self.categories = list(categories)
        self.scalers = scalers
        self.feature_names = feature_names or {}
        n = len(self.filenames)
        for name, mat in self.vectors.items():
            if mat.shape[0] != n:
                raise ValueError(
                    f"Taille incohérente pour le vecteur {name} : "
                    f"{mat.shape[0]} lignes pour {n} images"
                )

    # ------------------------------------------------------------------
    # Construction / persistance
    # ------------------------------------------------------------------
    @classmethod
    def from_features_dir(cls, features_dir: str | Path = "results/features") -> "ShapeIndex":
        """Charge l'index depuis le fichier produit par feature_extraction."""
        features_dir = Path(features_dir)
        data = np.load(features_dir / "features.npz", allow_pickle=False)
        with open(features_dir / "normalization.json", encoding="utf-8") as f:
            scalers = json.load(f)
        return cls(
            vectors={"A": data["A"], "B": data["B"], "C": data["C"]},
            paths=list(data["paths"]),
            filenames=list(data["filenames"]),
            categories=list(data["categories"]),
            scalers=scalers,
            feature_names={
                "A": list(data["names_shape"]),
                "B": list(data["names_skel"]),
            },
        )

    def __len__(self) -> int:
        return len(self.filenames)

    # ------------------------------------------------------------------
    # Requêtes
    # ------------------------------------------------------------------
    def distances(self, query: np.ndarray, vector: str = "A",
                  metric: str = "euclidean") -> np.ndarray:
        """Vecteur des distances entre la requête et toutes les images."""
        if vector not in self.vectors:
            raise ValueError(f"Vecteur inconnu : {vector} (attendu A, B ou C)")
        if metric not in METRICS:
            raise ValueError(f"Métrique inconnue : {metric} (attendu {list(METRICS)})")
        mat = self.vectors[vector]
        q = np.asarray(query, dtype=np.float64).reshape(1, -1)
        if q.shape[1] != mat.shape[1]:
            raise ValueError(
                f"Dimension de la requête ({q.shape[1]}) != dimension du "
                f"vecteur {vector} ({mat.shape[1]})"
            )
        return cdist(q, mat, metric=_SCIPY_METRIC[metric]).ravel()

    def search(self, query: np.ndarray, vector: str = "A",
               metric: str = "euclidean", k: int = 10,
               exclude: str | Path | None = None) -> list[dict]:
        """
        Renvoie les k images les plus proches.

        ``exclude`` : chemin de l'image requête lorsqu'elle appartient à la
        base ; elle est alors retirée de ses propres résultats (exigence du
        cahier des charges).
        """
        dist = self.distances(query, vector=vector, metric=metric)
        order = np.argsort(dist, kind="stable")

        exclude_path = str(Path(exclude).resolve()) if exclude else None
        results = []
        for idx in order:
            if exclude_path is not None and \
                    str(Path(self.paths[idx]).resolve()) == exclude_path:
                continue
            results.append({
                "rank": len(results) + 1,
                "index": int(idx),
                "filename": self.filenames[idx],
                "category": self.categories[idx],
                "path": self.paths[idx],
                "distance": float(dist[idx]),
            })
            if len(results) >= k:
                break
        return results

    def get_vector(self, idx: int, vector: str = "A") -> np.ndarray:
        """Vecteur normalisé d'une image de la base (utile en évaluation)."""
        return self.vectors[vector][idx]


# ---------------------------------------------------------------------------
# Vectorisation d'une image requête
# ---------------------------------------------------------------------------
def vectorize_image(image_path: str | Path, scalers: dict, vector: str = "A",
                    align: bool = True, w_shape: float = 1.0,
                    w_skel: float = 1.0) -> np.ndarray:
    """
    Extrait puis normalise le vecteur d'une image quelconque.

    La normalisation utilise **exactement** les paramètres mu/sigma de la base
    (``scalers``) : c'est ce qui garantit que les distances entre la requête et
    les images indexées ont un sens.
    """
    from feature_extraction import apply_normalizer
    from preprocessing import preprocess
    from shape_descriptors import SHAPE_FEATURE_NAMES, extract_shape_features
    from skeleton_descriptors import SKEL_FEATURE_NAMES, extract_skeleton_features

    res = preprocess(image_path, align=align)
    # même convention que l'extraction : A sur le masque aligné, B sur le
    # masque d'origine (non tourné).
    fs = extract_shape_features(res["mask"])
    fk = extract_skeleton_features(res["mask_native"])

    x_shape = np.array([fs[k] for k in SHAPE_FEATURE_NAMES], dtype=np.float64)
    x_skel = np.array([fk[k] for k in SKEL_FEATURE_NAMES], dtype=np.float64)

    a = apply_normalizer(x_shape, scalers["A"])
    b = apply_normalizer(x_skel, scalers["B"])

    if vector == "A":
        return a
    if vector == "B":
        return b
    if vector == "C":
        return np.concatenate([w_shape * a, w_skel * b])
    raise ValueError(f"Vecteur inconnu : {vector}")


# ---------------------------------------------------------------------------
# Affichage
# ---------------------------------------------------------------------------
def format_results(results: list[dict], query: str, vector: str,
                   metric: str) -> str:
    """Met en forme le classement pour l'affichage terminal."""
    lines = [
        "=" * 78,
        f"Requête        : {query}",
        f"Type de vecteur: {VECTOR_NAMES.get(vector, vector)}",
        f"Métrique       : {METRICS.get(metric, metric)}",
        "=" * 78,
        f"{'Rang':>4}  {'Distance':>10}  {'Catégorie':<12}  Fichier",
        "-" * 78,
    ]
    for r in results:
        lines.append(f"{r['rank']:>4}  {r['distance']:>10.4f}  "
                     f"{r['category']:<12}  {r['filename']}")
    hits = sum(r["category"] == _cat_of(query) for r in results)
    if _cat_of(query):
        lines.append("-" * 78)
        lines.append(f"Précision@{len(results)} (même catégorie) : "
                     f"{hits}/{len(results)} = {hits / max(1, len(results)):.2f}")
    lines.append("=" * 78)
    return "\n".join(lines)


def _cat_of(path: str | Path) -> str:
    stem = Path(path).stem
    return stem.rsplit("-", 1)[0] if "-" in stem else stem
