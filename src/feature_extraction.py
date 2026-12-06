"""
feature_extraction.py
=====================
Construction des trois représentations (vecteurs A, B, C) pour tout le dataset.

Représentations
---------------
    A (« forme et contour »)  : 15 dimensions — voir shape_descriptors.py
    B (« squelette »)         :  8 dimensions — voir skeleton_descriptors.py
    C (« fusion »)            : A (+) B après standardisation de chaque bloc,
                               avec pondération optionnelle.

Normalisation
-------------
Les descripteurs ont des échelles très différentes (circularité dans [0,1],
périmètre normalisé ~4-17, moments de Hu en log10, longueurs de branche ~0.1-2).
Une distance euclidienne brute serait dominée par les variables à grande
variance. On applique donc une **standardisation z-score** :

        z_ij = (x_ij - mu_j) / sigma_j

estimée sur l'ensemble des images indexées (statistiques de la base). C'est la
normalisation classique en CBIR : elle rend chaque dimension de variance
unitaire et donc comparable.

Choix de sigma : on utilise l'écart-type, mais les dimensions constantes
(sigma = 0) sont laissées telles quelles (mise à l'échelle 1) pour éviter une
division par zéro.

Vérifications
-------------
    - aucune valeur NaN ou infinie n'est acceptée : le script lève une erreur ;
    - les statistiques de normalisation (mu, sigma) sont sauvegardées afin que
      l'image requête soit normalisée exactement comme les images de la base
      (indispensable, sinon les distances n'ont plus de sens).

Sorties
-------
    results/features/features.csv        : descripteurs bruts + métadonnées
    results/features/features.npz        : matrices A/B/C normalisées + noms
    results/features/normalization.json  : mu/sigma par bloc
    results/features/extraction_report.txt
"""

from __future__ import annotations

import csv
import json
import sys
import time
from pathlib import Path

import numpy as np
from sklearn.preprocessing import StandardScaler

# Rendre les modules importables quand on exécute le script directement
sys.path.insert(0, str(Path(__file__).resolve().parent))

from preprocessing import preprocess  # noqa: E402
from shape_descriptors import SHAPE_FEATURE_NAMES, extract_shape_features  # noqa: E402
from skeleton_descriptors import SKEL_FEATURE_NAMES, extract_skeleton_features  # noqa: E402

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}
NAME_SPLIT = "-"


def category_of(path: Path) -> str:
    """Catégorie = préfixe du nom de fichier (ex. 'apple-3.jpg' -> 'apple')."""
    stem = path.stem
    if NAME_SPLIT in stem:
        return stem.rsplit(NAME_SPLIT, 1)[0]
    return stem


def list_images(dataset_dir: Path) -> list[Path]:
    """Liste triée des images du dataset."""
    files = [p for p in dataset_dir.rglob("*")
             if p.is_file() and p.suffix.lower() in IMAGE_EXTS]
    return sorted(files, key=lambda p: p.name)


# ---------------------------------------------------------------------------
# Extraction
# ---------------------------------------------------------------------------
def extract_dataset(dataset_dir: str | Path, align: bool = True,
                    verbose: bool = True) -> tuple[list[dict], np.ndarray, np.ndarray]:
    """
    Extrait les descripteurs de toutes les images.

    Retour
    ------
    meta : liste de dicts (chemin, catégorie, angle d'alignement, statut)
    X_shape : matrice (n, 15)
    X_skel  : matrice (n, 8)
    """
    dataset_dir = Path(dataset_dir)
    files = list_images(dataset_dir)
    if not files:
        raise SystemExit(f"Aucune image trouvée dans {dataset_dir}")

    meta, rows_shape, rows_skel = [], [], []
    n_errors = 0
    t0 = time.time()

    for i, path in enumerate(files, start=1):
        try:
            res = preprocess(path, align=align)
            # Vecteur A : masque aligné (ACP) — nécessaire pour le rapport
            # d'aspect et la rectangularité qui ne sont pas invariants à la
            # rotation.
            fs = extract_shape_features(res["mask"])
            # Vecteur B : masque NON tourné — les descripteurs de squelette
            # sont intrinsèquement invariants à la rotation ; éviter la
            # rotation supprime les artefacts d'interpolation de grille.
            fk = extract_skeleton_features(res["mask_native"])
        except Exception as exc:                      # image corrompue, etc.
            n_errors += 1
            print(f"  [ERREUR] {path.name} : {exc}", file=sys.stderr)
            continue

        rows_shape.append([fs[k] for k in SHAPE_FEATURE_NAMES])
        rows_skel.append([fk[k] for k in SKEL_FEATURE_NAMES])
        meta.append({
            "path": str(path),
            "filename": path.name,
            "category": category_of(path),
            "align_status": res.get("align_status", "disabled"),
            "align_angle": round(float(res.get("align_angle", 0.0)), 2),
            "bbox_w": res["bbox"][2],
            "bbox_h": res["bbox"][3],
        })

        if verbose and (i % 20 == 0 or i == len(files)):
            print(f"  {i:3d}/{len(files)} images traitées ({time.time() - t0:.1f}s)")

    X_shape = np.array(rows_shape, dtype=np.float64)
    X_skel = np.array(rows_skel, dtype=np.float64)

    # --- contrôle d'intégrité -------------------------------------------
    for name, X in (("A", X_shape), ("B", X_skel)):
        if not np.isfinite(X).all():
            bad = np.argwhere(~np.isfinite(X))
            raise RuntimeError(
                f"Vecteur {name} : {len(bad)} valeurs non finies "
                f"(premières : {bad[:5].tolist()})"
            )
    if n_errors:
        print(f"  [ATTENTION] {n_errors} image(s) ignorée(s).", file=sys.stderr)

    return meta, X_shape, X_skel


# ---------------------------------------------------------------------------
# Normalisation
# ---------------------------------------------------------------------------
def fit_normalizers(X_shape: np.ndarray, X_skel: np.ndarray) -> dict:
    """Ajuste un StandardScaler par bloc et renvoie les paramètres."""
    scalers = {}
    for name, X in (("A", X_shape), ("B", X_skel)):
        sc = StandardScaler().fit(X)
        # sigma nul -> on force une échelle de 1 (dimension constante)
        scale = np.where(sc.scale_ == 0, 1.0, sc.scale_)
        scalers[name] = {"mean": sc.mean_.tolist(), "scale": scale.tolist()}
    return scalers


def apply_normalizer(X: np.ndarray, params: dict) -> np.ndarray:
    """Applique mu/sigma à une matrice ou à un vecteur."""
    mean = np.asarray(params["mean"], dtype=np.float64)
    scale = np.asarray(params["scale"], dtype=np.float64)
    return (np.asarray(X, dtype=np.float64) - mean) / scale


def build_vectors(X_shape: np.ndarray, X_skel: np.ndarray, scalers: dict,
                  w_shape: float = 1.0, w_skel: float = 1.0
                  ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Construit les trois matrices normalisées.

    A = Z(X_shape)                      -> (n, 15)
    B = Z(X_skel)                       -> (n, 8)
    C = [w_A * Z(X_shape) | w_B * Z(X_skel)]

    Les poids permettent de rééquilibrer l'influence des deux blocs dans la
    distance (par défaut 1.0 = concaténation simple des blocs standardisés).
    """
    A = apply_normalizer(X_shape, scalers["A"])
    B = apply_normalizer(X_skel, scalers["B"])
    C = np.hstack([w_shape * A, w_skel * B])
    return A, B, C


# ---------------------------------------------------------------------------
# Sauvegarde
# ---------------------------------------------------------------------------
def save_features(meta: list[dict], X_shape: np.ndarray, X_skel: np.ndarray,
                  A: np.ndarray, B: np.ndarray, C: np.ndarray,
                  scalers: dict, out_dir: str | Path) -> None:
    """Écrit le CSV brut, la matrice npz et les paramètres de normalisation."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1) CSV des descripteurs bruts
    csv_path = out_dir / "features.csv"
    fieldnames = (["filename", "category", "align_status", "align_angle",
                   "bbox_w", "bbox_h"]
                  + [f"A_{k}" for k in SHAPE_FEATURE_NAMES]
                  + [f"B_{k}" for k in SKEL_FEATURE_NAMES])
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for m, a_row, b_row in zip(meta, X_shape, X_skel):
            row = {k: m[k] for k in
                   ["filename", "category", "align_status", "align_angle",
                    "bbox_w", "bbox_h"]}
            row.update({f"A_{k}": float(v) for k, v in
                        zip(SHAPE_FEATURE_NAMES, a_row)})
            row.update({f"B_{k}": float(v) for k, v in
                        zip(SKEL_FEATURE_NAMES, b_row)})
            writer.writerow(row)

    # 2) Matrices npz
    np.savez_compressed(
        out_dir / "features.npz",
        A=A, B=B, C=C,
        X_shape_raw=X_shape, X_skel_raw=X_skel,
        names_shape=np.array(SHAPE_FEATURE_NAMES),
        names_skel=np.array(SKEL_FEATURE_NAMES),
        paths=np.array([m["path"] for m in meta]),
        filenames=np.array([m["filename"] for m in meta]),
        categories=np.array([m["category"] for m in meta]),
    )

    # 3) Paramètres de normalisation (JSON lisible)
    with open(out_dir / "normalization.json", "w", encoding="utf-8") as f:
        json.dump(scalers, f, indent=2)


def load_features(features_dir: str | Path = "results/features") -> dict:
    """Recharge les matrices et les métadonnées sauvegardées."""
    features_dir = Path(features_dir)
    data = np.load(features_dir / "features.npz", allow_pickle=False)
    with open(features_dir / "normalization.json", encoding="utf-8") as f:
        scalers = json.load(f)
    return {
        "A": data["A"], "B": data["B"], "C": data["C"],
        "X_shape_raw": data["X_shape_raw"], "X_skel_raw": data["X_skel_raw"],
        "names_shape": list(data["names_shape"]),
        "names_skel": list(data["names_skel"]),
        "paths": list(data["paths"]),
        "filenames": list(data["filenames"]),
        "categories": list(data["categories"]),
        "scalers": scalers,
    }


# ---------------------------------------------------------------------------
# Rapport
# ---------------------------------------------------------------------------
def write_report(meta: list[dict], X_shape: np.ndarray, X_skel: np.ndarray,
                 A: np.ndarray, B: np.ndarray, C: np.ndarray,
                 out_dir: Path) -> None:
    """Résumé textuel de l'extraction (à recopier dans le rapport)."""
    lines = []
    lines.append("RAPPORT D'EXTRACTION DES CARACTÉRISTIQUES")
    lines.append("=" * 60)
    lines.append(f"Images traitées        : {len(meta)}")
    lines.append(f"Vecteur A (forme)      : {A.shape[1]} dimensions")
    lines.append(f"Vecteur B (squelette)  : {B.shape[1]} dimensions")
    lines.append(f"Vecteur C (fusion)     : {C.shape[1]} dimensions")
    lines.append("")
    lines.append("Statuts d'alignement ACP :")
    from collections import Counter
    for status, n in sorted(Counter(m["align_status"] for m in meta).items()):
        lines.append(f"   {status:<10s} : {n}")
    lines.append("")
    lines.append("Valeurs non finies : " +
                 ("AUCUNE" if (np.isfinite(A).all() and np.isfinite(B).all()
                               and np.isfinite(C).all()) else "PRÉSENTES !"))
    lines.append("")
    lines.append("Statistiques des descripteurs bruts (A) :")
    names = SHAPE_FEATURE_NAMES
    lines.append(f"   {'descripteur':<20s} {'min':>10s} {'moy':>10s} {'max':>10s} {'ecart-type':>12s}")
    for j, k in enumerate(names):
        col = X_shape[:, j]
        lines.append(f"   {k:<20s} {col.min():>10.4f} {col.mean():>10.4f} "
                     f"{col.max():>10.4f} {col.std():>12.4f}")
    lines.append("")
    lines.append("Statistiques des descripteurs bruts (B) :")
    lines.append(f"   {'descripteur':<20s} {'min':>10s} {'moy':>10s} {'max':>10s} {'ecart-type':>12s}")
    for j, k in enumerate(SKEL_FEATURE_NAMES):
        col = X_skel[:, j]
        lines.append(f"   {k:<20s} {col.min():>10.4f} {col.mean():>10.4f} "
                     f"{col.max():>10.4f} {col.std():>12.4f}")

    text = "\n".join(lines)
    (out_dir / "extraction_report.txt").write_text(text, encoding="utf-8")
    print(text)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(description="Extraction des vecteurs A/B/C")
    parser.add_argument("--dataset", default="Formes")
    parser.add_argument("--results", default="results")
    parser.add_argument("--no-align", action="store_true",
                        help="désactive l'alignement ACP (expérience d'ablation)")
    parser.add_argument("--w-shape", type=float, default=1.0,
                        help="poids du bloc A dans le vecteur C")
    parser.add_argument("--w-skel", type=float, default=1.0,
                        help="poids du bloc B dans le vecteur C")
    args = parser.parse_args()

    out_dir = Path(args.results) / "features"
    print("Extraction des descripteurs...")
    meta, X_shape, X_skel = extract_dataset(args.dataset, align=not args.no_align)

    scalers = fit_normalizers(X_shape, X_skel)
    A, B, C = build_vectors(X_shape, X_skel, scalers,
                            w_shape=args.w_shape, w_skel=args.w_skel)
    save_features(meta, X_shape, X_skel, A, B, C, scalers, out_dir)
    write_report(meta, X_shape, X_skel, A, B, C, out_dir)
    print(f"\nFichiers écrits dans : {out_dir}")


if __name__ == "__main__":
    main()
