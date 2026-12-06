"""
retrieval.py
============
Moteur de recherche CBIR en ligne de commande.

Étapes d'une requête
--------------------
    1. charger l'index (vecteurs normalisés de la base + mu/sigma) ;
    2. prétraiter l'image requête exactement comme les images de la base ;
    3. extraire ses descripteurs et les normaliser avec les mu/sigma de la base ;
    4. calculer les distances à toutes les images indexées ;
    5. trier par distance croissante ;
    6. exclure la requête de ses propres résultats si elle appartient à la base ;
    7. afficher les K meilleurs résultats (et sauvegarder CSV + montage image).

Exemple
-------
    python src/retrieval.py --query Formes/bat-3.jpg --vector C --metric manhattan --k 10
"""

from __future__ import annotations

import csv
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

from indexing import (METRICS, VECTOR_NAMES, ShapeIndex, format_results,  # noqa: E402
                      vectorize_image)


def save_results_csv(results: list[dict], out_path: Path, query: str,
                     vector: str, metric: str) -> None:
    """Sauvegarde le classement au format CSV."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["requete", "vecteur", "metrique", "rang", "distance",
                         "categorie", "fichier", "chemin"])
        for r in results:
            writer.writerow([str(query), vector, metric, r["rank"],
                             f"{r['distance']:.6f}", r["category"],
                             r["filename"], r["path"]])


def save_montage(results: list[dict], query_path: str | Path, out_path: Path,
                 title: str, k_show: int = 10) -> None:
    """Génère une image montrant la requête et les résultats retrouvés."""
    import cv2
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    k_show = min(k_show, len(results))
    ncols = min(5, k_show + 1)
    nrows = int(np.ceil((k_show + 1) / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(3.2 * ncols, 3.2 * nrows))
    axes = np.atleast_1d(axes).ravel()
    for ax in axes:
        ax.axis("off")

    # la requête
    q_img = cv2.imread(str(query_path), cv2.IMREAD_GRAYSCALE)
    if q_img is not None:
        axes[0].imshow(q_img, cmap="gray")
        axes[0].set_title(f"REQUÊTE\n{Path(query_path).name}", fontsize=9,
                          color="tab:blue")
        axes[0].axis("off")

    for i, r in enumerate(results[:k_show], start=1):
        img = cv2.imread(r["path"], cv2.IMREAD_GRAYSCALE)
        if img is None:
            continue
        axes[i].imshow(img, cmap="gray")
        axes[i].set_title(f"#{r['rank']} {r['category']}\nd={r['distance']:.4f}",
                          fontsize=8)
        axes[i].axis("off")

    fig.suptitle(title)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=110)
    plt.close(fig)


def run_query(index: ShapeIndex, query_path: str | Path, vector: str = "A",
              metric: str = "euclidean", k: int = 10,
              save: bool = True, results_dir: str | Path = "results/retrieval",
              verbose: bool = True) -> list[dict]:
    """
    Exécute une requête complète et renvoie le classement.

    Fonction réutilisée par ``evaluation.py`` et ``main.py``.
    """
    query_path = Path(query_path)
    if not query_path.is_file():
        raise FileNotFoundError(f"Image requête introuvable : {query_path}")

    q_vec = vectorize_image(query_path, index.scalers, vector=vector)
    results = index.search(q_vec, vector=vector, metric=metric, k=k,
                           exclude=query_path)

    if verbose:
        print(format_results(results, str(query_path), vector, metric))

    if save:
        stem = f"{query_path.stem}__{vector}__{metric}"
        out_dir = Path(results_dir)
        save_results_csv(results, out_dir / f"{stem}.csv", query_path, vector, metric)
        save_montage(results, query_path, out_dir / f"{stem}.png",
                     title=f"{VECTOR_NAMES.get(vector, vector)} — "
                           f"{METRICS.get(metric, metric)}")
        if verbose:
            print(f"[sauvegarde] {out_dir / (stem + '.csv')}")
            print(f"[sauvegarde] {out_dir / (stem + '.png')}")

    return results


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(description="Recherche CBIR par la forme")
    parser.add_argument("--query", required=True, help="image requête")
    parser.add_argument("--vector", default="A", choices=["A", "B", "C"])
    parser.add_argument("--metric", default="euclidean",
                        choices=list(METRICS.keys()))
    parser.add_argument("--k", type=int, default=10)
    parser.add_argument("--features", default="results/features")
    parser.add_argument("--results", default="results/retrieval")
    parser.add_argument("--no-save", action="store_true",
                        help="n'écrit ni CSV ni montage")
    args = parser.parse_args()

    index = ShapeIndex.from_features_dir(args.features)
    run_query(index, args.query, vector=args.vector, metric=args.metric,
              k=args.k, save=not args.no_save, results_dir=args.results)


if __name__ == "__main__":
    main()
