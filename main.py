"""
main.py
=======
Point d'entrée du projet CBIR « forme et squelette ».

Exécute le pipeline complet, dans l'ordre :

    1. analyse exploratoire du dataset            (dataset_analysis.py)
    2. extraction des descripteurs A, B, C        (feature_extraction.py)
    3. construction de l'index                    (indexing.py)
    4. évaluation expérimentale : P@K, R@K, mAP   (evaluation.py)
    5. démonstration de recherche                 (retrieval.py)

Exemples
--------
    # pipeline complet
    python main.py

    # tout sauf l'analyse exploratoire (déjà faite)
    python main.py --skip-analysis

    # recherche unique
    python main.py --query Formes/bat-3.jpg --vector C --metric manhattan --k 10

Utilisez l'interpréteur de l'environnement virtuel :
    .venv/bin/python main.py
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

# Permettre l'exécution depuis la racine du projet
ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))


def step(title: str) -> None:
    """Affiche un titre d'étape."""
    print("\n" + "#" * 78)
    print(f"# {title}")
    print("#" * 78)


def main() -> None:
    parser = argparse.ArgumentParser(description="CBIR basé sur la forme et le squelette")
    parser.add_argument("--dataset", default="Formes", help="dossier des images")
    parser.add_argument("--results", default="results", help="dossier de sortie")
    parser.add_argument("--skip-analysis", action="store_true",
                        help="ne pas refaire l'analyse exploratoire")
    parser.add_argument("--skip-evaluation", action="store_true",
                        help="ne pas refaire l'évaluation")
    parser.add_argument("--query", default=None,
                        help="si fourni, exécute seulement une recherche")
    parser.add_argument("--vector", default="C", choices=["A", "B", "C"])
    parser.add_argument("--metric", default="manhattan",
                        choices=["euclidean", "manhattan", "cosine"])
    parser.add_argument("--k", type=int, default=10)
    args = parser.parse_args()

    dataset = ROOT / args.dataset if not Path(args.dataset).is_absolute() else Path(args.dataset)
    results = ROOT / args.results if not Path(args.results).is_absolute() else Path(args.results)
    features_dir = results / "features"

    # ---------------------------------------------------------------- requête
    if args.query:
        from indexing import ShapeIndex
        from retrieval import run_query

        step(f"RECHERCHE — requête : {args.query}")
        index = ShapeIndex.from_features_dir(features_dir)
        run_query(index, args.query, vector=args.vector, metric=args.metric,
                  k=args.k, results_dir=results / "retrieval")
        return

    # ------------------------------------------------------- 1. analyse
    if not args.skip_analysis:
        step("1/5 — ANALYSE EXPLORATOIRE DU DATASET")
        from dataset_analysis import (analyze_image, list_images, print_report,
                                      save_plots)

        images = list_images(dataset)
        records = [analyze_image(p) for p in images]
        import csv
        results.mkdir(parents=True, exist_ok=True)
        with open(results / "dataset_summary.csv", "w", newline="",
                  encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(records[0].keys()))
            writer.writeheader()
            writer.writerows(records)
        print_report(records, dataset)
        save_plots(records, dataset, results / "plots")

    # ------------------------------------------------- 2. extraction
    step("2/5 — EXTRACTION DES DESCRIPTEURS (A, B, C)")
    from feature_extraction import (build_vectors, extract_dataset, fit_normalizers,
                                    save_features, write_report)

    meta, X_shape, X_skel = extract_dataset(dataset)
    scalers = fit_normalizers(X_shape, X_skel)
    A, B, C = build_vectors(X_shape, X_skel, scalers)
    save_features(meta, X_shape, X_skel, A, B, C, scalers, features_dir)
    write_report(meta, X_shape, X_skel, A, B, C, features_dir)

    # ------------------------------------------------- 3. index
    step("3/5 — CONSTRUCTION DE L'INDEX")
    from indexing import ShapeIndex

    index = ShapeIndex.from_features_dir(features_dir)
    print(f"Index construit : {len(index)} images")
    for name, mat in index.vectors.items():
        print(f"  Vecteur {name} : {mat.shape[0]} x {mat.shape[1]}  "
              f"(moyenne={mat.mean():+.4f}, écart-type={mat.std():.4f})")
    cats = sorted(set(index.categories))
    print(f"  Catégories ({len(cats)}) : {', '.join(cats)}")

    # ------------------------------------------------- 4. évaluation
    if not args.skip_evaluation:
        step("4/5 — ÉVALUATION EXPÉRIMENTALE")
        from evaluation import (print_per_class_table, print_summary_table,
                                run_campaign, save_results)
        from feature_extraction import load_features

        data = load_features(features_dir)
        campaign = run_campaign(data)
        print_summary_table(campaign)
        print_per_class_table(campaign, vector="C", metric="manhattan")
        save_results(campaign, results / "retrieval")

        import json
        with open(results / "retrieval" / "evaluation_raw.json", "w",
                  encoding="utf-8") as f:
            json.dump({f"{v}|{m}": r for (v, m), r in campaign.items()},
                      f, indent=2)

    # ------------------------------------------------- 5. démonstration
    step("5/5 — DÉMONSTRATION DE RECHERCHE")
    from retrieval import run_query

    demo_queries = ["bat-3.jpg", "classic-5.jpg", "camel-7.jpg"]
    for q in demo_queries:
        path = dataset / q
        if path.is_file():
            print(f"\n>>> Requête : {q} (vecteur C, Manhattan, k=5)")
            run_query(index, path, vector="C", metric="manhattan", k=5,
                      results_dir=results / "retrieval")

    print("\nPipeline terminé.")
    print(f"Résultats : {results}")


if __name__ == "__main__":
    main()
