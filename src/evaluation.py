"""
evaluation.py
=============
Évaluation expérimentale du système CBIR.

Vérité terrain
--------------
Le dataset ne contient **aucune annotation**. La catégorie est déduite du nom
de fichier (``apple-7.jpg`` -> ``apple``). Ce choix est explicite et
vérifiable : il définit quelles images doivent être considérées comme
pertinentes.

    pertinents(requête q) = { images i != q telles que categorie(i) = categorie(q) }

Conséquence assumée : les images d'autres catégories sont considérées comme
non pertinentes *par construction de la tâche* — on évalue la capacité du
système à retrouver la même classe sémantique, pas une similarité « idéale »
inconnue. C'est la seule vérité terrain disponible, et elle est cohérente avec
l'usage du dataset (séries d'objets de même nom).

Cas particuliers
----------------
- La classe ``car`` ne contient qu'**une** image : elle n'a aucun voisin
  pertinent, donc l'AP y est indéfinie. Elle est **exclue des métriques**
  (mais reste dans l'index et peut servir de requête démonstrative).
- Les classes à 2 images ou plus sont toutes évaluées.

Protocole
---------
**Leave-one-out** : chaque image sert de requête une fois, et est retirée de
ses propres résultats.

Pour supprimer tout biais de normalisation, les paramètres mu/sigma sont
**réestimés à chaque pli** sur les n-1 images restantes (normalisation
« out-of-fold »). La requête et les images de la base sont alors standardisées
avec les mêmes statistiques issues uniquement de la base.

Métriques (pour K fixé et pour le classement complet)
-----------------------------------------------------
    Precision@K = |pertinents ∩ top-K| / K
    Recall@K    = |pertinents ∩ top-K| / |pertinents|
    F1@K        = 2 * P@K * R@K / (P@K + R@K)
    AP          = (1/|R|) * sum_{k=1..n} P(k) * rel(k)
    mAP         = moyenne de AP sur les requêtes

où rel(k) vaut 1 si l'image au rang k est pertinente, 0 sinon, et P(k) est la
précision au rang k.
"""

from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import numpy as np
from scipy.spatial.distance import cdist

sys.path.insert(0, str(Path(__file__).resolve().parent))

from indexing import _SCIPY_METRIC, METRICS  # noqa: E402

K_VALUES = (1, 5, 10, 20)
VECTORS = ("A", "B", "C")


# ---------------------------------------------------------------------------
# Métriques
# ---------------------------------------------------------------------------
def precision_at_k(ranked_cats: list[str], query_cat: str, k: int) -> float:
    """Proportion d'images pertinentes parmi les k premiers résultats."""
    top = ranked_cats[:k]
    if not top:
        return 0.0
    return sum(c == query_cat for c in top) / float(k)


def recall_at_k(ranked_cats: list[str], query_cat: str, k: int,
                n_relevant: int) -> float:
    """Proportion des images pertinentes retrouvées dans les k premiers."""
    if n_relevant <= 0:
        return 0.0
    return sum(c == query_cat for c in ranked_cats[:k]) / float(n_relevant)


def f1_at_k(p: float, r: float) -> float:
    """Moyenne harmonique précision/rappel."""
    return 0.0 if (p + r) == 0 else 2.0 * p * r / (p + r)


def average_precision(ranked_cats: list[str], query_cat: str) -> float:
    """Average Precision sur le classement complet."""
    rel = np.array([c == query_cat for c in ranked_cats], dtype=float)
    n_rel = int(rel.sum())
    if n_rel == 0:
        return float("nan")
    cumsum = np.cumsum(rel)
    ranks = np.arange(1, len(rel) + 1)
    precision_at_rank = cumsum / ranks
    return float((precision_at_rank * rel).sum() / n_rel)


# ---------------------------------------------------------------------------
# Boucle d'évaluation
# ---------------------------------------------------------------------------
def evaluate(index_data: dict, vector: str = "A", metric: str = "euclidean",
             ks: tuple[int, ...] = K_VALUES,
             exclude_singletons: bool = True) -> dict:
    """
    Évalue une configuration (vecteur, métrique) en leave-one-out.

    ``index_data`` : dict renvoyé par ``feature_extraction.load_features``
    (contient X_shape_raw, X_skel_raw, categories, filenames, paths).

    Retour : dict contenant les métriques moyennes, par K, ainsi que les
    valeurs détaillées par requête.
    """
    X_shape = np.asarray(index_data["X_shape_raw"], dtype=np.float64)
    X_skel = np.asarray(index_data["X_skel_raw"], dtype=np.float64)
    cats = np.asarray(index_data["categories"])
    filenames = np.asarray(index_data["filenames"])
    n = len(cats)

    counts = {c: int((cats == c).sum()) for c in set(cats.tolist())}
    evaluable = np.array([
        True if (not exclude_singletons or counts[c] >= 2) else False
        for c in cats
    ])

    scipy_metric = _SCIPY_METRIC[metric]
    per_query = []

    for qi in np.where(evaluable)[0]:
        base_mask = np.ones(n, dtype=bool)
        base_mask[qi] = False

        # --- normalisation out-of-fold ---------------------------------
        from sklearn.preprocessing import StandardScaler
        sc_a = StandardScaler().fit(X_shape[base_mask])
        sc_b = StandardScaler().fit(X_skel[base_mask])
        scale_a = np.where(sc_a.scale_ == 0, 1.0, sc_a.scale_)
        scale_b = np.where(sc_b.scale_ == 0, 1.0, sc_b.scale_)

        Z_a_all = (X_shape - sc_a.mean_) / scale_a
        Z_b_all = (X_skel - sc_b.mean_) / scale_b

        if vector == "A":
            all_vec = Z_a_all
        elif vector == "B":
            all_vec = Z_b_all
        elif vector == "C":
            all_vec = np.hstack([Z_a_all, Z_b_all])
        else:
            raise ValueError(f"Vecteur inconnu : {vector}")

        q = all_vec[qi].reshape(1, -1)
        d = cdist(q, all_vec[base_mask], metric=scipy_metric).ravel()
        order = np.argsort(d, kind="stable")
        base_idx = np.where(base_mask)[0]
        ranked_cats = cats[base_idx[order]].tolist()

        query_cat = cats[qi]
        n_rel = counts[query_cat] - 1        # on exclut la requête

        row = {
            "filename": str(filenames[qi]), "category": str(query_cat),
            "n_relevant": n_rel,
            "ap": average_precision(ranked_cats, query_cat),
        }
        for k in ks:
            p = precision_at_k(ranked_cats, query_cat, k)
            r = recall_at_k(ranked_cats, query_cat, k, n_rel)
            row[f"P@{k}"] = p
            row[f"R@{k}"] = r
            row[f"F1@{k}"] = f1_at_k(p, r)
        per_query.append(row)

    # --- agrégats --------------------------------------------------------
    summary = {
        "vector": vector,
        "metric": metric,
        "n_queries": len(per_query),
        "mAP": float(np.nanmean([r["ap"] for r in per_query])),
    }
    for k in ks:
        summary[f"P@{k}"] = float(np.mean([r[f"P@{k}"] for r in per_query]))
        summary[f"R@{k}"] = float(np.mean([r[f"R@{k}"] for r in per_query]))
        summary[f"F1@{k}"] = float(np.mean([r[f"F1@{k}"] for r in per_query]))

    # agrégats par classe
    per_class = {}
    for cat in sorted(set(r["category"] for r in per_query)):
        rows = [r for r in per_query if r["category"] == cat]
        per_class[cat] = {
            "n_queries": len(rows),
            "mAP": float(np.nanmean([r["ap"] for r in rows])),
            **{f"P@{k}": float(np.mean([r[f"P@{k}"] for r in rows]))
               for k in ks},
        }

    return {"summary": summary, "per_query": per_query, "per_class": per_class}


# ---------------------------------------------------------------------------
# Campagne complète
# ---------------------------------------------------------------------------
def run_campaign(index_data: dict, vectors: tuple[str, ...] = VECTORS,
                 metrics: tuple[str, ...] = ("euclidean", "manhattan"),
                 ks: tuple[int, ...] = K_VALUES) -> dict:
    """Évalue toutes les combinaisons (vecteur, métrique)."""
    results = {}
    for v in vectors:
        for m in metrics:
            print(f"  → vecteur {v}, métrique {m} ...", end="", flush=True)
            results[(v, m)] = evaluate(index_data, vector=v, metric=m, ks=ks)
            s = results[(v, m)]["summary"]
            print(f" mAP = {s['mAP']:.4f}")
    return results


# ---------------------------------------------------------------------------
# Sauvegarde
# ---------------------------------------------------------------------------
def save_results(results: dict, out_dir: str | Path,
                 ks: tuple[int, ...] = K_VALUES) -> None:
    """Écrit les tableaux CSV et les graphiques."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    plots_dir = out_dir.parent / "plots"
    plots_dir.mkdir(parents=True, exist_ok=True)

    # 1) Tableau récapitulatif
    summary_path = out_dir / "evaluation_summary.csv"
    with open(summary_path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        header = ["vecteur", "metrique", "n_requetes", "mAP"]
        for k in ks:
            header += [f"P@{k}", f"R@{k}", f"F1@{k}"]
        w.writerow(header)
        for (v, m), res in results.items():
            s = res["summary"]
            row = [v, m, s["n_queries"], f"{s['mAP']:.4f}"]
            for k in ks:
                row += [f"{s[f'P@{k}']:.4f}", f"{s[f'R@{k}']:.4f}",
                        f"{s[f'F1@{k}']:.4f}"]
            w.writerow(row)

    # 2) Résultats par requête (toutes configurations)
    detail_path = out_dir / "evaluation_per_query.csv"
    with open(detail_path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        header = ["vecteur", "metrique", "fichier", "categorie", "n_pertinents", "AP"]
        for k in ks:
            header += [f"P@{k}", f"R@{k}", f"F1@{k}"]
        w.writerow(header)
        for (v, m), res in results.items():
            for r in res["per_query"]:
                row = [v, m, r["filename"], r["category"], r["n_relevant"],
                       f"{r['ap']:.4f}"]
                for k in ks:
                    row += [f"{r[f'P@{k}']:.4f}", f"{r[f'R@{k}']:.4f}",
                            f"{r[f'F1@{k}']:.4f}"]
                w.writerow(row)

    # 3) mAP par classe
    class_path = out_dir / "evaluation_per_class.csv"
    with open(class_path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["vecteur", "metrique", "categorie", "n_requetes",
                    "mAP"] + [f"P@{k}" for k in ks])
        for (v, m), res in results.items():
            for cat, pc in res["per_class"].items():
                w.writerow([v, m, cat, pc["n_queries"], f"{pc['mAP']:.4f}"]
                           + [f"{pc[f'P@{k}']:.4f}" for k in ks])

    print(f"[csv] {summary_path}")
    print(f"[csv] {detail_path}")
    print(f"[csv] {class_path}")

    # 4) Graphiques
    _plot_summary(results, ks, plots_dir)
    _plot_precision_curves(results, ks, plots_dir)
    _plot_per_class(results, plots_dir)
    _plot_ap_distribution(results, plots_dir)
    print(f"[plots] Graphiques dans {plots_dir}")


def _plot_summary(results: dict, ks: tuple[int, ...], plots_dir: Path) -> None:
    """Diagramme en barres du mAP par (vecteur, métrique)."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    labels, values, colors = [], [], []
    palette = {"A": "#4C72B0", "B": "#DD8452", "C": "#55A868"}
    for (v, m), res in results.items():
        labels.append(f"{v}\n{m}")
        values.append(res["summary"]["mAP"])
        colors.append(palette[v])

    fig, ax = plt.subplots(figsize=(max(6, 1.4 * len(labels)), 4.5))
    bars = ax.bar(range(len(labels)), values, color=colors)
    ax.set_xticks(range(len(labels)))
    ax.set_xticklabels(labels, fontsize=9)
    ax.set_ylabel("mAP")
    ax.set_ylim(0, 1.05)
    ax.set_title("mAP par représentation et par distance")
    ax.grid(axis="y", alpha=0.3)
    for b, v in zip(bars, values):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.02, f"{v:.3f}",
                ha="center", fontsize=8)
    fig.tight_layout()
    fig.savefig(plots_dir / "evaluation_map.png", dpi=130)
    plt.close(fig)


def _plot_precision_curves(results: dict, ks: tuple[int, ...],
                           plots_dir: Path) -> None:
    """Courbes Precision@K pour chaque vecteur, une sous-figure par métrique."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    metrics = sorted(set(m for (_, m) in results))
    fig, axes = plt.subplots(1, len(metrics), figsize=(5.2 * len(metrics), 4.2),
                             sharey=True)
    axes = np.atleast_1d(axes)
    markers = {"A": "o", "B": "s", "C": "^"}
    for ax, metric in zip(axes, metrics):
        for v in sorted(set(v for (v, m) in results if m == metric)):
            res = results[(v, metric)]
            ys = [res["summary"][f"P@{k}"] for k in ks]
            ax.plot(ks, ys, marker=markers[v], label=f"Vecteur {v}")
        ax.set_xlabel("K")
        ax.set_ylabel("Precision@K")
        ax.set_title(f"Distance : {metric}")
        ax.set_xticks(list(ks))
        ax.set_ylim(0, 1.02)
        ax.grid(alpha=0.3)
        ax.legend()
    fig.suptitle("Précision en fonction du nombre de résultats retournés")
    fig.tight_layout()
    fig.savefig(plots_dir / "evaluation_precision_k.png", dpi=130)
    plt.close(fig)


def _plot_per_class(results: dict, plots_dir: Path) -> None:
    """Barres groupées du mAP par classe et par vecteur (une figure par métrique)."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    for metric in sorted(set(m for (_, m) in results)):
        vectors = sorted(set(v for (v, m) in results if m == metric))
        classes = sorted(results[(vectors[0], metric)]["per_class"].keys())
        width = 0.8 / len(vectors)
        fig, ax = plt.subplots(figsize=(max(8, 0.9 * len(classes)), 4.5))
        for i, v in enumerate(vectors):
            pc = results[(v, metric)]["per_class"]
            vals = [pc[c]["mAP"] for c in classes]
            ax.bar(np.arange(len(classes)) + i * width, vals, width,
                   label=f"Vecteur {v}")
        ax.set_xticks(np.arange(len(classes)) + 0.4 - width / 2)
        ax.set_xticklabels(classes, rotation=45, ha="right")
        ax.set_ylabel("mAP")
        ax.set_ylim(0, 1.05)
        ax.set_title(f"mAP par classe — distance {metric}")
        ax.grid(axis="y", alpha=0.3)
        ax.legend()
        fig.tight_layout()
        fig.savefig(plots_dir / f"evaluation_per_class_{metric}.png", dpi=130)
        plt.close(fig)


def _plot_ap_distribution(results: dict, plots_dir: Path) -> None:
    """Boîtes à moustaches de la distribution des AP par vecteur."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    metrics = sorted(set(m for (_, m) in results))
    fig, axes = plt.subplots(1, len(metrics), figsize=(5.2 * len(metrics), 4.2),
                             sharey=True)
    axes = np.atleast_1d(axes)
    for ax, metric in zip(axes, metrics):
        vectors = sorted(set(v for (v, m) in results if m == metric))
        data = [[r["ap"] for r in results[(v, metric)]["per_query"]]
                for v in vectors]
        ax.boxplot(data, tick_labels=[f"Vecteur {v}" for v in vectors])
        ax.set_ylabel("Average Precision")
        ax.set_title(f"Distance : {metric}")
        ax.grid(alpha=0.3)
    fig.suptitle("Distribution de l'AP sur les requêtes")
    fig.tight_layout()
    fig.savefig(plots_dir / "evaluation_ap_boxplot.png", dpi=130)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Affichage
# ---------------------------------------------------------------------------
def print_summary_table(results: dict, ks: tuple[int, ...] = K_VALUES) -> None:
    """Affiche le tableau récapitulatif dans le terminal."""
    line = "=" * 92
    print(f"\n{line}")
    print("RÉSULTATS D'ÉVALUATION — leave-one-out, vérité terrain = catégorie")
    print(line)
    head = f"{'Vect':<5}{'Distance':<12}{'mAP':>8}" + "".join(
        f"{'P@' + str(k):>8}{'R@' + str(k):>8}{'F1@' + str(k):>8}" for k in ks)
    print(head)
    print("-" * 92)
    for (v, m), res in results.items():
        s = res["summary"]
        row = f"{v:<5}{m:<12}{s['mAP']:>8.3f}" + "".join(
            f"{s[f'P@{k}']:>8.3f}{s[f'R@{k}']:>8.3f}{s[f'F1@{k}']:>8.3f}"
            for k in ks)
        print(row)
    print(line)
    print("P@K : précision au rang K ; R@K : rappel ; F1@K : F1 ; mAP : moyenne des AP")
    print(f"{line}\n")


def print_per_class_table(results: dict, vector: str = "C",
                          metric: str = "euclidean") -> None:
    """Affiche le mAP par classe pour une configuration."""
    res = results.get((vector, metric))
    if res is None:
        return
    line = "=" * 60
    print(f"{line}\nmAP par classe — vecteur {vector}, distance {metric}\n{line}")
    print(f"{'classe':<14}{'requêtes':>10}{'mAP':>10}{'P@10':>10}")
    print("-" * 60)
    for cat, pc in res["per_class"].items():
        print(f"{cat:<14}{pc['n_queries']:>10}{pc['mAP']:>10.3f}{pc['P@10']:>10.3f}")
    print(f"{line}\n")


def main() -> None:
    import argparse
    import time

    from feature_extraction import load_features

    parser = argparse.ArgumentParser(description="Évaluation du système CBIR")
    parser.add_argument("--features", default="results/features")
    parser.add_argument("--results", default="results")
    parser.add_argument("--vectors", default="A,B,C")
    parser.add_argument("--metrics", default="euclidean,manhattan")
    args = parser.parse_args()

    data = load_features(args.features)
    vectors = tuple(v.strip().upper() for v in args.vectors.split(",") if v.strip())
    metrics = tuple(m.strip() for m in args.metrics.split(",") if m.strip())

    print("Évaluation en cours...")
    t0 = time.time()
    results = run_campaign(data, vectors=vectors, metrics=metrics)
    print(f"Terminé en {time.time() - t0:.1f}s")

    print_summary_table(results)
    print_per_class_table(results, vector="C", metric="euclidean")
    save_results(results, Path(args.results) / "retrieval")

    # sauvegarde JSON brute pour le rapport
    payload = {f"{v}|{m}": res for (v, m), res in results.items()}
    with open(Path(args.results) / "retrieval" / "evaluation_raw.json", "w",
              encoding="utf-8") as f:
        json.dump(payload, f, indent=2)


if __name__ == "__main__":
    main()
