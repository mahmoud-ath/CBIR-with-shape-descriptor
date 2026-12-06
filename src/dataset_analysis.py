"""
dataset_analysis.py
===================
Analyse exploratoire du dossier ``Formes``.

Ce module NE modifie pas les images et n'extrait PAS encore de descripteurs
de forme/squelette. Il répond uniquement aux questions factuelles de l'étape 3
du cahier des charges :

    - nombre total d'images, extensions ;
    - dimensions (largeur x hauteur) ;
    - mode colorimétrique (niveaux de gris / couleur / binaire) ;
    - vérification du caractère binaire ;
    - répartition premier plan / arrière-plan ;
    - présence de bruit (petites composantes isolées) ;
    - présence de formes multiples (nombre de composantes connexes signif.)
    - position et orientation des objets ;
    - organisation éventuelle en sous-dossiers ;
    - nom de catégorie déduit du nom de fichier (ex. "apple-1.jpg" -> "apple").

Sorties :
    results/dataset_summary.csv      : une ligne par image (faits mesurés)
    results/plots/dataset_grid.png   : grille d'exemples par catégorie
    results/plots/dimensions.png     : distribution des dimensions
    results/plots/foreground_ratio.png : histogramme du taux de premier plan
    results/plots/intensity_hist.png : histogramme des niveaux de gris

Usage :
    python src/dataset_analysis.py [--dataset Formes]
"""

from __future__ import annotations

import argparse
import csv
import re
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import numpy as np

# matplotlib en mode non interactif (pas d'écran requis pour sauvegarder)
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

# ---------------------------------------------------------------------------
# Constantes
# ---------------------------------------------------------------------------
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".gif"}
# Un pixel est "saturé" s'il est à moins de BINARY_TOL près de 0 ou 255.
BINARY_TOL = 5
# Seuil d'aire minimale (en pixels) pour considérer une composante connexe
# comme une "vraie" forme.
MIN_COMPONENT_AREA = 30
# Regex de nommage : <categorie><séparateur><indice>.<ext>
NAME_RE = re.compile(r"^(?P<cat>.+?)[-_]\d+$")


# ---------------------------------------------------------------------------
# Utilitaires
# ---------------------------------------------------------------------------
def category_of(path: Path) -> str:
    """Déduit la catégorie à partir du nom de fichier (sans extension)."""
    stem = path.stem
    m = NAME_RE.match(stem)
    return m.group("cat") if m else stem


def list_images(dataset_dir: Path) -> list[Path]:
    """Liste récursivement les images du dataset (tri stable)."""
    files = [
        p
        for p in dataset_dir.rglob("*")
        if p.is_file() and p.suffix.lower() in IMAGE_EXTS
    ]
    return sorted(files, key=lambda p: str(p))


def border_background_value(gray: np.ndarray) -> int:
    """
    Estime la valeur d'intensité de l'arrière-plan.

    Hypothèse : le contour de l'image appartient majoritairement au fond.
    On prend la valeur la plus fréquente des pixels de bordure.
    """
    h, w = gray.shape
    border = np.concatenate(
        [gray[0, :], gray[-1, :], gray[:, 0], gray[:, -1]]
    )
    return int(np.bincount(border).argmax())


def analyze_image(path: Path) -> dict:
    """Mesure les propriétés factuelles d'une image."""
    raw = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if raw is None:
        raise RuntimeError(f"Impossible de lire l'image : {path}")

    h, w = raw.shape[:2]
    channels = 1 if raw.ndim == 2 else raw.shape[2]

    # Conversion en niveaux de gris
    if channels == 3:
        gray = cv2.cvtColor(raw, cv2.COLOR_BGR2GRAY)
    elif channels == 4:
        gray = cv2.cvtColor(raw, cv2.COLOR_BGRA2GRAY)
    else:
        gray = raw

    # --- Caractère binaire -------------------------------------------------
    n_unique = int(np.unique(gray).size)
    saturated = ((gray <= BINARY_TOL) | (gray >= 255 - BINARY_TOL)).mean()
    is_binary = n_unique <= 2 or saturated >= 0.995

    # --- Fond / premier plan ----------------------------------------------
    bg_val = border_background_value(gray)
    fg_mask = gray != bg_val
    fg_ratio = float(fg_mask.mean())

    # Nettoyage léger uniquement pour COMPTER les composantes (pas pour
    # les descripteurs) : on retire le bruit impulsionnel < 3 px.
    mask_u8 = fg_mask.astype(np.uint8)
    n_labels, labels, stats, cents = cv2.connectedComponentsWithStats(
        mask_u8, connectivity=8
    )
    areas = stats[1:, cv2.CC_STAT_AREA] if n_labels > 1 else np.array([])
    significant = areas[areas >= MIN_COMPONENT_AREA]
    n_components = int(significant.size)
    n_noise = int((areas < MIN_COMPONENT_AREA).sum())

    # --- Boîte englobante et descripteurs géométriques bruts --------------
    # Boîte englobante du premier plan significatif
    if significant.size > 0:
        ys, xs = np.where(fg_mask)
        x0, x1 = int(xs.min()), int(xs.max())
        y0, y1 = int(ys.min()), int(ys.max())
        bbox_w, bbox_h = x1 - x0 + 1, y1 - y0 + 1
        # Centroïde du plus grand objet
        biggest = 1 + int(np.argmax(areas))
        cx, cy = cents[biggest]
        touches_border = bool(
            x0 == 0 or y0 == 0 or x1 == w - 1 or y1 == h - 1
        )
    else:
        bbox_w = bbox_h = 0
        cx = cy = float("nan")
        touches_border = False

    # Orientation (via moments) du plus grand objet
    orientation_deg = float("nan")
    if significant.size > 0:
        m = cv2.moments((labels == biggest).astype(np.uint8) * 255, binaryImage=True)
        if m["mu20"] != m["mu02"]:
            orientation_deg = 0.5 * np.degrees(
                np.arctan2(2 * m["mu11"], (m["mu20"] - m["mu02"]))
            )

    # --- Bruit : écart entre l'image et un filtrage médian 3x3 ------------
    denoised = cv2.medianBlur(gray, 3)
    noise_ratio = float((np.abs(gray.astype(np.int16) - denoised.astype(np.int16)) > 10).mean())

    return {
        "path": str(path),
        "filename": path.name,
        "category": category_of(path),
        "width": w,
        "height": h,
        "channels": channels,
        "n_unique_gray": n_unique,
        "is_binary": bool(is_binary),
        "bg_value": bg_val,
        "fg_ratio": round(fg_ratio, 4),
        "n_components": n_components,
        "n_small_components": n_noise,
        "bbox_w": bbox_w,
        "bbox_h": bbox_h,
        "aspect_bbox": round(bbox_w / bbox_h, 4) if bbox_h else float("nan"),
        "centroid_x": round(float(cx), 2),
        "centroid_y": round(float(cy), 2),
        "orientation_deg": round(orientation_deg, 2) if not np.isnan(orientation_deg) else "",
        "touches_border": bool(touches_border),
        "noise_ratio": round(noise_ratio, 5),
    }


# ---------------------------------------------------------------------------
# Rapport texte
# ---------------------------------------------------------------------------
def print_report(records: list[dict], dataset_dir: Path) -> None:
    n = len(records)
    cat_counts = Counter(r["category"] for r in records)
    dims = Counter((r["width"], r["height"]) for r in records)
    channels = Counter(r["channels"] for r in records)
    binaries = sum(r["is_binary"] for r in records)
    multi = sum(r["n_components"] > 1 for r in records)
    noisy = sum(r["n_small_components"] > 0 for r in records)
    borders = sum(r["touches_border"] for r in records)

    fg = np.array([r["fg_ratio"] for r in records])
    bg_vals = Counter(r["bg_value"] for r in records)

    line = "=" * 78
    print(f"\n{line}\nANALYSE EXPLORATOIRE DU DATASET : {dataset_dir}\n{line}")

    print(f"\n[1] Nombre total d'images : {n}")
    print(f"[2] Extensions            : {dict(Counter(Path(r['filename']).suffix.lower() for r in records))}")

    print(f"\n[3] Catégories déduites du nom de fichier ({len(cat_counts)} classes) :")
    for cat, c in sorted(cat_counts.items()):
        print(f"    {cat:<12s} : {c:3d} image(s)")

    print(f"\n[4] Dimensions distinctes ({len(dims)}) :")
    for (w_, h_), c in sorted(dims.items(), key=lambda kv: -kv[1])[:10]:
        print(f"    {w_} x {h_}  -> {c} image(s)")
    if len(dims) > 10:
        print(f"    ... ({len(dims) - 10} autres résolutions)")

    print(f"\n[5] Mode colorimétrique (nb de canaux lus) : {dict(channels)}")
    print(f"    Images binaires (<=2 niveaux ou ~100% saturés) : {binaries}/{n}")

    print(f"\n[6] Valeur de fond dominante (mode des bordures) : {dict(bg_vals.most_common(5))}")
    print(f"    Taux de premier plan : min={fg.min():.4f}  moy={fg.mean():.4f}  max={fg.max():.4f}")
    print(f"    Images avec ≥2 composantes significatives : {multi}/{n}")
    print(f"    Images avec petites composantes (bruit)   : {noisy}/{n}")
    print(f"    Images dont l'objet touche la bordure      : {borders}/{n}")

    # Symétrie / orientation
    orients = [r["orientation_deg"] for r in records if r["orientation_deg"] != ""]
    if orients:
        orients = np.array(orients, dtype=float)
        print(f"\n[7] Orientation (moments du plus grand objet) : "
              f"min={orients.min():.1f}°  moy={orients.mean():.1f}°  max={orients.max():.1f}°")

    print(f"\n{line}\n")
    print("[OBSERVATIONS CLÉS]")
    print(f"  - Dataset mono-dossier, {len(cat_counts)} catégories implicites (préfixe du nom).")
    print(f"  - Toutes les images sont-elles binaires ? {'OUI' if binaries == n else 'NON'}.")
    print(f"  - Résolution constante ? {'OUI' if len(dims) == 1 else 'NON (normalisation requise)'}.")
    print(f"  - Formes uniques par image ? {'OUI' if multi == 0 else 'NON (à nettoyer)'}.")
    print(f"  - Bruit détecté ? {'NON' if noisy == 0 else 'OUI (filtrage médian à prévoir)'}.")
    print(f"  - Objets touchant les bordures (risque de troncature) : {borders} image(s).")
    print(f"{line}\n")


# ---------------------------------------------------------------------------
# Visualisations
# ---------------------------------------------------------------------------
def save_plots(records: list[dict], dataset_dir: Path, plots_dir: Path) -> None:
    plots_dir.mkdir(parents=True, exist_ok=True)

    # 1) Grille d'exemples par catégorie (1 image par classe)
    by_cat: dict[str, list[dict]] = defaultdict(list)
    for r in records:
        by_cat[r["category"]].append(r)
    cats = sorted(by_cat)
    ncols = min(5, len(cats))
    nrows = int(np.ceil(len(cats) / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(3 * ncols, 3 * nrows))
    axes = np.array(axes).reshape(-1)
    for ax in axes:
        ax.axis("off")
    for ax, cat in zip(axes, cats):
        sample = by_cat[cat][0]
        img = cv2.imread(sample["path"], cv2.IMREAD_GRAYSCALE)
        ax.imshow(img, cmap="gray")
        ax.set_title(f"{cat}\n{img.shape[1]}x{img.shape[0]}", fontsize=8)
    fig.suptitle("Un exemple par catégorie")
    fig.tight_layout()
    fig.savefig(plots_dir / "dataset_grid.png", dpi=120)
    plt.close(fig)

    # 2) Distribution des dimensions (10 plus fréquentes + « autres »)
    fig, ax = plt.subplots(figsize=(7, 4))
    dims = Counter((r["width"], r["height"]) for r in records)
    top = dims.most_common(10)
    other_count = sum(dims.values()) - sum(c for _, c in top)
    labels = [f"{w}×{h}" for (w, h), _ in top]
    values = [c for _, c in top]
    if other_count > 0:
        labels.append("autres")
        values.append(other_count)
    colors = ["#4C72B0"] * len(top) + (["#B0B0B0"] if other_count > 0 else [])
    ax.bar(range(len(labels)), values, color=colors)
    ax.set_xticks(range(len(labels)))
    ax.set_xticklabels(labels, rotation=45, ha="right", fontsize=8)
    ax.set_ylabel("Nombre d'images")
    ax.set_title(f"Résolutions les plus fréquentes "
                 f"({len(dims)} résolutions distinctes au total)")
    fig.tight_layout()
    fig.savefig(plots_dir / "dimensions.png", dpi=120)
    plt.close(fig)

    # 3) Taux de premier plan par catégorie
    fig, ax = plt.subplots(figsize=(8, 4))
    data = [np.array([r["fg_ratio"] for r in by_cat[c]]) for c in cats]
    ax.boxplot(data, tick_labels=cats)
    ax.set_ylabel("Taux de premier plan")
    ax.set_title("Répartition du taux de premier plan par catégorie")
    plt.setp(ax.get_xticklabels(), rotation=45, ha="right")
    fig.tight_layout()
    fig.savefig(plots_dir / "foreground_ratio.png", dpi=120)
    plt.close(fig)

    # 4) Histogramme global des niveaux de gris (sur un échantillon)
    sample_paths = [r["path"] for r in records[:: max(1, len(records) // 30)]]
    intensities = []
    for p in sample_paths:
        g = cv2.imread(p, cv2.IMREAD_GRAYSCALE)
        intensities.append(g.ravel()[:: max(1, g.size // 5000)])
    intensities = np.concatenate(intensities) if intensities else np.array([])
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.hist(intensities, bins=64, range=(0, 255))
    ax.set_yscale("log")
    ax.set_xlabel("Intensité (0-255)")
    ax.set_ylabel("Fréquence (log)")
    ax.set_title("Histogramme global des intensités (échantillon)")
    fig.tight_layout()
    fig.savefig(plots_dir / "intensity_hist.png", dpi=120)
    plt.close(fig)

    print(f"[plots] Visualisations enregistrées dans : {plots_dir}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main() -> None:
    parser = argparse.ArgumentParser(description="Analyse exploratoire du dataset Formes")
    parser.add_argument("--dataset", default="Formes", help="Dossier du dataset")
    parser.add_argument("--results", default="results", help="Dossier de sortie")
    args = parser.parse_args()

    dataset_dir = Path(args.dataset).resolve()
    results_dir = Path(args.results).resolve()
    if not dataset_dir.is_dir():
        raise SystemExit(f"Dataset introuvable : {dataset_dir}")

    images = list_images(dataset_dir)
    if not images:
        raise SystemExit(f"Aucune image trouvée dans {dataset_dir}")

    records = [analyze_image(p) for p in images]

    # Écriture du CSV récapitulatif
    results_dir.mkdir(parents=True, exist_ok=True)
    csv_path = results_dir / "dataset_summary.csv"
    fieldnames = list(records[0].keys())
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(records)
    print(f"[csv] Résumé par image : {csv_path}  ({len(records)} lignes)")

    print_report(records, dataset_dir)
    save_plots(records, dataset_dir, results_dir / "plots")


if __name__ == "__main__":
    main()
