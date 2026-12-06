"""
preprocessing.py
================
Prétraitements des images du dataset ``Formes``.

Principes méthodologiques
-------------------------
Le but du CBIR est de comparer des **formes**. Tout prétraitement doit donc :

1.  produire un masque binaire propre (formes = 1, fond = 0) ;
2.  **ne pas déformer la géométrie** de la forme (pas d'étirement anisotrope,
    pas de flou qui arrondit les angles, pas de redimensionnement non
    uniforme) ;
3.  rester **reproductible** et identique pour l'image requête et les images
    indexées.

Étapes appliquées :

- conversion en niveaux de gris (si couleur) ;
- binarisation d'Otsu + **normalisation de polarité** (le fond est le plus
  souvent la classe majoritaire en bordure) ;
- suppression des petites composantes (bruit) pour le masque *dérivé* ;
- conservation de la composante principale (une seule forme par image) ;
- remplissage des trous (une forme pleine a un intérieur cohérent) ;
- recadrage sur la boîte englobante ;
- normalisation **isotrope** de l'échelle sur une image carrée (préserve le
  rapport d'aspect, donc la géométrie).

Ce module ne calcule AUCUN descripteur : il fournit seulement des masques et
des métadonnées réutilisables par ``shape_descriptors`` et
``skeleton_descriptors``.
"""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
from scipy import ndimage as ndi

# ---------------------------------------------------------------------------
# Constantes
# ---------------------------------------------------------------------------
BINARY_TOL = 5          # tolérance autour de 0/255 pour considérer un pixel saturé
MIN_OBJECT_AREA = 30    # aire minimale d'un objet (pixels) pour le conserver


# ---------------------------------------------------------------------------
# Lecture et binarisation
# ---------------------------------------------------------------------------
def load_gray(path: str | Path) -> np.ndarray:
    """Charge une image en niveaux de gris (uint8)."""
    img = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise RuntimeError(f"Impossible de lire : {path}")
    return img


def _border_value(gray: np.ndarray) -> int:
    """Valeur d'intensité dominante sur la bordure (estimation du fond)."""
    border = np.concatenate(
        [gray[0, :], gray[-1, :], gray[:, 0], gray[:, -1]]
    )
    return int(np.bincount(border).argmax())


def binarize(gray: np.ndarray) -> np.ndarray:
    """
    Binarise l'image et renvoie un masque booléen (True = forme).

    Méthode :
        - si l'image est déjà quasi binaire, on y applique un simple seuil
          médian entre 0 et 255 ;
        - sinon, on utilise le seuil d'Otsu (maximise la variance inter-classes).
        - la polarité est ensuite normalisée : la classe du **fond** est celle
          qui domine la bordure de l'image ; la forme est l'autre classe.

    Cette normalisation rend la méthode indépendante du fait que les formes
    soient dessinées en noir sur blanc ou en blanc sur noir.
    """
    bg = _border_value(gray)
    tol = BINARY_TOL

    if bg <= tol:
        # fond sombre -> forme claire
        mask = gray > 127
    elif bg >= 255 - tol:
        # fond clair -> forme sombre
        mask = gray < 127
    else:
        # image en niveaux de gris non binaire -> Otsu
        _, th = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        # th classe en 255 la classe "claire" ; on décide selon le fond
        bright_class = th > 0
        if bg >= 128:
            mask = ~bright_class      # fond clair -> forme = classe sombre
        else:
            mask = bright_class       # fond sombre -> forme = classe claire
    return mask.astype(bool)


# ---------------------------------------------------------------------------
# Nettoyage morphologique
# ---------------------------------------------------------------------------
def remove_small_objects(mask: np.ndarray, min_area: int = MIN_OBJECT_AREA) -> np.ndarray:
    """Supprime les composantes connexes dont l'aire < ``min_area`` (bruit)."""
    if mask.dtype != bool:
        mask = mask.astype(bool)
    n_labels, labels, stats, _ = cv2.connectedComponentsWithStats(
        mask.astype(np.uint8), connectivity=8
    )
    clean = np.zeros_like(mask)
    for lab in range(1, n_labels):
        if stats[lab, cv2.CC_STAT_AREA] >= min_area:
            clean |= labels == lab
    return clean


def keep_largest_component(mask: np.ndarray) -> np.ndarray:
    """
    Conserve uniquement la plus grande composante connexe.

    Justification : une "forme" unique par image ; les autres composantes sont
    soit du bruit, soit des artefacts. Si plusieurs objets sont légitimes, on
    pourra revenir à ``remove_small_objects`` seul.
    """
    n_labels, labels, stats, _ = cv2.connectedComponentsWithStats(
        mask.astype(np.uint8), connectivity=8
    )
    if n_labels <= 1:
        return mask.astype(bool)
    areas = stats[1:, cv2.CC_STAT_AREA]
    biggest = 1 + int(np.argmax(areas))
    return labels == biggest


def fill_holes(mask: np.ndarray) -> np.ndarray:
    """
    Remplit les trous internes du masque.

    Les trous internes perturbent le squelette (boucles parasites) et l'aire.
    Le remplissage via ``scipy.ndimage.binary_fill_holes`` remplit tout le fond
    non connexe à la bordure.
    """
    return ndi.binary_fill_holes(mask.astype(bool))


# ---------------------------------------------------------------------------
# Normalisation géométrique
# ---------------------------------------------------------------------------
def crop_to_content(mask: np.ndarray) -> tuple[np.ndarray, tuple[int, int, int, int]]:
    """Recadre le masque sur la boîte englobante de la forme."""
    ys, xs = np.where(mask)
    if ys.size == 0:
        return mask, (0, 0, 0, 0)
    y0, y1 = int(ys.min()), int(ys.max())
    x0, x1 = int(xs.min()), int(xs.max())
    cropped = mask[y0 : y1 + 1, x0 : x1 + 1]
    return cropped, (x0, y0, x1 - x0 + 1, y1 - y0 + 1)


def pad_square(mask: np.ndarray, pad_ratio: float = 0.05) -> np.ndarray:
    """
    Complète le masque avec du fond jusqu'à obtenir une image carrée.

    Objectif : pouvoir redimensionner de façon **isotrope** sans déformer la
    forme. La forme est centrée dans le carré.
    """
    h, w = mask.shape
    side = max(h, w)
    pad = int(round(side * pad_ratio))
    side += 2 * pad
    canvas = np.zeros((side, side), dtype=bool)
    y0 = (side - h) // 2
    x0 = (side - w) // 2
    canvas[y0 : y0 + h, x0 : x0 + w] = mask
    return canvas


def align_by_pca(
    mask: np.ndarray, min_elongation: float = 1.05
) -> tuple[np.ndarray, float, str]:
    """
    Aligne le masque selon ses axes principaux (ACP des seconds moments).

    Principe mathématique
    --------------------
    Soient (x_i, y_i) les coordonnées des pixels de la forme. La matrice de
    covariance 2x2

        C = [[ mu20', mu11' ],
             [ mu11', mu02' ]]   (moments centrés, normalisés par N)

    possède deux valeurs propres lambda1 >= lambda2 et deux vecteurs propres
    orthogonaux e1, e2 : ce sont les **axes principaux** de la forme ; e1 est
    la direction de plus grande dispersion. On fait tourner l'image de -theta
    (theta = orientation de e1) pour amener e1 sur l'axe horizontal.

    Pourquoi ? Les descripteurs de boîte englobante (rapport d'aspect,
    rectangularité) et certains descripteurs de squelette ne sont pas
    invariants à la rotation alors que le dataset contient des formes
    tournées (ex. `bat-16` / `bat-17` = 90°). L'alignement préalable rend la
    comparaison cohérente sans recourir à une invariance impossible.

    Limites
    ------
    - Un axe principal est défini **à 180° près** : on lève l'ambiguïté avec
      le signe du moment d'ordre 3 (asymétrie) projeté sur e1. Aucun de nos
      descripteurs n'étant sensible à une rotation de 180°, l'ambiguïté
      résiduelle est bénigne.
    - Pour une forme quasi isotrope (lambda1 ~ lambda2), l'angle est instable :
      on ne tourne pas (`status = "isotropic"`).

    Retour : (masque aligné recadré, angle appliqué en degrés, statut)
    """
    ys, xs = np.where(mask)
    if ys.size < 3:
        return mask, 0.0, "degenerate"

    x = xs.astype(np.float64) - xs.mean()
    y = ys.astype(np.float64) - ys.mean()
    cov = np.cov(np.vstack([x, y]))
    evals, evecs = np.linalg.eigh(cov)          # ordre croissant
    lam2, lam1 = float(evals[0]), float(evals[1])
    if lam1 <= 0:
        return mask, 0.0, "degenerate"
    if lam1 / max(lam2, 1e-12) < min_elongation:
        return mask, 0.0, "isotropic"

    vx, vy = evecs[:, 1]                        # vecteur propre principal
    angle = np.degrees(np.arctan2(vy, vx))

    # --- levée de l'ambiguïté 180° via l'asymétrie (moment d'ordre 3) ------
    proj = x * vx + y * vy
    m2 = float(np.mean(proj ** 2))
    if m2 > 0:
        skew = float(np.mean(proj ** 3)) / (m2 ** 1.5)
        if skew < 0:
            angle += 180.0

    # --- rotation sur un canevas agrandi (aucune perte de pixels) ---------
    h, w = mask.shape
    diag = int(np.ceil(np.hypot(h, w))) + 2
    canvas = np.zeros((diag, diag), dtype=np.uint8)
    oy, ox = (diag - h) // 2, (diag - w) // 2
    canvas[oy : oy + h, ox : ox + w] = mask.astype(np.uint8)

    rot_mat = cv2.getRotationMatrix2D((diag / 2.0 - 0.5, diag / 2.0 - 0.5),
                                      angle, 1.0)
    rotated = cv2.warpAffine(
        canvas, rot_mat, (diag, diag),
        flags=cv2.INTER_NEAREST, borderValue=0,
    ).astype(bool)

    rotated, _ = crop_to_content(rotated)
    # l'angle appliqué est -angle (on ramène e1 sur l'axe horizontal)
    return rotated, float(-angle % 360.0), "ok"


def resize_mask(mask: np.ndarray, size: int | tuple[int, int]) -> np.ndarray:
    """
    Redimensionne un masque booléen vers ``size`` (interpolation au plus proche
    voisin pour préserver le caractère binaire).

    Le masque doit être carré si ``size`` est un entier, afin de garantir un
    redimensionnement isotrope.
    """
    if isinstance(size, int):
        size = (size, size)
    h, w = mask.shape
    if (w, h) == (size[0], size[1]):
        return mask
    resized = cv2.resize(
        mask.astype(np.uint8), size, interpolation=cv2.INTER_NEAREST
    )
    return resized.astype(bool)


# ---------------------------------------------------------------------------
# Pipeline complet
# ---------------------------------------------------------------------------
def preprocess(
    path: str | Path,
    normalize_size: int | None = None,
    keep_largest: bool = False,
    fill: bool = True,
    align: bool = False,
) -> dict:
    """
    Pipeline de prétraitement complet pour une image.

    Paramètres
    ----------
    path : chemin de l'image.
    normalize_size : taille du côté (carré) pour la normalisation d'échelle.
        ``None`` = pas de normalisation (la taille naturelle est conservée).
        Attention : les descripteurs de forme doivent être normalisés pour
        ne pas dépendre de l'échelle.
    keep_largest : si True, ne conserve que la plus grande composante.
    fill : si True, remplit les trous.

    Retour
    ------
    dict avec :
        ``gray``  : image en niveaux de gris (np.uint8) ;
        ``mask``  : masque binaire finale (bool), éventuellement tourné (ACP)
                    et redimensionné ;
        ``mask_native`` : masque recadré mais **non tourné** — utilisé pour le
                    squelette, afin de ne pas introduire d'artefacts
                    d'interpolation de rotation ;
        ``mask_raw`` : masque binaire avant recadrage/normalisation ;
        ``bbox``  : (x, y, w, h) de la forme dans l'image d'origine ;
        ``scale`` : facteur d'échelle appliqué (1.0 si aucun) ;
        ``align_angle`` / ``align_status`` : résultat de l'alignement ACP.
    """
    gray = load_gray(path)
    mask = binarize(gray)
    mask = remove_small_objects(mask)
    if keep_largest:
        mask = keep_largest_component(mask)
    if fill:
        mask = fill_holes(mask)

    cropped, bbox = crop_to_content(mask)
    cropped_native = cropped          # orientation d'origine (pour le squelette)
    angle, align_status = 0.0, "disabled"
    if align:
        cropped, angle, align_status = align_by_pca(cropped)

    scale = 1.0
    if normalize_size is not None:
        before = cropped.shape
        square = pad_square(cropped, pad_ratio=0.05)
        cropped = resize_mask(square, normalize_size)
        scale = normalize_size / max(before)

    return {
        "gray": gray,
        "mask": cropped,
        "mask_native": cropped_native,
        "mask_raw": mask,
        "bbox": bbox,
        "scale": scale,
        "align_angle": angle,
        "align_status": align_status,
    }


def save_examples(paths: list[str | Path], out_path: str | Path, normalize_size: int = 256) -> None:
    """Sauvegarde une figure montrant original / masque pour quelques images."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    n = len(paths)
    fig, axes = plt.subplots(n, 3, figsize=(9, 3 * n))
    if n == 1:
        axes = np.array([axes])
    for i, p in enumerate(paths):
        res = preprocess(p, normalize_size=normalize_size, keep_largest=True)
        axes[i, 0].imshow(res["gray"], cmap="gray")
        axes[i, 0].set_title(f"Original\n{Path(p).name}", fontsize=8)
        axes[i, 1].imshow(res["mask_raw"], cmap="gray")
        axes[i, 1].set_title("Masque nettoyé", fontsize=8)
        axes[i, 2].imshow(res["mask"], cmap="gray")
        axes[i, 2].set_title(f"Normalisé {normalize_size}x{normalize_size}", fontsize=8)
        for ax in axes[i]:
            ax.axis("off")
    fig.tight_layout()
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=120)
    plt.close(fig)
    print(f"[preprocessing] Exemples enregistrés : {out_path}")


if __name__ == "__main__":
    import argparse
    import glob

    parser = argparse.ArgumentParser(description="Exemples de prétraitement")
    parser.add_argument("--dataset", default="Formes")
    parser.add_argument("--results", default="results")
    parser.add_argument("--size", type=int, default=256)
    args = parser.parse_args()

    files = sorted(glob.glob(f"{args.dataset}/*"))
    if not files:
        raise SystemExit("Aucune image trouvée.")
    # un exemple par catégorie (préfixe)
    seen, picks = set(), []
    for f in files:
        stem = Path(f).stem
        cat = stem.rsplit("-", 1)[0]
        if cat not in seen:
            seen.add(cat)
            picks.append(f)
    save_examples(picks, Path(args.results) / "plots" / "preprocessing_examples.png",
                  normalize_size=args.size)
