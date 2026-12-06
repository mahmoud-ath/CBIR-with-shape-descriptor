"""
shape_descriptors.py
====================
Descripteurs de **forme et de contour** (vecteur A).

Chaque descripteur est implémenté dans une fonction indépendante, documentée
avec :

    - son principe,
    - sa formule,
    - les bibliothèques utilisées,
    - son intérêt pour la reconnaissance de formes,
    - ses limites / problèmes de stabilité.

Toutes les fonctions prennent en entrée un masque booléen (True = forme) déjà
prétraité (recadré, trous remplis, éventuellement aligné par ACP).

Convention de notation
----------------------
    A      : aire (nombre de pixels de la forme)
    P      : périmètre estimé (formule de Crofton, scikit-image)
    D      : diamètre de la forme = 2 * max(transformée de distance)
    W, H   : largeur / hauteur de la boîte englobante
    A_hull : aire de l'enveloppe convexe
    P_hull : périmètre de l'enveloppe convexe
"""

from __future__ import annotations

import cv2
import numpy as np
from scipy import ndimage as ndi
from skimage import measure

# ---------------------------------------------------------------------------
# Tableau de métadonnées (réutilisé par le rapport LaTeX)
# ---------------------------------------------------------------------------
DESCRIPTORS = {
    "area_norm": {
        "latex": r"\tilde{A} = A / D^{2}",
        "intitule": "Aire normalisée",
        "principe": "Nombre de pixels de la forme, rapporté au carré du diamètre.",
        "interet": "Mesure la 'masse' de la forme indépendamment de l'échelle.",
        "limite": "Sensible à la troncature (forme coupée par le cadre) et au "
                  "seuil de binarisation.",
    },
    "perimeter_norm": {
        "latex": r"\tilde{P} = P / D",
        "intitule": "Périmètre normalisé",
        "principe": "Longueur du contour rapportée au diamètre.",
        "interet": "Quantifie la complexité du contour (formes découpées vs lisses).",
        "limite": "Très sensible au bruit de contour : 1 pixel de 'dent' ajoute "
                  "plusieurs unités de périmètre.",
    },
    "circularity": {
        "latex": r"C = \frac{4\pi A}{P^{2}}",
        "intitule": "Circularité (compacité)",
        "principe": "Rapport entre l'aire du disque équivalent et le carré du périmètre.",
        "interet": "Vaut 1 pour un disque parfait, < 1 sinon : discrimine les "
                   "formes rondes (apple, bell) des formes allongées (bird, bat).",
        "limite": "Dépend fortement de l'estimateur de périmètre et de la "
                  "résolution ; pénalise les contours irréguliers.",
    },
    "convexity": {
        "latex": r"\mathrm{Conv} = P_{hull} / P",
        "intitule": "Convexité",
        "principe": "Rapport du périmètre de l'enveloppe convexe au périmètre réel.",
        "interet": "Détecte les concavités (ailes de chauve-souris, pattes, "
                   "branches) : proche de 1 pour une forme convexe.",
        "limite": "Baisse dès qu'il y a du bruit de contour ; peu discriminant "
                  "pour les formes lisses.",
    },
    "solidity": {
        "latex": r"S = A / A_{hull}",
        "intitule": "Solidité",
        "principe": "Proportion de l'enveloppe convexe réellement occupée.",
        "interet": "Robuste et peu coûteux ; mesure la 'pleineur' de la forme.",
        "limite": "Peu sensible aux détails fins ; instable si la forme est "
                  "fragmentée.",
    },
    "eccentricity": {
        "latex": r"e = \sqrt{1 - \lambda_{2}/\lambda_{1}}",
        "intitule": "Excentricité",
        "principe": "Élongation déduite des valeurs propres des seconds moments.",
        "interet": "0 pour une forme isotrope, → 1 pour une forme filiforme.",
        "limite": "Très proche de 1 pour toutes les formes allongées : faible "
                  "pouvoir discriminant entre elles.",
    },
    "aspect_log": {
        "latex": r"\rho = \ln(W/H)",
        "intitule": "Rapport d'aspect (log)",
        "principe": "Logarithme du rapport largeur/hauteur de la boîte englobante.",
        "interet": "Symétrique (ρ et −ρ ont même magnitude) ; distingue les formes "
                   "hautes et larges.",
        "limite": "NON invariant à la rotation : nécessite l'alignement ACP ; "
                  "ambigu à 180°.",
    },
    "rectangularity": {
        "latex": r"R = A / (W\,H)",
        "intitule": "Rectangularité (extent)",
        "principe": "Taux de remplissage de la boîte englobante.",
        "interet": "Vaut 1 pour un rectangle plein ; caractérise l'occupation.",
        "limite": "NON invariant à la rotation (d'où l'alignement ACP) ; "
                  "sensible aux pixels isolés qui agrandissent la boîte.",
    },
    "hu": {
        "latex": r"\phi_{1..7}\;(\text{moments de Hu}),\ \hat{\phi}_{i} = "
                  r"\mathrm{sgn}(\phi_i)\,\log_{10}(|\phi_i| + 10^{-30})",
        "intitule": "Moments de Hu (7)",
        "principe": "Combinaisons polynomiales des moments centrés normalisés, "
                    "invariantes à la translation, l'échelle et la rotation.",
        "interet": "Descripteur global compact et théoriquement invariant : "
                   "référence classique du CBIR de formes.",
        "limite": "Les invariants d'ordre élevé sont très instables (bruit, "
                  "pixelisation) ; φ7 change de signe sous réflexion ; "
                  "non injectifs (formes différentes peuvent partager "
                  "les mêmes moments).",
    },
}


# ---------------------------------------------------------------------------
# Mesures élémentaires
# ---------------------------------------------------------------------------
def area(mask: np.ndarray) -> float:
    """Aire A : nombre de pixels de la forme."""
    return float(np.count_nonzero(mask))


def perimeter(mask: np.ndarray) -> float:
    """
    Périmètre P par la **formule de Crofton** (``skimage.measure.perimeter``).

    Crofton estime la longueur du contour comme la moyenne des nombres de
    changements de direction dans 4 directions, ce qui réduit le biais
    d'anisotropie du simple comptage de marches de contour.

    Limite : légèrement biaisé vers le bas pour les contours très crénelés.
    """
    return float(measure.perimeter(mask.astype(bool), neighborhood=4))


def shape_diameter(mask: np.ndarray) -> float:
    """
    Diamètre D = 2 * max(distance euclidienne au fond).

    Il s'agit du diamètre du plus grand disque inscrit multiplié par 2 : une
    mesure d'échelle intrinsèque à la forme, indépendante de la résolution.
    Sert de normalisation aux descripteurs métriques.
    """
    if not mask.any():
        return 1.0
    edt = ndi.distance_transform_edt(mask)
    return float(2.0 * edt.max())


def bounding_box(mask: np.ndarray) -> tuple[int, int]:
    """Largeur et hauteur (W, H) de la boîte englobante de la forme."""
    ys, xs = np.where(mask)
    if ys.size == 0:
        return 0, 0
    return int(xs.max() - xs.min() + 1), int(ys.max() - ys.min() + 1)


# ---------------------------------------------------------------------------
# Descripteurs individuels
# ---------------------------------------------------------------------------
def circularity(a: float, p: float) -> float:
    """
    Circularité C = 4*pi*A / P^2.

    C = 1 pour un disque ; C < 1 sinon (l'inégalité isopérimétrique garantit
    C <= pi^2/... en pratique C <= 1 avec un périmètre exact).
    """
    if p <= 0:
        return 0.0
    return float(4.0 * np.pi * a / (p * p))


def convexity(mask: np.ndarray, p: float | None = None) -> float:
    """
    Convexité = P_hull / P.

    P_hull est le périmètre de l'enveloppe convexe (même estimateur Crofton).
    Valeur dans ]0, 1] : 1 = forme convexe.
    """
    hull = convex_hull_mask(mask)
    p_hull = perimeter(hull)
    if p is None:
        p = perimeter(mask)
    if p <= 0:
        return 0.0
    return float(min(1.0, p_hull / p))


def convex_hull_mask(mask: np.ndarray) -> np.ndarray:
    """Remplit l'enveloppe convexe de la forme (masque booléen)."""
    contours, _ = cv2.findContours(
        mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE
    )
    hull_mask = np.zeros(mask.shape, dtype=np.uint8)
    if not contours:
        return hull_mask.astype(bool)
    all_pts = np.vstack(contours)
    hull = cv2.convexHull(all_pts)
    cv2.fillPoly(hull_mask, [hull], 1)
    return hull_mask.astype(bool)


def solidity(mask: np.ndarray) -> float:
    """
    Solidité S = A / A_hull.

    A_hull = aire de l'enveloppe convexe. S = 1 pour une forme convexe.
    """
    a = area(mask)
    hull = convex_hull_mask(mask)
    a_hull = area(hull)
    if a_hull <= 0:
        return 0.0
    return float(a / a_hull)


def eccentricity(mask: np.ndarray) -> float:
    """
    Excentricité e = sqrt(1 - lambda2/lambda1).

    lambda1 >= lambda2 sont les valeurs propres de la matrice de covariance des
    coordonnées des pixels (second moments centrés). e = 0 : forme isotrope ;
    e -> 1 : forme allongée.
    """
    ys, xs = np.where(mask)
    if ys.size < 3:
        return 0.0
    x = xs.astype(np.float64) - xs.mean()
    y = ys.astype(np.float64) - ys.mean()
    mu20 = float(np.mean(x * x))
    mu02 = float(np.mean(y * y))
    mu11 = float(np.mean(x * y))
    evals = np.linalg.eigvalsh(np.array([[mu20, mu11], [mu11, mu02]]))
    lam2, lam1 = float(evals[0]), float(evals[1])
    if lam1 <= 0:
        return 0.0
    return float(np.sqrt(max(0.0, 1.0 - lam2 / lam1)))


def aspect_ratio_log(mask: np.ndarray) -> float:
    """
    Rapport d'aspect logarithmique rho = ln(W/H).

    Le logarithme rend la mesure symétrique : une forme 2x plus large que haute
    vaut +ln2, une forme 2x plus haute que large vaut -ln2.

    Attention : cette mesure n'est PAS invariante à la rotation ; elle suppose
    un masque aligné par ACP.
    """
    w, h = bounding_box(mask)
    if w <= 0 or h <= 0:
        return 0.0
    return float(np.log(w / h))


def rectangularity(mask: np.ndarray) -> float:
    """
    Rectangularité R = A / (W*H).

    Taux de remplissage de la boîte englobante. R = 1 pour un rectangle plein.
    NON invariant à la rotation -> masque aligné par ACP requis.
    """
    w, h = bounding_box(mask)
    if w <= 0 or h <= 0:
        return 0.0
    return float(area(mask) / (w * h))


def hu_moments(mask: np.ndarray) -> np.ndarray:
    """
    Les 7 moments de Hu, transformés en log-signe.

    Les moments de Hu sont construits à partir des moments centrés normalisés
    eta_pq = mu_pq / mu_00^(1 + (p+q)/2) ; ils sont invariants à la
    translation, à l'échelle et à la rotation.

    Transformation : phi_hat = sgn(phi) * log10(|phi| + 1e-30).
    Raison : les valeurs brutes s'étalent sur des ordres de grandeur très
    différents (phi1 ~ 1e-1, phi7 ~ 1e-20) ; le logarithme équilibre leur
    contribution dans une distance euclidienne, et la conservation du signe
    garde l'information d'orientation (utile car phi7 change de signe sous
    réflexion).

    Retour : vecteur de 7 valeurs.
    """
    m = cv2.moments(mask.astype(np.uint8), binaryImage=True)
    hu = cv2.HuMoments(m).flatten()
    return np.sign(hu) * np.log10(np.abs(hu) + 1e-30)


# ---------------------------------------------------------------------------
# Extraction complète du vecteur A
# ---------------------------------------------------------------------------
SHAPE_FEATURE_NAMES = [
    "area_norm",
    "perimeter_norm",
    "circularity",
    "convexity",
    "solidity",
    "eccentricity",
    "aspect_log",
    "rectangularity",
    "hu1", "hu2", "hu3", "hu4", "hu5", "hu6", "hu7",
]


def extract_shape_features(mask: np.ndarray) -> dict:
    """
    Calcule le vecteur A (forme + contour) : 15 dimensions.

    Le masque doit être prétraité et aligné (ACP) pour que ``aspect_log`` et
    ``rectangularity`` aient un sens rotationnel cohérent.
    """
    if mask.dtype != bool:
        mask = mask.astype(bool)
    if not mask.any():
        return {name: 0.0 for name in SHAPE_FEATURE_NAMES}

    a = area(mask)
    p = perimeter(mask)
    d = shape_diameter(mask)

    feats = {
        "area_norm": a / (d * d),
        "perimeter_norm": p / d,
        "circularity": circularity(a, p),
        "convexity": convexity(mask, p),
        "solidity": solidity(mask),
        "eccentricity": eccentricity(mask),
        "aspect_log": aspect_ratio_log(mask),
        "rectangularity": rectangularity(mask),
    }
    hu = hu_moments(mask)
    for i, v in enumerate(hu, start=1):
        feats[f"hu{i}"] = float(v)
    return {k: float(feats[k]) for k in SHAPE_FEATURE_NAMES}


if __name__ == "__main__":
    import argparse
    import glob
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).parent))
    from preprocessing import preprocess  # noqa: E402

    parser = argparse.ArgumentParser(description="Aperçu des descripteurs de forme")
    parser.add_argument("--dataset", default="Formes")
    parser.add_argument("--examples", default="apple-1,bat-1,bell-1,bird-1,camel-10,"
                                             "children-1,chopper-1,carriage-1,classic-1")
    args = parser.parse_args()

    names = [n.strip() for n in args.examples.split(",") if n.strip()]
    files = []
    for n in names:
        found = glob.glob(f"{args.dataset}/{n}*.jpg")
        if found:
            files.append(sorted(found)[0])

    print(f"{'fichier':<18}" + "".join(f"{k:>13}" for k in
          ["area_n", "perim_n", "circ", "convex", "solid", "eccent", "aspect", "rect"]))
    for f in files:
        r = preprocess(f, align=True)
        v = extract_shape_features(r["mask"])
        print(f"{Path(f).stem:<18}" + "".join(
            f"{v[k]:>13.4f}" for k in
            ["area_norm", "perimeter_norm", "circularity", "convexity",
             "solidity", "eccentricity", "aspect_log", "rectangularity"]))
    print("\nMoments de Hu (log-signe) :")
    for f in files:
        r = preprocess(f, align=True)
        v = extract_shape_features(r["mask"])
        print(f"  {Path(f).stem:<16}" + " ".join(f"{v[f'hu{i}']:>9.3f}" for i in range(1, 8)))
