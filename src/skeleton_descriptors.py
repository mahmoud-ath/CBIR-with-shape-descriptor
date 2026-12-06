"""
skeleton_descriptors.py
=======================
Descripteurs de **squelette** (vecteur B).

Rappels théoriques
------------------
Le squelette (axe médian / *medial axis*) d'une forme F est l'ensemble des
points ayant au moins deux plus proches voisins sur le bord. On l'obtient ici
par amincissement topologique (``skimage.morphology.skeletonize``), qui
préserve la topologie (nombre de composantes, nombre de trous) tout en
réduisant la forme à une structure d'épaisseur 1 pixel.

Le squelette est ensuite modélisé comme un **graphe** :

    - nœuds   : pixels de degré 1 (extrémités) ou >= 3 (branchements) ;
    - arêtes  : chemins de pixels de degré 2 (branches).

Règle imposée par le cahier des charges
---------------------------------------
Les pixels de branchement se présentent en **amas** de plusieurs pixels
adjacents. Les compter pixel par pixel surestimerait le nombre de nœuds du
graphe. On regroupe donc spatialement les pixels de branchement par
**dilatation puis étiquetage des composantes connexes** : chaque amas devient
un unique nœud logique.

Prétraitements internes
-----------------------
    - **lissage de contour à échelle relative** : le contour binaire est
      bruité (JPEG, crénelage). Un squelette calculé directement sur ce
      contour produit des dizaines de micro-branches parasites. On applique
      donc un flou gaussien d'écart-type sigma = max(0.8 ; 0.012 * D) suivi
      d'un seuil à 0.5. Comme sigma est proportionnel au diamètre D, le
      **niveau de détail relatif est constant quelle que soit la résolution**
      de l'image : c'est ce qui rend le vecteur B comparable entre une image
      de 87x70 et une image de 851x819.
    - **élagage des éperons** : un pixel de bruit crée une micro-branche
      terminée par une fausse extrémité. On retire itérativement toute
      branche reliant une extrémité à un branchement si sa longueur est
      inférieure à ``min_spur`` (proportionnel au diamètre D).
    - longueurs mesurées en distance euclidienne (1 pour un pas orthogonal,
      sqrt(2) pour un pas diagonal) puis **normalisées par le diamètre D** de
      la forme, ce qui rend les descripteurs invariants à l'échelle.
"""

from __future__ import annotations

from collections import defaultdict

import numpy as np
from scipy import ndimage as ndi
from scipy.ndimage import gaussian_filter
from skimage.morphology import skeletonize

SQRT2 = float(np.sqrt(2.0))
NEIGH8 = [(-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1)]

# ---------------------------------------------------------------------------
# Métadonnées (réutilisées dans le rapport)
# ---------------------------------------------------------------------------
DESCRIPTORS = {
    "skel_len_over_diam": {
        "latex": r"\Lambda = L_{sk} / D",
        "intitule": "Longueur du squelette / diamètre",
        "principe": "Longueur totale du graphe de squelette rapportée au diamètre "
                    "de la forme (2 × plus grand disque inscrit).",
        "interet": "Mesure la 'linéarité' de la forme : élevée pour une forme "
                   "filandreuse, faible pour une forme massive.",
        "limite": "Dépend de la qualité de l'amincissement et du bruit de contour ; "
                  "sous-estimée si les éperons sont élagués.",
    },
    "n_endpoints": {
        "latex": r"N_{ep}",
        "intitule": "Nombre de points terminaux",
        "principe": "Nombre de nœuds de degré 1 du graphe de squelette.",
        "interet": "Compte les 'extrémités' (pattes, ailes, antennes) : "
                   "discriminant fort (oiseau 4 pattes vs pomme 1 pédoncule).",
        "limite": "Très sensible aux éperons parasites : dépend crucialement de "
                  "l'élagage et de la résolution.",
    },
    "n_junctions": {
        "latex": r"N_{br}",
        "intitule": "Nombre de points de branchement",
        "principe": "Nombre d'amas spatiaux de pixels de degré >= 3.",
        "interet": "Mesure la complexité topologique (nombre de 'carrefours').",
        "limite": "Instable si deux branchements sont proches (fusion ou "
                  "fractionnement selon le rayon de regroupement).",
    },
    "n_branches": {
        "latex": r"N_{b}",
        "intitule": "Nombre de branches",
        "principe": "Nombre de segments de degré 2 séparés par les branchements.",
        "interet": "Nombre d'arêtes du graphe de squelette : structure de la forme.",
        "limite": "Lié au nombre de branchements ; redondant si N_br est déjà "
                  "utilisé (corrélation forte).",
    },
    "mean_branch_over_diam": {
        "latex": r"\bar{\ell} / D",
        "intitule": "Longueur moyenne des branches",
        "principe": "Moyenne des longueurs de branches, normalisée par le diamètre.",
        "interet": "Distingue un squelette à branches longues (forme allongée) "
                   "d'un squelette à branches courtes (forme compacte).",
        "limite": "Peu stable quand le nombre de branches est petit.",
    },
    "max_branch_over_diam": {
        "latex": r"\ell_{max} / D",
        "intitule": "Longueur maximale des branches",
        "principe": "Longueur de la plus longue branche, normalisée par D.",
        "interet": "Robuste (dépend peu des micro-branches) : mesure l'axe "
                   "principal de la forme.",
        "limite": "Ignore le reste de la structure : peu discriminant à lui seul.",
    },
    "skel_density": {
        "latex": r"\delta_{sk} = L_{sk} / A",
        "intitule": "Densité de squelette",
        "principe": "Longueur de squelette par unité d'aire.",
        "interet": "Invariant à l'échelle ; mesure l'aspect 'ramifié' ou "
                   "'étalé' indépendamment de la taille occupée.",
        "limite": "Influencée par la résolution relative de l'objet dans l'image.",
    },
    "branch_len_cv": {
        "latex": r"\mathrm{CV} = \sigma_{\ell} / \bar{\ell}",
        "intitule": "Coefficient de variation des branches",
        "principe": "Écart-type des longueurs de branches divisé par leur moyenne.",
        "interet": "Décrit l'hétérogénéité de la structure : un squelette "
                   "régulier (faible CV) vs hiérarchique (fort CV).",
        "limite": "Indéfini avec moins de 2 branches ; sensible aux branches "
                  "courtes parasites.",
    },
}

SKEL_FEATURE_NAMES = [
    "skel_len_over_diam",
    "n_endpoints",
    "n_junctions",
    "n_branches",
    "mean_branch_over_diam",
    "max_branch_over_diam",
    "skel_density",
    "branch_len_cv",
]


# ---------------------------------------------------------------------------
# Utilitaires de graphe de pixels
# ---------------------------------------------------------------------------
def _degree_map(skel: np.ndarray) -> np.ndarray:
    """Degré 8-connexe de chaque pixel du squelette (0 hors squelette)."""
    kernel = np.ones((3, 3), dtype=np.uint8)
    kernel[1, 1] = 0
    deg = ndi.convolve(skel.astype(np.uint8), kernel, mode="constant", cval=0)
    return np.where(skel, deg, 0).astype(np.int32)


def _label_points(points: np.ndarray, radius: int) -> tuple[np.ndarray, int]:
    """
    Regroupe des pixels (booléens) en ``n`` amas par dilatation de rayon
    ``radius`` puis étiquetage 8-connexe.

    C'est la brique qui permet de **regrouper spatialement** les points de
    branchement (et les extrémités multiples) en un seul nœud logique.
    """
    if not points.any():
        return np.zeros(points.shape, dtype=np.int32), 0
    struct = ndi.generate_binary_structure(2, 2)
    grown = ndi.binary_dilation(points, structure=struct, iterations=max(1, radius))
    labels, n = ndi.label(grown, structure=struct)
    # ne conserve que les étiquettes réellement associées à un point d'origine
    keep = np.unique(labels[points])
    keep = keep[keep > 0]
    out = np.zeros_like(labels)
    for new_id, old in enumerate(keep, start=1):
        out[labels == old] = new_id
    return out, len(keep)


def _chain_length(points_coords: list[tuple[int, int]]) -> float:
    """
    Longueur euclidienne d'un segment de squelette (chemin simple ou cycle).

    ``points_coords`` : liste de coordonnées (ligne, colonne) formant un
    chemin (degré <= 2). On marche de proche en proche en accumulant 1 pour un
    pas orthogonal et sqrt(2) pour un pas diagonal.
    """
    if len(points_coords) <= 1:
        return 0.0
    pts = set(points_coords)
    adj = {}
    for (r, c) in pts:
        neigh = []
        for dr, dc in NEIGH8:
            if (r + dr, c + dc) in pts:
                neigh.append((r + dr, c + dc))
        adj[(r, c)] = neigh

    endpoints = [p for p in pts if len(adj[p]) == 1]
    start = endpoints[0] if endpoints else next(iter(pts))

    total = 0.0
    visited = {start}
    prev, cur = None, start
    while True:
        candidates = [q for q in adj[cur] if q != prev and q not in visited]
        if not candidates:
            # fermeture éventuelle d'un cycle
            if prev is not None and start in adj[cur] and len(visited) > 2:
                total += SQRT2 if (
                    abs(cur[0] - start[0]) == 1 and abs(cur[1] - start[1]) == 1
                ) else 1.0
            break
        nxt = min(candidates)
        total += SQRT2 if (
            abs(cur[0] - nxt[0]) == 1 and abs(cur[1] - nxt[1]) == 1
        ) else 1.0
        visited.add(nxt)
        prev, cur = cur, nxt
    return float(total)


def _segments(skel: np.ndarray, junction_mask: np.ndarray) -> list[list[tuple[int, int]]]:
    """
    Extrait les branches : composantes connexes de ``skel`` privé des amas de
    branchement. Chaque composante est un chemin simple (degré <= 2).
    """
    rest = skel & ~junction_mask
    labels, n = ndi.label(rest, structure=ndi.generate_binary_structure(2, 2))
    segs = []
    for lab in range(1, n + 1):
        coords = np.argwhere(labels == lab)
        if coords.size == 0:
            continue
        segs.append([(int(r), int(c)) for r, c in coords])
    return segs


# ---------------------------------------------------------------------------
# Analyse complète du squelette
# ---------------------------------------------------------------------------
def smooth_for_skeleton(mask: np.ndarray, smooth_frac: float = 0.012,
                        min_sigma: float = 0.8) -> np.ndarray:
    """
    Lisse le contour binaire avec un gaussien d'écart-type proportionnel à D.

    But : supprimer les oscillations haute fréquence du contour (JPEG,
    crénelage) qui génèrent des dizaines d'éperons dans le squelette, SANS
    changer la structure de la forme. L'échelle du lissage étant relative au
    diamètre, le niveau de détail est le même à toute résolution.

    Le seuillage à 0.5 conserve le caractère binaire et ne crée ni trou ni
    composante nouvelle (contrairement à une ouverture morphologique, qui peut
    réintroduire des angles vifs).
    """
    from shape_descriptors import shape_diameter  # import tardif (évite un cycle)

    d = shape_diameter(mask)
    sigma = max(min_sigma, smooth_frac * d)
    blurred = gaussian_filter(mask.astype(np.float32), sigma=sigma)
    smoothed = blurred > 0.5
    # sécurité : si le lissage a vidé la forme, on garde l'original
    return smoothed if smoothed.any() else mask.astype(bool)


def analyze_skeleton(
    mask: np.ndarray,
    min_spur_frac: float = 0.03,
    spur_factor: float = 1.5,
    junction_frac: float = 0.02,
    max_junction_radius: int = 6,
    max_prune_iter: int = 6,
    smooth_frac: float = 0.012,
) -> dict:
    """
    Construit le graphe de squelette et renvoie toutes les mesures brutes.

    Paramètres
    ----------
    mask : masque booléen de la forme.
    min_spur_frac : garde-fou absolu d'élagage, en fraction de la plus grande
        dimension de la forme. Il évite d'élaguer les très petites formes où
        le rayon local est négligeable.
    spur_factor : seuil principal d'élagage. Une branche terminale de longueur
        L attachée à un point de rayon inscrit r_local est un **éperon** si
        L < spur_factor * r_local. Un éperon de coin de la discrétisation ne
        dépasse pas le disque inscrit à son attache : ce critère géométrique
        est indépendant de la résolution, contrairement à un simple seuil de
        longueur. Valeur 1.5 : marge de sécurité empirique.
    junction_frac : rayon de regroupement des pixels de branchement, en
        fraction de D.
    max_junction_radius : garde-fou en pixels.
    max_prune_iter : nombre maximal d'itérations d'élagage.
    smooth_frac : écart-type du lissage gaussien, en fraction de D.

    Retour : dict contenant ``skel`` (masque), ``lengths``, ``n_endpoints``,
    ``n_junctions``, ``n_branches``, ``junction_labels``, ``diameter``.
    """
    from shape_descriptors import shape_diameter  # import tardif (évite un cycle)

    if mask.dtype != bool:
        mask = mask.astype(bool)
    mask = smooth_for_skeleton(mask, smooth_frac=smooth_frac)
    skel = skeletonize(mask)
    if not skel.any():
        return {
            "skel": skel,
            "lengths": np.array([]),
            "n_endpoints": 0,
            "n_junctions": 0,
            "n_branches": 0,
            "total_length": 0.0,
            "diameter": 1.0,
        }

    d = shape_diameter(mask)
    # garde-fou absolu d'élagage, relatif à la plus grande dimension
    min_spur = max(2.0, min_spur_frac * float(max(mask.shape)))
    jr = int(min(max(2, round(junction_frac * d)), max_junction_radius))
    struct8 = ndi.generate_binary_structure(2, 2)

    # ---------------- élagage des éperons --------------------------------
    # Critère géométrique : une branche terminale est un éperon si sa longueur
    # ne dépasse pas le rayon du plus grand disque inscrit à son point
    # d'attache (spur_factor x r_local). C'est le critère classique de
    # l'axe médian : un éperon de coin ne « sort » pas du disque inscrit.
    # Un garde-fou absolu (min_spur) évite d'élaguer les très petites formes.
    edt = ndi.distance_transform_edt(mask)
    # Zone retirée pour isoler les branches : dilatation MINIMALE (2 px).
    # On ne réutilise pas ``jr`` ici : une zone large avalerait les branches
    # réelles courtes situées près d'un branchement. ``jr`` ne sert qu'au
    # regroupement logique des nœuds de branchement.
    seg_zone_radius = 2

    def prune_once(skel_in: np.ndarray) -> bool:
        """Une passe d'élagage ; renvoie True si un éperon a été retiré."""
        deg_l = _degree_map(skel_in)
        junction_px = (deg_l >= 3) & skel_in
        if not junction_px.any():
            return False
        jzone = ndi.binary_dilation(junction_px, structure=struct8,
                                    iterations=seg_zone_radius)
        endpoint_px = (deg_l == 1) & skel_in
        removed = False
        for seg in _segments(skel_in, jzone):
            if len(seg) < 2:
                continue
            if not any(endpoint_px[r, c] for r, c in seg):
                continue
            # racine = pixels du segment adjacents à la zone de branchement
            roots = [edt[r, c] for r, c in seg
                     if jzone[max(0, r - 1):r + 2, max(0, c - 1):c + 2].any()]
            r_local = float(max(roots)) if roots else 0.0
            threshold = max(spur_factor * r_local, min_spur, 3.0)
            if _chain_length(seg) < threshold:
                for r, c in seg:
                    skel_in[r, c] = False
                removed = True
        return removed

    for _ in range(max_prune_iter):
        changed = prune_once(skel)
        # nettoyage des fragments résiduels (amas de 1-2 pixels) — uniquement
        # s'il subsiste une vraie structure, pour ne pas effacer le squelette
        # d'une forme parfaitement ronde (réduit à un point).
        labels, n_comp = ndi.label(skel, structure=struct8)
        if n_comp > 0:
            sizes = ndi.sum(skel, labels, index=np.arange(1, n_comp + 1))
            if np.any(sizes > 2):
                for lab, size in enumerate(sizes, start=1):
                    if size <= 2:
                        skel[labels == lab] = False
                        changed = True
        if not changed:
            break

    # ---------------- graphe final ---------------------------------------
    deg = _degree_map(skel)
    endpoint_px = (deg == 1) & skel
    junction_px = (deg >= 3) & skel

    _, n_endpoints = _label_points(endpoint_px, radius=1)
    junction_labels, n_junctions = _label_points(junction_px, radius=jr)
    junction_zone = ndi.binary_dilation(
        junction_px, structure=struct8, iterations=seg_zone_radius
    )

    segs = _segments(skel, junction_zone)
    lengths = np.array([_chain_length(s) for s in segs if len(s) >= 2], dtype=float)
    if lengths.size == 0 and skel.sum() > 0:
        # squelette dégénéré (amas de jonction) : une seule branche résiduelle
        coords = [tuple(map(int, p)) for p in np.argwhere(skel)]
        lengths = np.array([_chain_length(coords)])

    return {
        "skel": skel,
        "lengths": lengths,
        "n_endpoints": int(n_endpoints),
        "n_junctions": int(n_junctions),
        "n_branches": int(lengths.size),
        "total_length": float(lengths.sum()),
        "diameter": float(d),
        "junction_labels": junction_labels,
    }


# ---------------------------------------------------------------------------
# Vecteur B
# ---------------------------------------------------------------------------
def extract_skeleton_features(mask: np.ndarray, **kwargs) -> dict:
    """
    Calcule le vecteur B (squelette) : 8 dimensions.

    Toutes les longueurs sont normalisées par le diamètre D de la forme, ce qui
    rend le vecteur indépendant de la résolution et de l'échelle.
    """
    if mask.dtype != bool:
        mask = mask.astype(bool)
    if not mask.any():
        return {name: 0.0 for name in SKEL_FEATURE_NAMES}

    res = analyze_skeleton(mask, **kwargs)
    d = max(res["diameter"], 1e-9)
    lengths = res["lengths"]
    a = float(np.count_nonzero(mask))

    mean_len = float(lengths.mean()) if lengths.size else 0.0
    max_len = float(lengths.max()) if lengths.size else 0.0
    cv = float(lengths.std() / mean_len) if lengths.size >= 2 and mean_len > 0 else 0.0

    feats = {
        "skel_len_over_diam": res["total_length"] / d,
        "n_endpoints": float(res["n_endpoints"]),
        "n_junctions": float(res["n_junctions"]),
        "n_branches": float(res["n_branches"]),
        "mean_branch_over_diam": mean_len / d,
        "max_branch_over_diam": max_len / d,
        "skel_density": res["total_length"] / a if a > 0 else 0.0,
        "branch_len_cv": cv,
    }
    return {k: float(feats[k]) for k in SKEL_FEATURE_NAMES}


if __name__ == "__main__":
    import argparse
    import glob
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).parent))
    from preprocessing import preprocess  # noqa: E402

    parser = argparse.ArgumentParser(description="Aperçu des descripteurs de squelette")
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

    keys = ["skel_len_over_diam", "n_endpoints", "n_junctions", "n_branches",
            "mean_branch_over_diam", "max_branch_over_diam", "skel_density",
            "branch_len_cv"]
    print(f"{'fichier':<14}" + "".join(f"{k[:11]:>13}" for k in keys))
    for f in files:
        r = preprocess(f, align=True)
        v = extract_skeleton_features(r["mask"])
        print(f"{Path(f).stem:<14}" + "".join(f"{v[k]:>13.4f}" for k in keys))
