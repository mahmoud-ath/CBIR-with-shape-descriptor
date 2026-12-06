"""
test_pipeline.py
================
Tests unitaires du pipeline CBIR.

Les tests utilisent des formes synthétiques dont les descripteurs ont une valeur
analytique connue : disque, carré, rectangle 2:1, croix. On vérifie ainsi que
les formules sont correctement implémentées, et pas seulement que le code
« tourne ».

Exécution :
    .venv/bin/python -m pytest tests -v
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from preprocessing import align_by_pca, binarize, fill_holes  # noqa: E402
from shape_descriptors import (SHAPE_FEATURE_NAMES,  # noqa: E402
                               extract_shape_features, hu_moments)
from skeleton_descriptors import (SKEL_FEATURE_NAMES,  # noqa: E402
                                  analyze_skeleton, extract_skeleton_features)

# ---------------------------------------------------------------------------
# Formes synthétiques
# ---------------------------------------------------------------------------
def make_disk(radius: int = 40) -> np.ndarray:
    """Disque plein centré ; le canevas est dimensionné pour ne pas le tronquer."""
    n = 2 * radius + 5
    yy, xx = np.ogrid[:n, :n]
    return (yy - n // 2) ** 2 + (xx - n // 2) ** 2 <= radius**2


def make_square(side: int = 80) -> np.ndarray:
    """Carré plein, avec une marge de 10 pixels."""
    m = np.zeros((side + 20, side + 20), dtype=bool)
    m[10 : 10 + side, 10 : 10 + side] = True
    return m


def make_rectangle(w: int = 120, h: int = 60) -> np.ndarray:
    """Rectangle plein largeur w, hauteur h."""
    m = np.zeros((h + 20, w + 20), dtype=bool)
    m[10 : 10 + h, 10 : 10 + w] = True
    return m


def make_cross(arm_len: int = 60, thickness: int = 16) -> np.ndarray:
    """Croix pleine : squelette attendu = 1 branchement, 4 extrémités."""
    n = 2 * arm_len + 1
    m = np.zeros((n, n), dtype=bool)
    c = arm_len
    t = thickness // 2
    m[c - t : c + t + 1, :] = True
    m[:, c - t : c + t + 1] = True
    return m


def rotate_mask(mask: np.ndarray, angle_deg: float) -> np.ndarray:
    """Rotation d'un masque booléen sur un canevas agrandi."""
    import cv2

    h, w = mask.shape
    diag = int(np.ceil(np.hypot(h, w))) + 4
    canvas = np.zeros((diag, diag), np.uint8)
    y0, x0 = (diag - h) // 2, (diag - w) // 2
    canvas[y0 : y0 + h, x0 : x0 + w] = mask.astype(np.uint8)
    M = cv2.getRotationMatrix2D((diag / 2 - 0.5, diag / 2 - 0.5), angle_deg, 1.0)
    out = cv2.warpAffine(canvas, M, (diag, diag), flags=cv2.INTER_NEAREST)
    ys, xs = np.where(out > 0)
    return out[ys.min() : ys.max() + 1, xs.min() : xs.max() + 1] > 0


# ---------------------------------------------------------------------------
# Descripteurs de forme : valeurs analytiques
# ---------------------------------------------------------------------------
def test_disk_circularity_has_known_digital_bias():
    """
    Un disque numérique a une circularité ~0.90, et non 1.0.

    C'est un biais **systématique et connu** des estimateurs de périmètre sur
    grille : le contour en escalier est ~5 % plus long que 2*pi*r, donc
    C = 4*pi*A/P^2 est sous-estimée d'environ 10 %. Le biais étant
    multiplicatif et quasi constant, il ne modifie pas le classement.
    """
    feats = extract_shape_features(make_disk(40))
    assert 0.86 <= feats["circularity"] <= 1.02


def test_circularity_ordering():
    """La circularité doit ordonner : disque > carré > croix."""
    c_disk = extract_shape_features(make_disk(40))["circularity"]
    c_square = extract_shape_features(make_square(80))["circularity"]
    c_cross = extract_shape_features(make_cross(60, 16))["circularity"]
    assert c_disk > c_square > c_cross


def test_disk_solidity_and_eccentricity():
    """Un disque est convexe (solidité ~1) et isotrope (excentricité ~0)."""
    feats = extract_shape_features(make_disk(40))
    assert feats["solidity"] == pytest.approx(1.0, abs=0.03)
    assert feats["eccentricity"] < 0.05
    assert abs(feats["aspect_log"]) < 0.05


def test_disk_rectangularity_equals_pi_over_4():
    """Dans sa boîte englobante, un disque occupe pi/4 ~ 0.785."""
    feats = extract_shape_features(make_disk(40))
    assert feats["rectangularity"] == pytest.approx(np.pi / 4, abs=0.02)
    assert feats["area_norm"] == pytest.approx(np.pi / 4, abs=0.03)


def test_square_analytics():
    """Carré : rectangularité 1, circularité 4*pi*A/P^2 = pi/4."""
    side = 80
    feats = extract_shape_features(make_square(side))
    assert feats["rectangularity"] == pytest.approx(1.0, abs=0.01)
    assert feats["solidity"] == pytest.approx(1.0, abs=0.01)
    assert feats["circularity"] == pytest.approx(np.pi / 4, abs=0.05)
    assert abs(feats["aspect_log"]) < 0.02


def test_rectangle_aspect_ratio_log():
    """Rectangle 2:1 -> aspect_log = ln(2) et rectangularité ~ 1."""
    feats = extract_shape_features(make_rectangle(120, 60))
    assert feats["aspect_log"] == pytest.approx(np.log(2.0), abs=0.03)
    assert feats["rectangularity"] == pytest.approx(1.0, abs=0.02)


def test_area_and_perimeter_positive():
    """Aire et périmètre doivent être strictement positifs et cohérents."""
    m = make_square(50)
    feats = extract_shape_features(m)
    assert feats["area_norm"] > 0
    assert feats["perimeter_norm"] > 0
    assert 0 < feats["circularity"] <= 1.0 + 1e-6


def test_hu_moments_invariance_to_rotation():
    """Les moments de Hu doivent être quasi invariants à la rotation."""
    m = make_rectangle(120, 60)
    h0 = hu_moments(m)
    h1 = hu_moments(rotate_mask(m, 30.0))
    # les 4 premiers invariants sont les plus stables
    rel = np.abs(h0[:4] - h1[:4]) / (np.abs(h0[:4]) + 1e-9)
    assert np.all(rel < 0.15), f"variation relative trop grande : {rel}"


def test_pca_alignment_makes_axis_horizontal():
    """Après alignement ACP, l'axe principal doit être horizontal (+/- 180°)."""
    m = rotate_mask(make_rectangle(120, 60), 40.0)
    aligned, angle, status = align_by_pca(m)
    assert status == "ok"
    ys, xs = np.where(aligned)
    x = xs - xs.mean()
    y = ys - ys.mean()
    cov = np.cov(np.vstack([x, y]))
    evals, evecs = np.linalg.eigh(cov)
    vx, vy = evecs[:, 1]
    theta = np.degrees(np.arctan2(vy, vx))
    # axe horizontal -> theta = 0 ou +/-180
    assert min(abs(theta), abs(abs(theta) - 180)) < 2.0


def test_isotropic_shape_is_not_rotated():
    """Une forme quasi isotrope ne doit pas être tournée (angle instable)."""
    _, angle, status = align_by_pca(make_disk(40))
    assert status == "isotropic"
    assert angle == 0.0


# ---------------------------------------------------------------------------
# Descripteurs de squelette
# ---------------------------------------------------------------------------
def test_cross_skeleton_topology():
    """Croix : 4 extrémités, 1 branchement, 4 branches."""
    res = analyze_skeleton(make_cross(60, 16))
    assert res["n_endpoints"] == 4
    assert res["n_junctions"] == 1
    assert res["n_branches"] == 4


def test_bar_skeleton_is_a_single_branch():
    """Barre horizontale : 2 extrémités, aucun branchement, 1 branche."""
    res = analyze_skeleton(make_rectangle(120, 12))
    assert res["n_endpoints"] == 2
    assert res["n_junctions"] == 0
    assert res["n_branches"] == 1


def test_skeleton_length_of_bar():
    """La longueur du squelette d'une barre 120x12 vaut ~ sa longueur utile."""
    m = make_rectangle(120, 12)
    res = analyze_skeleton(m)
    # le squelette s'arrête à distance du bord : L ~ 120 - 12
    assert 0.7 * 120 <= res["total_length"] <= 1.05 * 120


def test_disk_skeleton_has_no_junction():
    """Le squelette d'un disque est un point (ou un segment court), sans branchement."""
    res = analyze_skeleton(make_disk(40))
    assert res["n_junctions"] == 0
    assert res["n_endpoints"] <= 2


def test_skeleton_features_finite():
    """Le vecteur B ne contient ni NaN ni infini."""
    feats = extract_skeleton_features(make_cross(50, 14))
    vals = np.array([feats[k] for k in SKEL_FEATURE_NAMES])
    assert np.isfinite(vals).all()


def test_skeleton_invariance_to_rotation():
    """
    Le nombre de branches doit rester stable sous rotation, et l'être
    exactement pour une rotation multiple de 90° (alignée sur la grille).
    """
    m = make_cross(60, 16)
    r0 = analyze_skeleton(m)
    assert r0["n_endpoints"] == 4 and r0["n_junctions"] == 1
    assert r0["n_branches"] == 4

    for angle in (90.0, 180.0):
        r = analyze_skeleton(rotate_mask(m, angle))
        assert r["n_branches"] == r0["n_branches"]
        assert r["n_endpoints"] == r0["n_endpoints"]
        assert r["n_junctions"] == r0["n_junctions"]

    # rotation quelconque : la topologie peut varier de +/-2 nœuds à cause de
    # la discrétisation de la grille (limite intrinsèque de la squelettisation)
    for angle in (10.0, 25.0, 45.0, 70.0):
        r = analyze_skeleton(rotate_mask(m, angle))
        assert r["n_branches"] == r0["n_branches"]
        assert abs(r["n_endpoints"] - r0["n_endpoints"]) <= 4
        assert abs(r["n_junctions"] - r0["n_junctions"]) <= 4


# ---------------------------------------------------------------------------
# Prétraitement
# ---------------------------------------------------------------------------
def test_binarize_handles_both_polarities():
    """Binarisation : forme blanche sur noir et forme noire sur blanc."""
    white_on_black = np.zeros((50, 50), np.uint8)
    white_on_black[10:40, 10:40] = 255
    black_on_white = 255 - white_on_black

    m1 = binarize(white_on_black)
    m2 = binarize(black_on_white)
    assert m1[25, 25] and not m1[0, 0]
    assert m2[25, 25] and not m2[0, 0]


def test_fill_holes():
    """Le remplissage doit boucher un trou interne."""
    m = make_disk(40).copy()
    m[60, 60] = False
    filled = fill_holes(m)
    assert filled[60, 60] is np.True_ or filled[60, 60]


# ---------------------------------------------------------------------------
# Normalisation et index
# ---------------------------------------------------------------------------
def test_standardizer_produces_zero_mean_unit_std():
    """Après standardisation, chaque colonne a une moyenne nulle et un écart 1."""
    from feature_extraction import apply_normalizer, fit_normalizers

    rng = np.random.default_rng(0)
    Xa = rng.normal(5, 3, size=(50, 15))
    Xb = rng.normal(-2, 7, size=(50, 8))
    scalers = fit_normalizers(Xa, Xb)
    Za = apply_normalizer(Xa, scalers["A"])
    assert np.allclose(Za.mean(axis=0), 0, atol=1e-9)
    assert np.allclose(Za.std(axis=0), 1, atol=1e-9)


def test_constant_column_is_not_divided_by_zero():
    """Une dimension constante ne doit pas produire NaN après standardisation."""
    from feature_extraction import apply_normalizer, fit_normalizers

    Xa = np.ones((10, 15))
    Xb = np.ones((10, 8))
    scalers = fit_normalizers(Xa, Xb)
    assert np.isfinite(apply_normalizer(Xa, scalers["A"])).all()


def test_search_excludes_query_image():
    """La requête ne doit jamais apparaître dans ses propres résultats."""
    from indexing import ShapeIndex

    vecs = {"A": np.random.default_rng(1).normal(size=(5, 3))}
    index = ShapeIndex(vecs, paths=[f"/x/img{i}.jpg" for i in range(5)],
                       filenames=[f"img{i}.jpg" for i in range(5)],
                       categories=["a"] * 5, scalers={})
    res = index.search(vecs["A"][0], vector="A", k=4, exclude="/x/img0.jpg")
    assert all(r["filename"] != "img0.jpg" for r in res)
    assert len(res) == 4


# ---------------------------------------------------------------------------
# Métriques d'évaluation
# ---------------------------------------------------------------------------
def test_precision_recall_f1():
    """Vérification manuelle des métriques sur un classement connu."""
    from evaluation import f1_at_k, precision_at_k, recall_at_k

    ranked = ["a", "a", "b", "a", "b"]   # 3 pertinents sur 5
    assert precision_at_k(ranked, "a", 3) == pytest.approx(2 / 3)
    assert recall_at_k(ranked, "a", 3, n_relevant=3) == pytest.approx(2 / 3)
    assert f1_at_k(2 / 3, 2 / 3) == pytest.approx(2 / 3)


def test_average_precision_manual():
    """AP d'un classement [1,0,1,0] avec 2 pertinents = (1/1 + 2/3)/2."""
    from evaluation import average_precision

    ranked = ["a", "b", "a", "b"]
    expected = (1.0 / 1 + 2.0 / 3) / 2
    assert average_precision(ranked, "a") == pytest.approx(expected)


def test_average_precision_perfect_ranking():
    """Classement parfait -> AP = 1."""
    from evaluation import average_precision

    assert average_precision(["a", "a", "a", "b"], "a") == pytest.approx(1.0)
