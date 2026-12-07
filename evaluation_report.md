# Work Completion Report — CBIR (forme & squelette)

**Date:** 6 décembre 2026 · **Requirements analyzed:** 10 (+1 optionnel)

Projet inspecté : `/home/mgkali/Desktop/multimedia-indexing/devoir-indiv`
Vérification dynamique : `pytest tests -q` → **24 tests passés** (1,11 s). Sorties d'évaluation et de recherche présentes dans `results/`.

| # | Exigence (cahier des charges) | Statut | Preuve trouvée (fichier / fonction) | Manquant |
|---|-------------------------------|--------|-------------------------------------|----------|
| 1 | Objectif : CBIR basé **exclusivement** sur des descripteurs de forme | ✅ | `src/shape_descriptors.py`, `src/skeleton_descriptors.py`, `src/preprocessing.py` — aucun CNN / apprentissage ; `rapport/rapport.tex` (abstract) | — |
| 2 | **Proposer et justifier brièvement les prétraitements** | ✅ | `src/preprocessing.py` (`binarize`, `remove_small_objects`, `fill_holes`, `crop_to_content`, `align_by_pca`, `pad_square`/`resize_mask`) + `rapport.tex` §*Prétraitements*, table `tab:preproc` : 8 opérations, chacune justifiée par une propriété mesurée | — |
| 3 | **≥ 4 descripteurs de forme / contour** | ✅ | `shape_descriptors.extract_shape_features` → 15 dims : `area_norm`, `perimeter_norm`, `circularity`, `convexity`, `solidity`, `eccentricity`, `aspect_log`, `rectangularity` + 7 moments de Hu. Formules et limites dans `DESCRIPTORS` et §*Descripteurs de forme* | — (4 dépassés : 15) |
| 4 | **≥ 4 descripteurs de squelette** | ✅ | `skeleton_descriptors.extract_skeleton_features` → 8 dims : `skel_len_over_diam`, `n_endpoints`, `n_junctions`, `n_branches`, `mean_branch_over_diam`, `max_branch_over_diam`, `skel_density`, `branch_len_cv` ; graphe + élagage d'éperons documentés | — (4 dépassés : 8) |
| 5 | **Construire un vecteur de caractéristiques par image et par type** | ✅ | `feature_extraction.build_vectors` → `A` (180×15), `B` (180×8), `C` (fusion, 180×23), standardisation z-score par bloc ; sauvegardés dans `results/features/features.npz` + `features.csv` + `normalization.json` | — |
| 6 | **Lancer une recherche depuis une image requête en précisant le vecteur** | ✅ | `retrieval.run_query` / `indexing.vectorize_image(..., vector=)` ; CLI `main.py --query ... --vector A/B/C` ; la requête est prétraitée et normalisée avec les (μ,σ) de la base | — |
| 7 | **Retourner les images les plus similaires selon une distance choisie** | ✅ | `indexing.ShapeIndex.search` via `scipy.cdist` ; distances `euclidean`, `manhattan` (cityblock), `cosine` ; requête exclue de ses propres résultats | — |
| 8 | **Résultats affichés sur le terminal** | ✅ | `indexing.format_results` imprime rang / distance / catégorie / fichier + P@k. Vérifié : `main.py` étape 5, et `results/retrieval/bat-3__C__manhattan.csv` (rang 1–5 = `bat`) | — |
| 9 | **Comparer les résultats par type de vecteur** (forme vs squelette vs concaténation) | ✅ | `evaluation.run_campaign` évalue A, B, C × {L2, L1}. `results/retrieval/evaluation_summary.csv` : A 0,810/0,851 · B 0,707/0,700 · C 0,858/**0,884**. Discussion détaillée §*Comparaison et discussion* (fusion gagne, +0,033 mAP) | — |
| 10 | **Préciser la métrique de performance** | ✅ | `evaluation.py` : Precision@K, Recall@K, F1@K, AP, mAP ; protocole **leave-one-out** (179 requêtes, `car` singleton exclu), normalisation out-of-fold. Définitions formalisées §*Méthodologie d'évaluation* | — |
| 11 | *(Optionnel)* Interface web | ✅ | `webapp.py` — serveur **stdlib** (`http.server`, zéro dépendance), UI mono-page : choix vecteur A/B/C, distance, `k`, requête depuis le dataset **ou** par upload, vignettes classées (vert = même catégorie) + distance + mAP attendu. Endpoints `/`, `/api/images`, `/api/search`, `/dataset/*`, `/upload/*` **testés** (dataset + upload base64) | — |

## Summary / Bilan

- ✅ **Réalisé : 10/10** exigences obligatoires **+ l'option interface web** · 🟡 Partiel : 0 · ❌ Manquant : 0.
- **Taux de complétion (obligatoire) : 100 %** (bonus : interface web fournie).

### Points forts constatés
- Les deux familles de descripteurs dépassent largement le minimum (15 et 8 au lieu de 4), avec **formules, intérêt et limites** documentés pour chacun.
- Les quatre pli-points du cahier des charges sont couverts de bout en bout : **prétraitement justifié → descripteurs → vecteurs A/B/C → recherche par requête + distance → évaluation comparative**.
- Évaluation **rigoureuse** (leave-one-out, normalisation out-of-fold, mAP + P/R/F1@K, désagrégation par classe, biais numériques documentés et testés).
- Reproductibilité soignée : `main.py` orchestrant le pipeline, **24 tests unitaires** sur formes synthétiques analytiques (tous verts), rapports Typst **et** LaTeX + PDF.

### Points d'attention (mineurs, non bloquants)
- La **vérité terrain** repose sur le préfixe du nom de fichier (seule information disponible) : choix explicite et discuté, mais ce n'est pas une annotation sémantique.
- La **catégorie `car`** (1 image) est exclue des métriques (AP indéfinie) — correctement justifié.
- L'évaluation utilise une normalisation *out-of-fold* alors que l'index de production standardise sur toute la base : écart marginal sur 180 images, signalé comme limite.
- Dans l'interface web, une image **téléversée** n'est pas exclue des résultats même si elle existe déjà dans le dataset (chemin différent) — comportement attendu d'un upload externe.

**Conclusion : le travail est complet.**
