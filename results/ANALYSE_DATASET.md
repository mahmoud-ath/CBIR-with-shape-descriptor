# Analyse exploratoire du dataset `Formes`

> Faits **mesurés** par `src/dataset_analysis.py` sur les 180 images du dossier.
> Aucune hypothèse non vérifiée n'est reportée ici.

## 1. Inventaire

| Caractéristique | Valeur mesurée |
|---|---|
| Nombre total d'images | **180** |
| Extensions | `.jpg` (180/180) |
| Organisation | **dossier plat**, aucun sous-dossier, aucune annotation |
| Canaux lus par OpenCV | 3 (JPEG couleur), contenu achromatique |
| Résolutions distinctes | **80** (de 140×167 à 851×819) |
| Résolutions les plus fréquentes | 352×288 (41), 256×256 (20), 352×240 (20) |

## 2. Catégories implicites (déduites du nom de fichier)

| Préfixe | Nb | Préfixe | Nb |
|---|---|---|---|
| apple | 20 | carriage | 20 |
| bat | 20 | children | 20 |
| bell | 20 | chopper | 20 |
| bird | 20 | classic | 20 |
| camel | **19** (pas de `camel-1`) | car | **1** (`car-01`) |

→ 10 classes, mais **une seule est un singleton** (`car`). Ce point conditionne
la construction de la vérité terrain (voir §6).

## 3. Nature du signal : images quasi binaires

- Valeur de fond dominante sur les bordures : **0 (noir) pour les 180 images** →
  polarité **constante** : formes **blanches sur fond noir**.
- Intensités : deux modes massifs à 0 et 255.
- Fraction de pixels « intermédiaires » (5 < I < 250) :
  min **0.13 %**, médiane **0.49 %**, max **3.10 %**.
- Nombre de niveaux de gris distincts : 25 à 34 (artefacts JPEG + anticrénelage).

**Conclusion** : ce sont des **silhouettes binaires encodées en JPEG**. Un simple
seuil à 127 suffit ; Otsu est équivalent ici mais reste utilisé par sécurité.

## 4. Premier plan / objets

- Taux de premier plan : 8.3 % → 72.1 %, moyenne **31.8 %**.
- **Exactement une forme par image** : avec un seuil à 127, les 180 images ont
  **une unique composante 8-connexe**. Les « 2 composantes » détectées lors du
  premier passage provenaient de résidus JPEG à faible intensité (≠ 0), pas
  d'objets réels.
- Bruit : pas d'objet parasite. On observe 20 à 100 **micro-taches JPEG**
  (< 30 px) autour des contours → supprimées par rejet des petites composantes.
  Écart au filtre médian 3×3 : médiane **0.05 %** des pixels.

## 5. Cadrage : troncatures

- **48 images** ont de la forme sur la bordure (contact réel au seuil 127).
- Fraction de bordure occupée : médiane **1.2 %**, max **8.3 %**.
- **19 images** présentent une troncature probable (> 2 % de bordure occupée),
  surtout la classe `bell` (fond plat coupé par le cadre).

**Conséquence** : le recadrage sur la boîte englobante reste valide, mais la
forme est **incomplète** dans une minorité d'images → limite méthodologique à
signaler (aire et périmètre sous-estimés).

## 6. Variabilité intra-classe (essentiel pour l'évaluation)

IoU (recadré + normalisé en échelle, recherche de la meilleure rotation/miroir)
sur les paires d'une même classe :

| Classe | Paires avec IoU ≥ 0.85 | Interprétation |
|---|---|---|
| children | **168 / 190** | quasi-doublons : une seule silhouette déclinée |
| apple | **112 / 190** | variantes d'un même prototype (miroir, ±5°) |
| bell | **80 / 190** | variantes d'un prototype |
| chopper | 40 / 190 | variantes proches |
| classic | 20 / 190 | variantes proches |
| bat | 4 / 190 | quelques rotations (ex. `bat-16`↔`bat-17` = 90°) |
| bird | 4 / 190 | instances distinctes |
| **camel** | **0 / 190** | 19 instances **différentes** |
| **carriage** | **0 / 190** | 20 instances **différentes** |

- Des **rotations** existent (paires de dimensions transposées : 661×393 ↔
  393×661) ; des **miroirs** aussi.
- Orientation (moments) : de −88° à +90°, moyenne +16°.

**Conséquences méthodologiques** :
1. La tâche intra-classe est **hétérogène** : très facile pour `children`/`apple`
   (quasi-doublons), difficile pour `camel`/`carriage` (instances distinctes).
   Les métriques globales doivent être **désagrégées par classe**.
2. L'**invariance en rotation** n'est pas un détail : le dataset contient des
   versions tournées. Il faut soit des descripteurs invariants, soit un
   alignement préalable (ACP).

## 7. Prétraitements retenus (justifiés)

| # | Opération | Justification | Impact sur les descripteurs |
|---|---|---|---|
| 1 | Niveaux de gris | contenu achromatique | aucun |
| 2 | Seuil 127 / Otsu + normalisation de polarité | signal quasi binaire ; polarité vérifiée constante (fond noir) mais code robuste aux deux cas | aucun |
| 3 | Rejet des composantes < 30 px | micro-taches JPEG | évite des branches/terminaisons parasites dans le squelette |
| 4 | Conservation de la plus grande composante | une forme par image (vérifié) | évite de moyenner deux objets |
| 5 | Remplissage des trous | une silhouette pleine ; évite des cycles parasites du squelette | aire exacte, squelette sans boucles fictives |
| 6 | Recadrage sur la boîte englobante | supprime le fond inutile, réduit l'effet de la position | rend les descripteurs insensibles à la translation |
| 7 | Complément à un carré (marge 5 %) + redimensionnement **isotrope** | permet une taille commune sans déformer la géométrie | préserve le rapport d'aspect et les angles |

> Aucune opération de lissage fort (gaussien large, morphologie itérative) :
> elle arrondirait les angles et modifierait circularité, solidité et squelette.
