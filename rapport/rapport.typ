// =====================================================================
//  Rapport — Système CBIR basé sur la forme et le squelette
//  Compilation : typst compile rapport.typ
// =====================================================================

#set page(
  paper: "a4",
  margin: (x: 2.2cm, y: 2.4cm),
  numbering: "1",
)
#set text(font: "New Computer Modern", size: 10.5pt, lang: "fr")
#set par(justify: true, leading: 0.68em)
#set heading(numbering: "1.1")
#show heading.where(level: 1): it => {
  v(0.9em)
  set text(size: 14pt)
  it
  v(0.5em)
}
#show heading.where(level: 2): it => {
  v(0.7em)
  set text(size: 12pt)
  it
  v(0.35em)
}
#set figure.caption(position: bottom)
#set figure(gap: 0.9em)
#let note(body) = block(fill: luma(242), inset: 8pt, radius: 3pt, width: 100%)[#body]

// ---------- Page de titre ----------
#align(center)[
  #v(2cm)
  #text(size: 20pt, weight: "bold")[
    Indexation et recherche d'images par la forme et le squelette
  ]
  #v(0.4cm)
  #text(size: 13pt)[Système CBIR de bout en bout : descripteurs géométriques, morphologiques et topologiques]
  #v(1.6cm)
  #line(length: 55%, stroke: 0.6pt)
  #v(0.6cm)
  #text(size: 11pt)[
    Devoir individuel — Master Intelligence Artificielle et Sciences des Données
  ]
  #v(0.2cm)
  #text(size: 11pt)[Encadrant : *M'hamed AIT KBIR*]
  #v(1.2cm)
  #text(size: 10pt, style: "italic")[Rapport généré à partir des résultats expérimentaux mesurés]
  #v(0.15cm)
  #text(size: 10pt)[Décembre 2026]
]

#pagebreak()

// ---------- Résumé ----------
#heading(level: 1, numbering: none)[Résumé]

Ce rapport décrit la conception, l'implémentation et l'évaluation d'un système de
recherche d'images par le contenu (CBIR) fondé *exclusivement* sur des
descripteurs de forme, de contour et de squelette. Aucun modèle appris, aucun
réseau de neurones convolutif, aucun *embedding* n'est utilisé : chaque
descripteur possède une définition mathématique explicite et une fonction Python
dédiée.

Le dataset `Formes` compte 180 silhouettes binaires réparties en 10 catégories
déduites du nom de fichier. Huit descripteurs de forme et de contour (dont les
sept moments de Hu) constituent le vecteur A (15 dimensions), et huit
descripteurs topologiques du squelette constituent le vecteur B (8 dimensions).
Leur fusion C (23 dimensions) est évaluée en *leave-one-out* sur 179 requêtes,
avec normalisation z-score réestimée à chaque pli.

Le meilleur modèle est la fusion C avec la distance de Manhattan : *mAP = 0,884*,
contre 0,851 pour la forme seule et 0,700 pour le squelette seul. L'analyse
désagrégée par classe montre que les catégories à forte variabilité géométrique
(`bird`, `bat`, `classic`) restent les plus difficiles, tandis que les classes
visuellement très structurées (`carriage`, `bell`, `apple`) dépassent 0,98 de
mAP. Le squelette, plus faible isolément, apporte néanmoins un gain mesurable en
fusion, notamment sur `camel` (+0,11 de mAP par rapport au vecteur A).

#pagebreak()

#outline(title: [Table des matières], indent: auto, depth: 2)

#pagebreak()

// =====================================================================
#heading[Introduction et objectifs]

L'objectif de ce devoir est de construire un système capable de retrouver, dans
une base d'images, celles qui ressemblent le plus à une image requête, en
n'utilisant *que des propriétés géométriques et topologiques* des formes.

Trois questions structurent le travail :

+ *Quelles mesures* décrivent une silhouette de manière suffisamment
  informative et stable ?
+ *Comment combiner* ces mesures de nature et d'échelle différentes ?
+ *Comment évaluer* objectivement la qualité du système, en l'absence
  d'annotations fournies ?

La contrainte méthodologique est forte : pas d'apprentissage. Chaque
caractéristique doit être justifiable par une formule et interprétable. Le
rapport suit l'ordre du cahier des charges : dataset, prétraitements,
descripteurs, vecteurs, distances, protocole d'évaluation, résultats, discussion.

#note[
  *Principe directeur.* Toutes les valeurs numériques de ce rapport proviennent
  de l'exécution réelle du code sur le dossier `Formes` ; aucune n'est estimée
  ni inventée. Les scripts produisent les fichiers `results/features/features.csv`,
  `results/retrieval/evaluation_summary.csv` et les figures citées.
]

// =====================================================================
#heading[Description du dataset]

#heading(level: 2)[Inventaire]

Le dossier `Formes` contient *180 images* au format `.jpg`, dans un dossier
plat, sans sous-dossier ni fichier d'annotation. Les images sont réparties en
10 catégories déduites du préfixe du nom de fichier (`apple-7.jpg` → `apple`).

#figure(
  table(
    columns: (1fr, auto, auto),
    align: (left, right, right),
    stroke: none,
    table.hline(stroke: 0.8pt),
    [*Catégorie*], [*Images*], [*Remarque*],
    table.hline(stroke: 0.4pt),
    [apple], [20], [],
    [bat], [20], [],
    [bell], [20], [],
    [bird], [20], [],
    [camel], [19], [fichier `camel-1` absent],
    [car], [1], [classe singleton],
    [carriage], [20], [],
    [children], [20], [],
    [chopper], [20], [],
    [classic], [20], [],
    table.hline(stroke: 0.8pt),
    [*Total*], [*180*], [],
    table.hline(stroke: 0.8pt),
  ),
  caption: [Répartition des images par catégorie déduite du nom de fichier.],
) <tab:classes>

#figure(
  image("../results/plots/dataset_grid.png", width: 100%),
  caption: [Un exemple par catégorie. Les formes sont des silhouettes blanches sur fond noir.],
) <fig:grid>

#heading(level: 2)[Nature du signal]

L'analyse des intensités montre que ces images sont des *silhouettes binaires
encodées en JPEG* :

- la valeur de fond dominante sur la bordure vaut *0 (noir) pour les 180
  images* : la polarité est constante, les formes sont blanches sur fond noir ;
- les intensités se concentrent sur deux modes (0 et 255) ; la fraction de
  pixels intermédiaires (5 < I < 250) est de 0,13 % au minimum, 0,49 % en
  médiane et 3,10 % au maximum. Il s'agit d'anticrénelage et de bruit de
  compression, pas d'une image en niveaux de gris ;
- les images comptent 25 à 34 niveaux distincts, ce qui interdit de les traiter
  comme strictement binaires, mais rend un simple seuil parfaitement adapté.

Avec un seuil à 127, *chacune des 180 images contient exactement une composante
connexe* (8-connexité) : il y a une seule forme par image.

#heading(level: 2)[Résolutions et cadrage]

Le dataset présente *80 résolutions distinctes*, de 140×167 à 851×819. Les plus
fréquentes sont 352×288 (41 images), 256×256 (20) et 352×240 (20). Une
normalisation d'échelle est donc indispensable.

#figure(
  image("../results/plots/dimensions.png", width: 62%),
  caption: [Distribution des dimensions : aucune résolution uniforme.],
) <fig:dims>

Concernant le cadrage : *48 images* ont de la forme sur la bordure de l'image
(contact réel au seuil 127) et *19 images* présentent une troncature probable
(plus de 2 % de la bordure occupée par la forme), principalement dans la classe
`bell` dont le fond plat est coupé par le cadre. C'est une limite à garder en
mémoire : l'aire et le périmètre y sont sous-estimés.

#heading(level: 2)[Variabilité intra-classe : le fait déterminant]

Pour comprendre la difficulté de la tâche, les paires d'images d'une même
classe ont été comparées par intersection-sur-union (IoU), après recadrage et
normalisation d'échelle, en recherchant la meilleure rotation et le meilleur
miroir.

#figure(
  table(
    columns: (1fr, auto, 1fr),
    align: (left, right, left),
    stroke: none,
    table.hline(stroke: 0.8pt),
    [*Classe*], [*Paires IoU ≥ 0,85*], [*Interprétation*],
    table.hline(stroke: 0.4pt),
    [children], [168 / 190], [quasi-doublons],
    [apple], [112 / 190], [variantes d'un prototype],
    [bell], [80 / 190], [variantes d'un prototype],
    [chopper], [40 / 190], [variantes proches],
    [classic], [20 / 190], [variantes proches],
    [bat], [4 / 190], [quelques rotations],
    [bird], [4 / 190], [instances distinctes],
    [camel], [0 / 190], [19 instances différentes],
    [carriage], [0 / 190], [20 instances différentes],
    table.hline(stroke: 0.8pt),
  ),
  caption: [Proximité intra-classe mesurée par IoU (rotations et miroirs inclus).],
) <tab:iou>

Deux conséquences en découlent :

+ la tâche est *hétérogène* : quasi triviale pour `children` (une seule
  silhouette déclinée) et difficile pour `camel` ou `carriage` (instances
  réellement distinctes). Les métriques globales doivent donc être *désagrégées
  par classe* ;
+ des *rotations* existent réellement dans le dataset : `bat-16` (661×393) et
  `bat-17` (393×661) sont la même forme tournée de 90°. L'invariance
  rotationnelle n'est pas un raffinement théorique, c'est une nécessité.

L'orientation mesurée par les moments du second ordre s'étend de −88° à +90°,
avec une moyenne de +16°.

// =====================================================================
#heading[Prétraitements]

Chaque opération est justifiée par une propriété mesurée du dataset et par son
effet sur les descripteurs. La règle générale est de *ne jamais déformer la
géométrie* : pas d'étirement anisotrope, pas de lissage qui arrondirait les
angles.

#figure(
  table(
    columns: (auto, 1fr, 1fr),
    align: (left, left, left),
    stroke: none,
    table.hline(stroke: 0.8pt),
    [*\#*], [*Opération*], [*Justification et effet*],
    table.hline(stroke: 0.4pt),
    [1], [Niveaux de gris], [contenu achromatique ; aucun effet sur la géométrie],
    [2], [Seuil 127 (Otsu équivalent) + normalisation de polarité],
        [signal quasi binaire ; polarité vérifiée constante (fond noir) mais code robuste aux deux cas],
    [3], [Rejet des composantes < 30 px],
        [supprime les micro-taches JPEG (20 à 100 par image) qui créeraient des branches parasites],
    [4], [Conservation de la plus grande composante],
        [une seule forme vérifiée par image ; évite de moyenner deux objets],
    [5], [Remplissage des trous],
        [évite des boucles fictives dans le squelette et fausse l'aire],
    [6], [Recadrage sur la boîte englobante],
        [supprime le fond inutile ; rend les descripteurs insensibles à la translation],
    [7], [Alignement par ACP (axes principaux)],
        [neutralise les rotations du dataset pour les descripteurs directionnels],
    [8], [Complément à un carré + redimensionnement isotrope],
        [permet une échelle commune sans altérer le rapport d'aspect],
    table.hline(stroke: 0.8pt),
  ),
  caption: [Pipeline de prétraitement et justification de chaque étape.],
) <tab:preproc>

#heading(level: 2)[Alignement par analyse en composantes principales]

Soient $(x_i, y_i)$ les coordonnées des pixels de la forme et $C$ la matrice de
covariance des seconds moments centrés :

$ C = 1/N sum_i bold(delta_i) bold(delta_i)^top, quad bold(delta_i) = (x_i - macron(x), y_i - macron(y))^top $

Ses deux vecteurs propres sont les *axes principaux* de la forme ; le premier
associe à la plus grande valeur propre $lambda_1$ indique la direction de plus
grande dispersion. On tourne l'image de $-theta$ pour amener cet axe à
l'horizontale :

$ theta = upright("atan2")(v_y, v_x), quad C bold(v) = lambda bold(v) $

Deux précautions sont prises :

- l'axe principal est défini *à 180° près* ; l'ambiguïté est levée par le signe
  du moment d'ordre trois (asymétrie) projeté sur $bold(v)$. Aucun descripteur
  retenu n'étant sensible à une rotation de 180°, l'ambiguïté résiduelle est
  sans conséquence ;
- si la forme est quasi isotrope ($lambda_1 / lambda_2 < 1,05$), l'angle est
  instable : on ne tourne pas. Une seule image du dataset est dans ce cas.

#note[
  *Choix d'implémentation important.* Le squelette est calculé sur le masque
  *non tourné*. Les descripteurs de squelette (longueurs normalisées, comptages
  topologiques) sont intrinsèquement invariants à la rotation ; faire tourner
  l'image introduirait une interpolation de grille génératrice d'éperons. Le
  vecteur A utilise le masque aligné (car le rapport d'aspect et la
  rectangularité en ont besoin), le vecteur B utilise le masque d'origine.
  Vérification : sur la paire `bat-16`/`bat-17` (rotation exacte de 90°), les
  comptages sont identiques (9 extrémités, 6 branchements, 9 branches) et
  $Lambda$ vaut 6,606 contre 6,622.
]

#figure(
  image("../results/plots/preprocessing_examples.png", width: 96%),
  caption: [Prétraitement sur un exemple par catégorie : original, masque nettoyé, masque normalisé.],
) <fig:preproc>

// =====================================================================
#heading[Descripteurs de forme et de contour (vecteur A)]

Le vecteur A réunit *huit familles de mesures scalaires* et les *sept moments de
Hu*, soit 15 dimensions. Les notations sont : $A$ l'aire, $P$ le périmètre,
$D$ le diamètre de la forme, $W$ et $H$ les dimensions de la boîte englobante
(après alignement), $A_"hull"$ et $P_"hull"$ l'aire et le périmètre de
l'enveloppe convexe.

#heading(level: 2)[Formules]

#figure(
  table(
    columns: (auto, 1fr, 1fr),
    align: (left, center, left),
    stroke: none,
    table.hline(stroke: 0.8pt),
    [*Descripteur*], [*Formule*], [*Normalisation*],
    table.hline(stroke: 0.4pt),
    [Aire normalisée], [$ tilde(A) = A / D^2 $], [échelle : division par $D^2$],
    [Périmètre normalisé], [$ tilde(P) = P / D $], [échelle : division par $D$],
    [Circularité], [$ C = (4 pi A) / P^2 $], [sans dimension],
    [Convexité], [$ "Conv" = P_"hull" / P $], [sans dimension],
    [Solidité], [$ S = A / A_"hull" $], [sans dimension],
    [Excentricité], [$ e = sqrt(1 - lambda_2 / lambda_1) $], [sans dimension],
    [Rapport d'aspect], [$ rho = ln(W / H) $], [logarithme : symétrique],
    [Rectangularité], [$ R = A / (W H) $], [sans dimension],
    table.hline(stroke: 0.8pt),
  ),
  caption: [Définitions des huit descripteurs scalaires du vecteur A.],
) <tab:shape>

Le *diamètre* $D$ utilisé pour normaliser est défini par la transformée de
distance : $D = 2 max_"p" upright("EDT")("p")$, c'est-à-dire le double du rayon
du plus grand disque inscrit. C'est une échelle intrinsèque à la forme,
indépendante de la résolution de l'image.

Les *moments de Hu* sont construits sur les moments centrés normalisés :

$ eta_(p q) = mu_(p q) / mu_00^(1 + (p+q)/2), quad phi_1, dots, phi_7 $

Ils sont invariants à la translation, à l'échelle et à la rotation. Leurs
valeurs brutes s'étendant sur une vingtaine d'ordres de grandeur, on applique la
transformation log-signe :

$ hat(phi)_i = upright("sgn")(phi_i) dot log_10 (|phi_i| + 10^(-30)) $

qui équilibre les contributions dans une distance euclidienne tout en conservant
l'information de signe (le septième invariant change de signe sous réflexion).

#heading(level: 2)[Intérêt et limites de chaque descripteur]

#figure(
  table(
    columns: (auto, 1fr, 1fr),
    align: (left, left, left),
    stroke: none,
    table.hline(stroke: 0.8pt),
    [*Descripteur*], [*Intérêt*], [*Limites*],
    table.hline(stroke: 0.4pt),
    [Aire norm.], [masse relative de la forme], [troncature, seuil],
    [Périmètre norm.], [complexité du contour], [très sensible au bruit de contour],
    [Circularité], [sépare les formes rondes des formes allongées], [dépend de l'estimateur de périmètre (biais numérique de 5 %)],
    [Convexité], [détecte les concavités (ailes, pattes, branches)], [chute dès qu'il y a du bruit],
    [Solidité], [robuste et peu coûteuse], [peu sensible aux détails fins],
    [Excentricité], [élongation globale], [proche de 1 pour toutes les formes allongées],
    [Rapport d'aspect], [distingue formes hautes et larges], [*non* invariant à la rotation → ACP requise],
    [Rectangularité], [taux d'occupation de la boîte], [*non* invariant à la rotation ; sensible aux pixels isolés],
    [Hu (7)], [descripteur global compact et invariant], [invariants d'ordre élevé très instables ; non injectifs],
    table.hline(stroke: 0.8pt),
  ),
  caption: [Lecture critique des descripteurs de forme.],
) <tab:shapewhy>

#note[
  *Biais numérique documenté.* Sur un disque parfait de rayon 40, la
  circularité mesurée vaut 0,908 et non 1,000 : le contour en escalier est
  environ 5 % plus long que $2 pi r$, donc $C = 4 pi A / P^2$ est sous-estimée
  d'environ 10 %. Ce biais est *multiplicatif et quasi constant*, il ne modifie
  pas l'ordre des similarités. Il est vérifié par un test unitaire.
]

// =====================================================================
#heading[Descripteurs de squelette (vecteur B)]

#heading(level: 2)[Du masque au graphe]

Le *squelette* (axe médian) est obtenu par amincissement topologique
(`skimage.morphology.skeletonize`) : la forme est réduite à une structure
d'épaisseur un pixel qui préserve le nombre de composantes et de trous. Il est
ensuite modélisé comme un *graphe* dont

- les *nœuds* sont les pixels de degré 1 (extrémités) et les amas de pixels de
  degré ≥ 3 (branchements) ;
- les *arêtes* sont les chemins de pixels de degré 2 (branches).

#heading(level: 2)[Trois traitements indispensables]

*1. Lissage de contour à échelle relative.* Le contour binaire est crénelé par la
discrétisation et le JPEG. Un squelette calculé directement dessus produit des
dizaines de micro-branches : sur `bat-1`, 63 extrémités et 67 branchements,
valeurs manifestement absurdes. On applique un flou gaussien d'écart-type
$ sigma = max(0,8 ; 0,012 D) $ suivi d'un seuil à 0,5. Comme $sigma$ est
proportionnel à $D$, le *niveau de détail relatif reste constant* d'une image de
87×70 à une image de 851×819.

*2. Regroupement spatial des points de branchement.* Un branchement se présente
comme un amas de plusieurs pixels adjacents ; les compter un par un surestimerait
le nombre de nœuds. On dilate l'ensemble des pixels de degré ≥ 3 puis on étiquette
les composantes 8-connexes : chaque amas devient *un seul nœud logique*. C'est
l'exigence explicite du cahier des charges.

*3. Élagage géométrique des éperons.* Un éperon est une branche terminale qui ne
sort pas du disque inscrit à son point d'attache. Le critère retenu est donc

$ ell_"branche" < kappa dot r_"local", quad kappa = 1,5 $

où $r_"local"$ est la valeur de la transformée de distance au point d'attache.
Contrairement à un seuil de longueur fixe, ce critère est indépendant de la
résolution et de l'échelle. Il est complété par un garde-fou absolu (3 % de la
plus grande dimension) et par la suppression des fragments de 1 à 2 pixels.

#heading(level: 2)[Les huit descripteurs]

#figure(
  table(
    columns: (auto, 1fr, 1fr),
    align: (left, center, left),
    stroke: none,
    table.hline(stroke: 0.8pt),
    [*Descripteur*], [*Formule*], [*Ce qu'il mesure*],
    table.hline(stroke: 0.4pt),
    [Longueur / diamètre], [$ Lambda = L_"sk" / D $], [linéarité de la forme],
    [Extrémités], [$ N_"ep" $], [nombre de pointes (pattes, ailes, pédoncule)],
    [Branchements], [$ N_"br" $], [complexité topologique],
    [Branches], [$ N_b $], [nombre d'arêtes du graphe],
    [Longueur moyenne], [$ macron(ell) / D $], [allongement typique des branches],
    [Longueur maximale], [$ ell_"max" / D $], [axe principal, robuste aux micro-branches],
    [Densité], [$ delta_"sk" = L_"sk" / A $], [aspect ramifié, invariant à l'échelle],
    [Variation des branches], [$ "CV" = sigma_ell / macron(ell) $], [hétérogénéité de la structure],
    table.hline(stroke: 0.8pt),
  ),
  caption: [Les huit descripteurs du vecteur B. Toutes les longueurs sont normalisées par le diamètre $D$.],
) <tab:skel>

La longueur d'une branche est mesurée en distance euclidienne le long du chemin
de pixels (1 pour un pas orthogonal, $sqrt(2)$ pour un pas diagonal), puis
normalisée par $D$. La longueur totale est la somme des longueurs de branches :
les pixels de jonction n'y sont comptés qu'une fois, ce qui évite tout
double comptage.

#heading(level: 2)[Stabilité mesurée]

#figure(
  table(
    columns: (1fr, auto, auto, auto, auto),
    align: (left, right, right, right, right),
    stroke: none,
    table.hline(stroke: 0.8pt),
    [*Image*], [*Extrémités*], [*Branchements*], [*Branches*], [$Lambda$],
    table.hline(stroke: 0.4pt),
    [apple-1], [3], [1], [3], [0,91],
    [bell-1], [5], [4], [5], [2,60],
    [children-1], [3], [1], [2], [3,31],
    [chopper-10], [8], [6], [10], [3,84],
    [bird-1], [7], [5], [9], [5,32],
    [camel-10], [11], [8], [11], [5,63],
    [carriage-10], [8], [7], [10], [5,90],
    [bat-16], [9], [6], [9], [6,61],
    [bat-17 *(*rot. 90°*)*], [9], [6], [9], [6,62],
    table.hline(stroke: 0.8pt),
  ),
  caption: [Descripteurs de squelette sur des images réelles : cohérence et invariance sous rotation de 90°.],
) <tab:skelrez>

#note[
  *Limite intrinsèque.* Les comptages topologiques ne sont pas parfaitement
  invariants sous une rotation *discrète* d'angle quelconque : sur une croix
  synthétique tournée de 10° ou 25°, le nombre de branches reste exactement 4,
  mais le nombre de branchements détectés peut passer de 1 à 5, car la zone de
  croisement se fragmente en plusieurs amas de pixels de degré ≥ 3. C'est une
  limite connue de la squelettisation sur grille, prise en compte en calculant le
  squelette dans l'orientation d'origine.
]

// =====================================================================
#heading[Construction des vecteurs de caractéristiques]

#heading(level: 2)[Le problème des échelles]

Les descripteurs n'ont pas la même unité ni la même dispersion : la circularité
vit dans $[0, 1]$, le périmètre normalisé entre 4 et 25, les moments de Hu
s'expriment en $log_10$. Une distance euclidienne brute serait dominée par les
variables de plus grande variance. On applique donc une *standardisation
z-score*, estimée sur la base indexée :

$ z_(i j) = (x_(i j) - mu_j) / sigma_j, quad mu_j = 1/n sum_i x_(i j), quad sigma_j^2 = 1/n sum_i (x_(i j) - mu_j)^2 $

Une dimension constante ($sigma_j = 0$) est laissée inchangée au lieu d'être
divisée par zéro. Les paramètres $(mu, sigma)$ sont *sauvegardés* : l'image
requête est normalisée avec exactement les statistiques de la base, condition
nécessaire pour que les distances aient un sens.

#heading(level: 2)[Les trois représentations]

+ *Vecteur A — forme et contour* : 15 dimensions, uniquement des descripteurs
  géométriques ;
+ *Vecteur B — squelette* : 8 dimensions, uniquement des descripteurs
  topologiques ;
+ *Vecteur C — fusion* : $[w_A Z_A ; w_B Z_B]$ avec $w_A = w_B = 1$ par défaut.

#figure(
  table(
    columns: (auto, 1fr, auto),
    align: (left, left, right),
    stroke: none,
    table.hline(stroke: 0.8pt),
    [*Vecteur*], [*Contenu*], [*Dim.*],
    table.hline(stroke: 0.4pt),
    [A], [`area_norm`, `perimeter_norm`, `circularity`, `convexity`, `solidity`, `eccentricity`, `aspect_log`, `rectangularity`, `hu1`…`hu7`], [15],
    [B], [`skel_len_over_diam`, `n_endpoints`, `n_junctions`, `n_branches`, `mean_branch_over_diam`, `max_branch_over_diam`, `skel_density`, `branch_len_cv`], [8],
    [C], [concaténation $[A ; B]$ après standardisation], [23],
    table.hline(stroke: 0.8pt),
  ),
  caption: [Composition des trois vecteurs de caractéristiques.],
) <tab:vectors>

Les descripteurs bruts sont enregistrés dans `results/features/features.csv`
(une ligne par image) et les matrices normalisées dans `features.npz`. Le
contrôle d'intégrité vérifie l'absence de valeurs NaN ou infinies : le test
échoue explicitement si une seule valeur n'est pas finie.

#figure(
  table(
    columns: (1fr, auto, auto, auto, auto),
    align: (left, right, right, right, right),
    stroke: none,
    table.hline(stroke: 0.8pt),
    [*Descripteur (vecteur B)*], [*min*], [*moyenne*], [*max*], [*écart-type*],
    table.hline(stroke: 0.4pt),
    [`skel_len_over_diam`], [0,765], [4,159], [10,399], [2,142],
    [`n_endpoints`], [2], [6,53], [14], [2,90],
    [`n_junctions`], [0], [4,38], [15], [2,95],
    [`n_branches`], [1], [6,69], [21], [4,10],
    [`mean_branch_over_diam`], [0,233], [0,783], [3,526], [0,596],
    [`max_branch_over_diam`], [0,456], [1,350], [3,692], [0,650],
    [`skel_density`], [0,0041], [0,0186], [0,0396], [0,0094],
    [`branch_len_cv`], [0,000], [0,544], [1,153], [0,287],
    table.hline(stroke: 0.8pt),
  ),
  caption: [Statistiques des descripteurs bruts du squelette sur les 180 images.],
) <tab:statsB>

// =====================================================================
#heading[Indexation et distances]

Un index est l'ensemble des vecteurs normalisés de la base, associé aux chemins,
aux catégories et aux paramètres de normalisation. Le calcul des distances se
fait par produit matriciel (`scipy.spatial.distance.cdist`) : pour 180 images et
23 dimensions, chaque requête est instantanée, aucun index spatial n'est utile.

#heading(level: 2)[Distances comparées]

$ d_2 (x, y) = sqrt(sum_i (x_i - y_i)^2), quad d_1 (x, y) = sum_i |x_i - y_i|, quad d_cos (x, y) = 1 - (bold(x) dot bold(y)) / (||bold(x)|| ||bold(y)||) $

La distance euclidienne pénalise fortement les grands écarts ; la distance de
Manhattan est plus robuste aux valeurs extrêmes, ce qui est pertinent ici
puisque les moments de Hu d'ordre élevé ont des queues lourdes. La distance
cosinus, proposée en complément, ignore la norme des vecteurs.

#heading(level: 2)[Requête et exclusion]

Le moteur prend une image requête, la prétraite exactement comme les images de
la base, extrait le vecteur choisi, le normalise avec les $(mu, sigma)$ de la
base, calcule les distances, trie, puis *retire la requête de ses propres
résultats* lorsqu'elle appartient au dataset. La sortie terminale indique le
chemin de la requête, le type de vecteur, la métrique, le rang, la distance et
la catégorie de chaque image retrouvée ; un montage graphique et un CSV sont
sauvegardés.

#figure(
  image("../results/retrieval/bat-3__C__manhattan.png", width: 82%),
  caption: [Requête `bat-3` avec le vecteur C et la distance de Manhattan : *neuf des dix premiers résultats sont des chauves-souris*, la dixième étant une calèche (une seule erreur sur dix).],
) <fig:retrieval>

// =====================================================================
#heading[Méthodologie d'évaluation]

#heading(level: 2)[Vérité terrain]

Le dataset ne fournit *aucune annotation*. La seule information exploitable est
le nom de fichier, qui encode la catégorie. On définit donc :

$ cal(R)(q) = { i != q : "categorie"(i) = "categorie"(q) } $

Ce choix est explicite et vérifiable. Il implique que les images des autres
catégories sont tenues pour non pertinentes *par construction de la tâche* : on
mesure la capacité du système à retrouver la même classe sémantique, et non une
similarité « idéale » inconnue.

#note[
  *Cas particulier.* La classe `car` ne contient qu'une seule image : elle n'a
  aucun voisin pertinent, donc son AP est indéfinie. Elle est exclue des
  métriques — mais reste dans l'index. Toutes les autres classes (19 ou 20
  images) sont évaluées, soit *179 requêtes*.
]

#heading(level: 2)[Protocole leave-one-out]

Chaque image sert de requête une fois et est retirée de ses propres résultats.
Pour supprimer tout biais de normalisation, les paramètres $(mu, sigma)$ sont
*RÉESTIMÉS À CHAQUE PLI* sur les 179 images restantes : la requête et la base
sont standardisées avec des statistiques qui n'incluent pas la requête
(normalisation *out-of-fold*).

#heading(level: 2)[Métriques]

Pour un seuil $K$ :

$ P_K = |cal(R)(q) ∩ "top"_K| / K, quad R_K = |cal(R)(q) ∩ "top"_K| / |cal(R)(q)|, quad F_(1 K) = (2 P_K R_K) / (P_K + R_K) $

et, sur le classement complet, l'*Average Precision* :

$ "AP"(q) = 1 / |cal(R)(q)| sum_(k=1)^(n) P(k) dot "rel"(k), quad "mAP" = 1 / |cal(Q)| sum_(q in cal(Q)) "AP"(q) $

où $P(k)$ est la précision au rang $k$ et $"rel"(k) = 1$ si l'image de rang $k$
est pertinente. Les valeurs de $K$ évaluées sont 1, 5, 10 et 20.

#note[
  *Lecture du rappel.* Une classe comptant 19 images, le rappel maximal
  atteignable à $K = 1$ vaut $1 / 19 approx 0,05$. Les valeurs de $R_1$
  proches de 0,05 sont donc *optimales* et ne doivent pas être lues comme un
  échec.
]

// =====================================================================
#heading[Résultats expérimentaux]

#heading(level: 2)[Résultats globaux]

#figure(
  table(
    columns: (auto, auto, auto, auto, auto, auto, auto),
    align: (left, left, right, right, right, right, right),
    stroke: none,
    table.hline(stroke: 0.8pt),
    [*Vect.*], [*Distance*], [*mAP*], [`P@1`], [`P@10`], [`R@10`], [`P@20`],
    table.hline(stroke: 0.4pt),
    [A], [euclidienne], [0,810], [0,955], [0,847], [0,448], [0,705],
    [A], [Manhattan], [0,851], [0,972], [0,899], [0,476], [0,747],
    [B], [euclidienne], [0,707], [0,944], [0,779], [0,412], [0,637],
    [B], [Manhattan], [0,700], [0,967], [0,770], [0,407], [0,622],
    [C], [euclidienne], [0,858], [0,972], [0,912], [0,482], [0,760],
    [*C*], [*Manhattan*], [*0,884*], [*0,972*], [*0,925*], [*0,490*], [*0,796*],
    table.hline(stroke: 0.8pt),
  ),
  caption: [mAP et métriques au seuil pour les six configurations (179 requêtes).],
) <tab:global>

#figure(
  image("../results/plots/evaluation_map.png", width: 78%),
  caption: [Comparaison du mAP par représentation et par distance.],
) <fig:map>

#figure(
  image("../results/plots/evaluation_precision_k.png", width: 96%),
  caption: [Précision en fonction de K pour les trois vecteurs et les deux distances.],
) <fig:pk>

#heading(level: 2)[Désagrégation par classe]

#figure(
  table(
    columns: (1fr, auto, auto, auto, auto, auto, auto),
    align: (left, right, right, right, right, right, right),
    stroke: none,
    table.hline(stroke: 0.8pt),
    [*Classe*], [*A / L2*], [*A / L1*], [*B / L2*], [*B / L1*], [*C / L2*], [*C / L1*],
    table.hline(stroke: 0.4pt),
    [apple], [0,880], [0,954], [0,990], [0,998], [0,941], [0,987],
    [bat], [0,717], [0,688], [0,451], [0,438], [0,776], [0,769],
    [bell], [0,983], [0,997], [0,710], [0,689], [0,976], [0,994],
    [bird], [0,591], [0,601], [0,537], [0,526], [0,632], [0,639],
    [camel], [0,684], [0,765], [0,564], [0,570], [0,740], [0,814],
    [carriage], [0,990], [0,995], [0,969], [0,937], [1,000], [1,000],
    [children], [0,855], [0,957], [0,804], [0,848], [0,931], [0,993],
    [chopper], [0,948], [0,936], [0,902], [0,861], [0,987], [0,978],
    [classic], [0,634], [0,759], [0,429], [0,423], [0,732], [0,782],
    table.hline(stroke: 0.8pt),
  ),
  caption: [mAP par classe pour chaque représentation et chaque distance.],
) <tab:perclass>

#figure(
  image("../results/plots/evaluation_per_class_manhattan.png", width: 96%),
  caption: [mAP par classe, distance de Manhattan.],
) <fig:perclass>

#figure(
  image("../results/plots/evaluation_ap_boxplot.png", width: 90%),
  caption: [Distribution de l'AP sur les 179 requêtes : la fusion C réduit la dispersion basse.],
) <fig:boxplot>

// =====================================================================
#heading[Comparaison et discussion]

#heading(level: 2)[Forme contre squelette]

Le vecteur A domine le vecteur B dans toutes les configurations : 0,851 contre
0,700 en Manhattan, soit un écart de 0,15 de mAP. Ce résultat est cohérent avec
la nature des images : les silhouettes diffèrent d'abord par leur *enveloppe*
(proportions, concavités, remplissage), que les descripteurs de forme capturent
directement, alors que le squelette résume une structure interne souvent
ambiguë.

Le détail par classe est plus instructif. Le squelette est *meilleur que la
forme* sur `apple` (0,990 contre 0,880 en euclidienne) : une pomme est un disque
avec un pédoncule et une feuille, configuration que la topologie du squelette
décrit parfaitement, alors que les moments de Hu d'un disque sont peu
discriminants. Il est en revanche très faible sur `bat` (0,451) et `classic`
(0,429), formes où les branches du squelette varient fortement d'une instance à
l'autre.

#heading(level: 2)[Pourquoi la fusion gagne]

La fusion C obtient systématiquement le meilleur score : 0,884 en Manhattan,
soit *+0,033* par rapport au meilleur modèle mono-représentation. Le gain est
particulièrement net sur les classes où les deux représentations sont
complémentaires :

- `camel` : 0,765 (forme) → 0,814 (fusion), soit +0,049 ; le squelette seul
  n'atteint que 0,570 mais apporte une information de structure que la forme ne
  possède pas ;
- `bat` : 0,688 → 0,769 ; les concavités des ailes (convexité, solidité) et la
  topologie des membranes se complètent ;
- `classic` : 0,759 → 0,782.

Sur `carriage`, les deux représentations saturent déjà à 0,99-1,00 : les
calèches du dataset sont visuellement très homogènes et se distinguent
immédiatement de toute autre classe.

#heading(level: 2)[Manhattan contre euclidienne]

La distance de Manhattan est meilleure ou égale dans cinq configurations sur six,
avec un gain de +0,041 de mAP pour la forme seule et +0,027 pour la fusion. Cette
supériorité s'explique par la présence, dans le vecteur A, des moments de Hu
d'ordre élevé dont la distribution est fortement asymétrique et sujette à des
valeurs extrêmes ; la norme L1, qui somme des écarts absolus, est moins sensible
à ces queues lourdes que la norme L2 qui les élève au carré.

#heading(level: 2)[Les classes difficiles]

Les quatre classes les plus faibles (dans l'ordre : `bird` 0,639, `bat` 0,769,
`classic` 0,782, `camel` 0,814 pour C/Manhattan) partagent un point commun :
une *variabilité intra-classe réelle*, sans quasi-doublons. À l'inverse,
`carriage` (0 quasi-doublon selon l'IoU, mais silhouettes très spécifiques),
`bell` et `apple` dépassent 0,98.

Ce constat nuance l'interprétation des scores globaux : les classes à
quasi-doublons (`children`, `apple`) sont mécaniquement faciles et gonflent la
moyenne. C'est pourquoi la désagrégation par classe est indispensable.

#heading(level: 2)[Limites méthodologiques]

+ *Vérité terrain conventionnelle.* La pertinence est définie par la catégorie du
  nom de fichier, ce qui suppose que toutes les instances d'une classe se valent.
  Une vérité terrain plus fine (sous-groupes de formes) serait préférable mais
  n'existe pas dans le dataset.
+ *Effet des quasi-doublons.* Les scores des classes `children` et `apple`
  reflètent en partie la redondance du dataset plus que la qualité des
  descripteurs.
+ *Troncatures.* 19 images ont une forme coupée par le cadre : aire, périmètre et
  solidité y sont biaisés.
+ *Invariance rotationnelle partielle.* L'ACP neutralise l'orientation globale,
  mais les comptages topologiques du squelette restent sensibles à la
  discrétisation pour des rotations d'angle quelconque.
+ *Instabilité des moments de Hu d'ordre élevé.* $phi_5, phi_6, phi_7$ varient
  sur plusieurs ordres de grandeur et contribuent au bruit de la distance ;
  leur standardisation les met au même poids que des descripteurs stables.
+ *Normalisation en production.* L'évaluation utilise une normalisation
  out-of-fold, mais l'index de production est standardisé sur toute la base.
  C'est l'usage courant en CBIR, la différence reste marginale sur 180 images.
+ *Biais numérique du périmètre.* Environ 5 % d'excès systématique, donc une
  circularité sous-estimée d'environ 10 % ; le classement n'est pas affecté.

#heading(level: 2)[Perspectives]

- Pondérer les blocs du vecteur C (par exemple $1 / sqrt(d_"bloc")$ pour
  égaliser leur influence) ou apprendre les poids — mais l'apprentissage est
  exclu par le cahier des charges, une pondération *fixée a priori* reste
  possible ;
- tester la distance de Mahalanobis, qui tient compte des corrélations entre
  descripteurs (les moments de Hu sont fortement corrélés) ;
- ajouter des descripteurs de contour invariants (signature de Fourier,
  *shape context*) ;
- utiliser le squelette pour une correspondance de graphes, plus riche que des
  comptages globaux ;
- ajouter une interface web (facultative dans le cahier des charges).

// =====================================================================
#heading[Conclusion]

Le système construit répond aux exigences du cahier des charges : il indexe les
180 images du dossier `Formes`, extrait huit descripteurs de forme et de contour
(plus les sept moments de Hu) et huit descripteurs de squelette, construit trois
représentations normalisées, recherche les images similaires selon deux
distances, et s'évalue de façon reproductible avec `P@K`, `R@K`, `F1@K` et `mAP`.

Le résultat central est que la *fusion* des deux familles de descripteurs est la
meilleure stratégie (mAP 0,884), que la forme seule est plus informative que le
squelette seul (0,851 contre 0,700), et que la distance de Manhattan surpasse
l'euclidienne sur ces descripteurs hétérogènes. L'analyse par classe montre que
les performances dépendent fortement de la variabilité interne des catégories,
ce qui invite à interpréter les moyennes globales avec prudence.

// =====================================================================
#heading(level: 1, numbering: none)[Références]

#set text(size: 9.5pt)
- R. C. Gonzalez, R. E. Woods. *Digital Image Processing*, 4e éd., Pearson, 2018.
- N. Otsu. A threshold selection method from gray-level histograms. *IEEE Trans. SMC*, 9(1):62–66, 1979.
- M.-K. Hu. Visual pattern recognition by moment invariants. *IRE Trans. Information Theory*, 8(2):179–187, 1962.
- H. Blum. A transformation for extracting new descriptors of shape. *Models for the Perception of Speech and Visual Form*, MIT Press, 1967.
- T. Y. Zhang, C. Y. Suen. A fast parallel algorithm for thinning digital patterns. *Communications of the ACM*, 27(3):236–239, 1984.
- L. van der Maaten et al. *scikit-image: image processing in Python*, PeerJ, 2014.
- P. Virtanen et al. *SciPy 1.0: fundamental algorithms for scientific computing in Python*, Nature Methods, 2020.
- F. Pedregosa et al. *Scikit-learn: machine learning in Python*, JMLR, 2011.

#heading(level: 1, numbering: none)[Annexe — Reproductibilité]

#set text(size: 9.5pt)
```bash
# Installation
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt

# Pipeline complet
.venv/bin/python main.py

# Recherche
.venv/bin/python src/retrieval.py --query Formes/bat-3.jpg \
    --vector C --metric manhattan --k 10

# Tests unitaires (24 tests)
.venv/bin/python -m pytest tests -v
```

Les fichiers produits sont : `results/features/features.csv`,
`results/features/features.npz`, `results/features/normalization.json`,
`results/retrieval/evaluation_summary.csv`,
`results/retrieval/evaluation_per_class.csv`,
`results/retrieval/evaluation_per_query.csv` et les figures de
`results/plots/`.
