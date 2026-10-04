# `pymiam.TODOconvert_from27_to_3.local_orientations` — API

Contrat **figé** du port Python 3 + numba (jalon A). L'équipe de tests code
dessus. Toute modification de ce document est un changement d'API et doit être
validée explicitement.

Port de `pymiam/TODOconvert_from27_to_3/local_orientations.py`, qui était
Python 2 + `weave` (mort : dernière version 0.53.11, aucun support
py3.12+/Windows). Le fichier d'origine est identique octet pour octet à
`.../python27/local-directions/directional_analysis_shared_array_1.0.py`
(sha256 `91d71566…5353`), qui sert d'oracle.

---

## 1. Import

```python
from pymiam.TODOconvert_from27_to_3.local_orientations import local_orientation_field
```

Le module s'importe sans `cupy`, `vtk`, `mayavi`, `h5py`, `SimpleITK` ni
`weave`. Aucune dépendance optionnelle n'est importée au niveau module.

---

## 2. `local_orientation_field` — API principale (figée)

```python
def local_orientation_field(
    img,                        # ndarray uint8 3D. fond=0, objet>0
    list_of_coords=None,        # iterable de (i,j,k), ou "auto". None/"auto" -> voxels où img>0
    rank=2,                     # 0=plus petite val propre, 1=intermediaire, 2=PLUS GRANDE
    radius="length",            # 'average'|'eigenval'|'length'|'anisotropy'
    n_dir=2,
    smooth=False,
    smoothsize=1,
    parallel=True,
    smooth_iter=1,              # passes du lissage du champ vectoriel
    dtype=np.float32,           # dtype de STOCKAGE ; arithmétique float64
)  # -> (x, y, z, scalars)
```

### Paramètres

| Paramètre | Type | Défaut | Sens |
|---|---|---|---|
| `img` | `ndarray` 3D | — | fond = 0, objet > 0. `uint8` attendu mais tout dtype entier/flottant est accepté (le test d'appartenance à l'objet est `img > 0`). Must être C-contigu **en sortie** ; l'entrée est rendue C-contiguë si besoin. |
| `list_of_coords` | `iterable` de `(i, j, k)`, `None` ou `"auto"` | `None` | Voxoels à traiter. `None` **et** la chaîne `"auto"` → tous les voxels `img > 0`. Accepte un `ndarray`, une liste de tuples, une liste de listes, un générateur. Toute autre chaîne lève une `ValueError`. **Les voxels absents de cette liste restent à 0 dans les quatre tableaux de sortie.** |
| `rank` | `int` ∈ {0,1,2} | `2` | Rang du **vecteur** propre écrit dans `x/y/z`, **et le seul bouton « quel axe »** — y compris pour les modes de rayon. `ValueError` sinon. |
| `radius` | `str` | `"length"` | Grandeur écrite dans `scalars`. Voir §3. |
| `n_dir` | `int` | `2` | Découpe de chaque axe en `2n+1` points, soit `[(2n+1)³ − (2n−1)³]/2` directions : `n=1` → 13, `n=2` → 49, `n=3` → 109. |
| `smooth` | `bool` | `False` | Lisse le champ vectoriel (voir §4) et applique la règle de recalcul de §4.7. |
| `smoothsize` | `int` | `1` | Rayon du filtre de lissage. `1` → 3×3×3. |
| `parallel` | `bool` | `True` | `True` → `prange` (20 threads, mémoire partagée). `False` → boucle sérieuse. Les deux donnent **le même résultat bit à bit**, lissage compris (mesuré, §4.3). |
| `smooth_iter` | `int` ≥ 1 | `1` | Nombre de passes du lissage du champ vectoriel. Ignoré si `smooth=False`. §4. |
| `dtype` | `np.float32` \| `np.float64` | `np.float32` | **dtype de stockage** des quatre tableaux et du snapshot de double tampon. L'arithmétique interne reste float64 dans les deux cas. §8. |

### Retours

Quatre `ndarray` **C-order**, de forme `img.shape`, alloués et initialisés à `0`,
de dtype `dtype` :

- `x`, `y`, `z` : composantes du vecteur propre de rang `rank`. Le vecteur est
  **unitaire** (`|v| = 1` à 1 ulp près) partout où le voxel a été traité, en
  `float32` comme en `float64` (mesuré : `|v|` min = max = 1.000000000 sur le
  volume de test).
- `scalars` : le scalaire du mode `radius`.

`img` n'est jamais modifié.

### Lève

- `ValueError` si `rank ∉ {0,1,2}`, si `radius` est inconnu ou supprimé
  (§3), si `img.ndim != 3`, si `dtype` n'est ni `np.float32` ni `np.float64`,
  ou si `smooth=True` et `smooth_iter < 1`.
- `TypeError` si `smooth_radius_mode` est fourni (§4.7), ou si un argument
  inattendu est passé.
- `RuntimeWarning` si `smooth=True` avec un mode de **tenseur** (§3.3).

---

## 3. Modes `radius` — 4 grandeurs, 1 bouton d'axe

| `radius` | Grandeur calculée | `rank` respecté ? |
|---|---|---|
| `"length"` | demi-distance moyenne le long de **`u_rank`** : marche sur `u_rank`, `d = (l₊ + l₋)/2` | **oui** |
| `"average"` | rayon moyen d'Altendorf : demi-corde **projétée sur le plan perpendiculaire à `u_rank`** | **oui** |
| `"eigenval"` | `λ_rank` | **oui** |
| `"anisotropy"` | `(λ₂ − λ₁)/(λ₂ + λ₁)`, sans dimension | sans objet (indépendant de `rank`) |

où `u_rank` est le **vecteur** propre de rang `rank` — celui qui est écrit dans
`x/y/z`. `scalars` et le champ vecteur ne peuvent donc plus diverger.

### 3.1 L'argument de simplification

Avant ce refactor, `radius` avait **six** modes et **ignorait `rank`** pour
quatre d'entre eux, avec des indices codés en dur :

| ancien mode | direction de la marche | vrai equivalent |
|---|---|---|
| `"min"` | `eigenvec[:, 0]` | `rank=0, radius="length"` |
| `"max"` | `eigenvec[:, 1]` | `rank=1, radius="length"` |
| `"length"` | `eigenvec[:, 2]` | `rank=2, radius="length"` |
| `"average"` | `eigenvec[:, 2]`, puis rayon moyen | `rank=2, radius="average"` |

`min`, `max` et `length` étaient **le même algorithme** (`_march_half_chords`
puis `(l₊+l₋)/2`) appliqué à un axe différent. Ce n'étaient pas trois modes :
c'étaient **trois valeurs de `rank` déguisées en trois modes**. Et la
conséquence était quietly incohérente : avec `rank=0` et `radius="length"`,
`x/y/z` contenait le vecteur 0 et `scalars` mesurait la longueur le long du
vecteur 2.

Désormais `rank` est le seul bouton « quel axe » et le mode ne dit plus que
**quelle grandeur**. C'est aussi ce qui supprime le piege de vocabulaire :
`smooth_radius_mode="maxlength"` (le plus long des deux **côtés** de la corde)
et `radius="max"` (l'axe de valeur propre intermédiaire) portaient le même mot
pour deux choses sans rapport. Le silence y était le pire choix : un
utilisateur qui écrivait `radius="max"` croyait avoir changé d'axe alors
qu'il obtenait exactement le même champ.

### 3.2 Ce qui a été supprimé, et l'erreur levée à la place

| valeur | erreur | message |
|---|---|---|
| `radius="min"` | `ValueError` | propose `radius='length', rank=0` |
| `radius="max"` | `ValueError` | propose `radius='length', rank=1` |
| `radius="maxlength"` | `ValueError` | **aucun équivalent** : le plus long des deux **côtés** de la corde n'est pas un axe. Propose `rank=0`/`rank=1` *si l'intention était un axe*. |
| `radius="minlength"` | `ValueError` | idem, côté le plus court |
| `smooth_radius_mode=…` | `TypeError` | nomme le paramètre et donne la table de correspondance (§4.7) |

Les deux derniers **ne sont pas** traduits en `min`/`max` : ce serait un
contresens. `maxlength` prenait `max(l₊, l₋)` — une **longueur de segment**.
Dans un volume anisotrope, « le plus petit axe » et « le côté le plus court »
n'ont aucun rapport, et les mapper ensemble aurait produit un résultat
silencieusement faux.

**Aucun de ces cas n'est silencieux.** Chacun a son propre message, et le
message contient l'action à mener.

### 3.3 `RuntimeWarning` : lisser avec un mode de tenseur

Le lissage lisse le **champ de directions**, pas le tenseur d'orientation.
Donc un mode de tenseur n'est pas recalculé (§4.7) et, avec `smooth=True`, le
champ scalaire reste **exactement** inchange : `smooth` n'agit plus que sur
`x/y/z`. Demande valide, mais presque toujours un contresens — l'utilisateur
doit l'apprendre, pas le deviner.

`local_orientation_field` émet donc un `RuntimeWarning` :

> `radius='eigenval'` est une valeur propre du tenseur d'orientation, pas une
> longueur : le lissage lisse le champ de DIRECTIONS, pas le tenseur
> d'orientation, donc il ne peut pas recalculer ce scalaire. La valeur de la
> première passe est conservée telle quelle, et `smooth=True` n'agit alors que
> sur le champ vecteur x/y/z. Utilisez `radius='length'` ou `radius='average'`
> pour que le lissage agisse aussi sur le champ scalaire.

(`radius='anisotropy'` dit « un rapport de valeurs propres du tenseur
d'orientation, pas une longueur » — le texte est adapté par mode.)

Propriétés, toutes mesurées :

| propriété | pourquoi / mesure |
|---|---|
| **une seule fois par appel** | émis en Python, **hors du kernel**. Dans `_smooth_scalar_impl` il serait déclenché une fois par voxel, donc **78 722 fois** sur le volume de référence. Mesuré : 1 warning pour 64, 1 000, 4 096 et 10 648 voxels — le compteur ne dépend pas du volume. |
| `stacklevel=2` | pointe vers la **ligne de l'appelant**, pas vers l'intérieur de la fonction (mesuré : `filename` = le fichier de l'appelant). |
| absent si `smooth=False` | aucun warning pour `eigenval`/`anisotropy` sans lissage. |
| absent pour `length`/`average` | ce sont les modes géométriques, ceux qu'on veut. |
| absent si le mode est invalide | `_check_radius` lève la `ValueError` **avant** tout warning : `'inconnu'`, `'min'`, `'max'`, `'maxlength'` → `ValueError` et **0 warning**. |

Attrapable par `pytest.warns(RuntimeWarning)`. Deux appels successifs en
émettent **deux** : il n'y a pas de déduplication globale, la déduplication
native de Python ne s'applique qu'au mode d'affichage `default`.

---

## 4. Lissage (`smooth=True`) — Jacobi à double tampon

### 4.1 Ce que le py2 faisait, et pourquoi c'était inexploitable

`local_smooth` du py2 faisait **une seule passe de Gauss-Seidel** : pour chaque
voxel il lisait `x/y/z` chez ses voisins **pendant** qu'il réécrivait
`x[ci,cj,ck]`. Le résultat dépendait donc du fil qui touchait quel voxel en
premier. Deux conséquences mesurées :

- `VEC-R2` et `VEC-R2-SMOOTHED` diffèrent (c'est le but), mais le résultat
  **variait aussi d'un `parallel=True` à l'autre** ;
- en py2, l'ordre venait d'un `multiprocessing.Pool.map` sur des tranches non
  ordonnées, donc même le py2 n'était pas reproductible.

### 4.2 La méthode : deux étages, séparés par une barrière implicite

La passe unique est découpée en deux `prange`, la fin de l'un servant de
barrière entre les deux.

**Étage 1 — champ vectoriel lissé** (`_smooth_field_impl`). Pour chaque voxel,
lit **uniquement** le voisinage dans un instantané gelé `x0/y0/z0`, accumule
les vecteurs **opposés** si leur produit scalaire avec la moyenne courante est
négatif (règle du py2, conservée telle quelle), normalise, et écrit dans
`x1/y1/z1`. Lecture et écriture ne se recouvrent jamais : **l'ordre de
traitement est impossible d'influencer le résultat, par construction**, sans
avoir à sérialiser quoi que ce soit.

**Étage 2 — scalaire** (`_smooth_scalar_impl`). Pour chaque voxel, lit **son
propre** vecteur lisse `x1[ci,cj,ck]` et l'image, fait la marche, écrit
`scalars[ci,cj,ck]`. Vérifié sur le code d'origine : cet étage ne fait
**aucune lecture croisée** entre voxels (il ne lit que `x[ci,cj,ck]` et
`scalars[ci,cj,ck]`, son propre voxel, et `img` qui n'est jamais écrit). Il
était donc déjà déterministe ; c'est l'étage 1 qui était en cause.

Le stage 1 accumule en **float64** même quand le tampon est float32 : la
lecture fait `np.float64(x0[i,j,k])` explicitement.

### 4.3 Déterminisme — mesuré, pas supposé

Volume de test **non trivial** : 52³, deux familles de grains cylindriques
d'axes **opposés** `(1,1,0)/√2` et `(0,1,1)/√2` séparés par une frontière
oblique, plus un cylindre plein oblique — 41.5 % de remplissage, **58 390
voxels traités**. Un cube uniforme aurait donné un tenseur isotrope, donc des
voisins alignés, et n'aurait rien prouvé.

Le test n'est pas trivial, mesuré :

| | valeur |
|---|---|
| `max|smooth − non_smooth|` sur `x`, `y`, `z` | **2**, **2**, **1.9734** |
| `max|smooth − non_smooth|` sur `scalars` | **33.0571** |
| `\|cos\|` moyen entre champ lisse et non lisse | **0.963318225** |
| voxels dont la direction change de plus de 1° | **49 704 / 58 390** (iter 1), **52 455 / 58 390** (iter 2 et 3) |
| écart-type du `x+y+z` du champ non lisse (0 = isotrope) | **0.9208** |

**42 comparaisons, toutes strictement identiques** (`np.array_equal` +
égalité octet pour octet des 4 tableaux, donc `==` et non `allclose`) :

| variable | valeurs testées |
|---|---|
| `parallel` | `True` / `False` |
| `NUMBA_NUM_THREADS` (processus séparés) | 1, 2, 5, 20 |
| répétabilité | 2 runs successifs à `parallel=True`, 2 runs à `parallel=False` |
| `smooth_iter` | **1, 2, 3** |
| `dtype` | `float32`, `float64` |

Par configuration : **58 390 voxels comparés sur l'objet** (140 608 voxels du
volume, 562 432 éléments sur les 4 champs), **0 écart**, `octets
identiques = True`. Référence prise en `parallel=False`, `NUMBA_NUM_THREADS=1`.

Le gain `prange` est intact après le changement : 52³, `n_dir=2`, lissage
inclus, meilleur de 3 runs — `parallel=False` 0.5985 s / `parallel=True`
0.0679 s ⇒ **8.82×** en float32, 0.6007 s / 0.0814 s ⇒ **7.38×** en float64.

### 4.4 `smooth_iter`

`local_orientation_field` a un paramètre `smooth_iter: int = 1`.

**Pourquoi il existe.** Le Gauss-Seidel propageait l'information à travers tout
le domaine en une seule passe : le voxel *N* recevait l'information déjà
lissée de ses voisins, qui l'avaient eux-mêmes reçue de *leurs* voisins. En
une passe de Jacobi, un voxel ne voit que les valeurs **non lissées** de ses
voisins. Avec `smoothsize=1` (3×3×3) l'écart est négligeable ; si la portée
large du Gauss-Seidel compte, `smooth_iter` est le réglage honnête pour s'en
rapprocher.

**Ce qu'on ne fait pas.** On n'itère pas jusqu'à la convergence : le py2
faisait **une seule passe**, ce n'est pas une résolution d'équation. Le
défaut reste `1`. `smooth_iter < 1` avec `smooth=True` lève une
`ValueError`.

**Implémentation.** Ping-pong : l'itération *k* lit le tampon *A* et écrit le
tampon *B*, l'itération *k+1* inverse. Les deux tampons sont initialisés par
copie de l'état d'origine, pour que les voxels absents de `list_of_coords`
—soi non écrits par l'étage 1— restent à 0 dans les deux. Le résultat est lu
depuis le tampon d'écriture de la dernière itération ; la parité de
`smooth_iter` décide du tampon, jamais du résultat (mesuré, §4.3).

### 4.5 Coût mémoire — mesuré

Le pic est atteint pendant l'étage 1 : 4 volumes de sortie + 3 volumes de
snapshot.

| volume | dtype | 4 sorties | snapshot (3) | pic | octets/voxel au pic |
|---|---|---|---|---|---|
| 100³ | `float32` | 15.26 Mo | 11.44 Mo | **26.70 Mo** | **28** |
| 100³ | `float64` | 30.52 Mo | 22.89 Mo | **53.41 Mo** | **56** |
| 512³ | `float32` | 2048 Mo | 1536 Mo | **3584 Mo = 3.50 Gio** | **28** |
| 512³ | `float64` | 4096 Mo | 3072 Mo | **7168 Mo = 7.00 Gio** | **56** |

Contrôle sur le volume réel 100³ : `sum(o.nbytes for o in sortie)` = **16.19
MiB** en float32, **32.39 MiB** en float64 (4 × 102³ × 4 et × 8 octets).

C'est **le prix de la reproductibilité** : 28 octets/voxel au pic au lieu de
56, soit 3.5 Gio au lieu de 7 Gio en 512³. Sans double tampon, il n'y aurait
pas de reproductibilité (§4.6).

### 4.6 Alternatives écartées, et pourquoi

- **Forcer l'ordre de parcours (scan sérial).** Déterministe, oui, mais ça
  détruit le gain `prange` de 8.82× exactement là où il compte. Le double
  tampon rend la contrainte inutile.
- **Coloration / wavefront.** Nécessaire uniquement pour des mises à jour
  **en place** : on ne peut parager que les voxels qui ne sont pas voisins.
  Le double tampon supprime le besoin de parager, donc supprime le surcoût de
  `#couleurs` passes. Surenchantissement.
- **Gauss-Seidel « ordonné » par numbering des threads** (Orders-of-Apply).
  Fonctionnel en théorie, mais ça repousse la complexité — et un invariant
  difficile à garantir — dans un code dont personne ne:mainiendra la garantie.

### 4.7 Règle de recalcul de `scalars` (remplace `smooth_radius_mode`)

**Il n'y a plus de `smooth_radius_mode`.** C'est le mode `radius` qui
s'applique aux **deux** passes, avant et après lissage. La règle est inscrite
dans le mode lui-même, donc il n'y a plus de second bouton qui puisse en
contredire un.

Le lissage lisse le **champ de directions**, pas le **tenseur
d'orientation**. D'où :

| famille | modes | `scalars` après lissage | pourquoi |
|---|---|---|---|
| **géométrique** | `length`, `average` | **recalculé** sur la direction lissée | c'est la seule grandeur qui soit fonction de la direction ; la recalculer est le seul choix cohérent |
| **de tenseur** | `eigenval`, `anisotropy` | **conservé** tel quel | fonction des valeurs propres ; il n'existe aucun « tenseur lissé » dans ce pipeline, donc le recalculer supposerait une grandeur qui n'a pas de sens |

Conséquence d'usage : **avec un mode de tenseur, `smooth=True` ne change que
`x/y/z`**. `local_orientation_field` émet un `RuntimeWarning` pour le dire —
voir §3.3.

Correspondances avec l'ancien `smooth_radius_mode` :

| ancien `smooth_radius_mode` | ancien `scalars` | nouvel équivalent | vérifier |
|---|---|---|---|
| `"length"` | `(l₊+l₋)/2` le long du vecteur lissé | `radius="length"` | **bit à bit identique** (mesuré) |
| `"radius"` | rayon moyen d'Altendorf autour du vecteur lissé | `radius="average"` | **bit à bit identique** (mesuré) |
| `"no"` | valeur de la première passe | `radius="eigenval"` ou `"anisotropy"` | **bit à bit identique** (mesuré) |
| `"maxlength"` | `max(l₊, l₋)` | **aucun** | `ValueError` — c'est une longueur de segment, pas un axe (§3.2) |
| `"minlength"` | `min(l₊, l₋)` | **aucun** | `ValueError` — idem |

Passer `smooth_radius_mode=…` lève une **`TypeError`** qui nomme le paramètre
et reproduit ce tableau. C'est une `TypeError` et non une `ValueError` parce
que le paramètre lui-même a disparu : le problème est le mot-clé, pas sa
valeur.

L'ancienne branche `"no"` était, dans le py2, `dist = d[c]` où `d`
n'existait pas → `NameError`. Elle est interprétée ici comme « conserver le
scalaire de l'étape précédente », ce que confirme l'aide de `--smoothmode`
(`'no': return the value computed in previous step`) et le fichier py2 voisin
`orientations.py`, où la branche a disparu et l'écriture de `scalars` est
devenue conditionnelle.

### 4.8 Un défaut conservé : division par zéro

Si toute la fenêtre `(2·smoothsize+1)³` d'un voxel est à zéro (ou porte des
vecteurs nuls), `nrm == 0` et l'étage 1 écrit `0/0` ⇒ **NaN**. Le py2 ne le
protégeait pas non plus ; corriger serait un changement de sortie, donc un
chantier séparé. Aucun NaN n'a été observé sur le volume de test (58 390
voxels) ni sur le golden 100³ (78 722 voxels), dans les 6 configurations de
`smooth_iter`/`dtype` testées.

---

## 5. Aides publiques

### `directions_endpoints(n) -> list[tuple[float, float, float]]`

Jeu de `n` directions **unitaires**, demi-sphère complète, trié comme dans le
py2. `n=2` → 49 directions. Les `n`returned sont les representatives
"positives" ; les `n` autres, utils au tenseur, sont leurs opposés (§6).

### `angle_projection(i, n) -> float`

Projection de l'indice `i` sur `[-1, 1]` pour une découpe en `2n+1` points.

### `orientation_tensor(data) -> (eigenval, eigenvec)`

Tenseur d'orientation `M = (1/N) Σ vᵢ⊗vᵢ` pour `data` de forme `(N, 3)`,
puis diagonalisation. Renvoie les **valeurs propres triées en ordre croissant**
et la matrice des **vecteurs propres en colonnes** (`eigenvec[:, k]` =
vecteur propre de `eigenval[k]`).

Utilise `np.linalg.eigh`. Le py2 d'origine utilisait `np.linalg.eig`, le
solveur général, qui renvoie des vecteurs **complexes** pour une matrice
symétrique ; le `astype(np.float64)` qui suivait tronquait silencieusement la
partie imaginaire. `eigh` est correct, réellement réel et plus rapide. Mesuré
sur le tenseur réel : écart entre `eig` et `eigh` sur les **valeurs propres**
= 1.4e-14 (cible 1e-12). Les **vecteurs** peuvent tourner à l'intérieur d'un
sous-espace dégénéré et leur **signe est indeterminé** — ce n'est pas une
erreur, ne pas le tester à l'égalité.

### `compute_half_chords(coords, img, vectors, limit=0.0) -> ndarray (2n, 3)`

Demi-cordes pour **un** voxel et un jeu de directions. Les lignes `n..2n-1`
sont les **opposées** des lignes `0..n-1` (antisymétrie du py2).

> **Changement de signature** par rapport au py2 : la fonction renvoyait le
> tableau fourni par l'appelant qu'elle écrivait sur place, parce que le champ
> `multiprocessing` devait le partager entre workers. Ce mécanisme a disparu ;
> la fonction renvoie maintenant un tableau neuf.

### `compute_segment_length(img, vector, coords, limit=0.0) -> (float, float)`

Les deux demi-cordes le long d'un vecteur unique. Cas `n=1` de
`compute_half_chords`.

---

## 6. Détails numériques à connaître pour interpréter les résultats

- **Antisymétrie exploitée** : `half_chords[n:] = -half_chords[:n]`. Le tenseur
  est construit sur les `2n` lignes, comme dans le py2.
- **Deux `limit` distincts**, comme dans le py2 : `compute_half_chords` reçoit
  `2·max(img.shape)`, `compute_segment_length` reçoit `0.` (donc
  `max(img.shape)`). La marche est discrétisée par `nstep = round(max|d|)` :
  **`limit` change le résultat**, ce n'est pas un simple garde-fou.
- **`nstep`** : `round()` au sens C++ (0,5 s'écarté de zéro), pas le
  `round()` banker's de Python.
- **Échantillonnage par troncature** : le voxel échantillonné est
  `img[int(p0), int(p1), int(p2)]`, troncature vers zéro. La demi-corde est
  donc **discontinue** à 1 ulp près de la direction : si `stepsize` vaut
  `0.9999999999999999` au lieu de `1.0`, `int(p)` reste sur le voxel courant
  une étape de plus. Observé : sur un voxel de bord dont le vecteur propre est
  exactemen aligné sur un axe, deux LAPACK qui diffèrent de 1 ulp donnent
  `d = 0.5` ou `d = 1.5`. C'est la règle du py2 d'origine, pas un artefact du
  port. **À prendre en compte pour toute comparaison au golden en `rank=0/1`
  avec un mode géométrique** (`length`, `average`) — les anciens `min`/`max`
  étant précisément ces modes sur `u_0` / `u_1`.
- **Hors image** : une lecture hors de `img` vaut 0 (fond). Le C++ d'origine
  indexait sans contrôle de bornes.
- **Calculs géométriques en float64**, alors que le C++ d'origine utilisait
  `std::valarray<float>` (float32).
- **`fastmath=False`** sur tous les décorateurs numba : `fastmath` autorise
  LLVM à réordonner les opérations flottantes et casserait la reproductibilité.
- **`parallel=True` / `parallel=False` donnent le même résultat bit à bit**,
  première passe comme lissage, pour tout `smooth_iter` et les deux `dtype`
  (§4.3, 42 comparaisons, 0 écart).
- **Deux fonctions Python distinctes** pour `parallel=True` et
  `parallel=False`, et non un drapeau passé à `njit()` : la clé de cache de
  numba (`caching._index_key = (signature, magic_tuple(), hash(co_code))`) ne
  contient **pas** les options de compilation, donc un code objet partagé
  ferait relire à un run `parallel=False` la version déjà compilée en
  parallèle. Vérifié empiriquement.

---

## 7. Hors API : `docs/bench_local_orientations.py`

Outil de développement (n'est pas dans `pymiam`). Contient une **référence
Python/NumPy pure** du même algorithme de marche, la vérification croisée
numba ↔ référence, et le banc de mesure. `weave` ne tourne pas sous
Python 3.13 : il n'existe aucune baseline exécutable du code d'origine, la
référence Python est la seule baseline honnête.

```bash
python docs/bench_local_orientations.py --check   # vérification croisée
python docs/bench_local_orientations.py --bench   # banc de mesure
```

---

## 8. `dtype` : stockage float32, arithmétique float64

### 8.1 Le découpage

`local_orientation_field(..., dtype=np.float32)` (défaut) ou
`dtype=np.float64` ; tout autre dtype lève une `ValueError`.

- **Stockage** : `x`, `y`, `z`, `scalars` et le snapshot `x1/y1/z1` sont
  alloués dans `dtype`.
- **Arithmétique** : **float64 dans les deux cas** — pas de marche, tenseur
  d'orientation, `np.linalg.eigh`, accumulation de l'alignement par signe du
  lissage, tout est float64. Seul le *site d'écriture* caste, et il caste
  explicitement : `x[ci,cj,ck] = np.float64(vx)`, `ux = np.float64(x0[i,j,k])`.
  Le type ne se propage donc jamais depuis le tableau.

Pourquoi ne pas faire toute la géométrie en float32 : la marche ne consomme
pratiquement **aucune mémoire** — elle est fusionnée dans le kernel et
n'utilise que des variables locales. La qualification en float32 serait donc
payée pour un gain nul.

### 8.2 Les chiffres qui justifient le choix

Comparer float32 contre float64 **sur la marche de l'image de référence**
(100³, 78 722 voxels d'objet) :

| cas | marches | écart relatif moyen | écart relatif max | flips |
|---|---|---|---|---|
| directions génériques (98) | 372 000 | 1.14e-6 | **3.80e-6** | **0** |
| axes alignés (6), voxels de bord inclus | 18 000 | **0** | **0** | **0** |

Les axes alignés donnent un écart **exactement nul** : le pas vaut alors
`1.0`, représentable exactement dans les deux précisions. Le risque d'1 ulp
identifié précédemment (§6) ne vient donc **pas** de l'arithmétique
float32/float64, mais de la différence entre les vecteurs propres LAPACK numpy
et numba. Ce sont deux phénomènes distincts.

Ce que la mémoire occupe **réellement**, pendant le lissage uniquement, c'est
les tableaux : 28 octets/voxel au pic en float32 contre 56 en float64, soit
**3.50 Gio → 7.00 Gio** en 512³ (mesuré, §4.5).

### 8.3 Ce que le float32 change vraiment — mesuré

Écart entre le stockage float32 et float64, **mesuré sur le volume de référence**
(78 722 voxels, lissage `length`, `smooth_iter=1`) :

| champ | sans lissage | avec lissage |
|---|---|---|
| `x`, `y`, `z` — `max_rel` | 5.95e-8 / 5.91e-8 / 5.95e-8 | 5.08e-5 / 5.67e-5 / **5.03e-4** |
| `scalars` — `max_rel` | 5.88e-8 | 2.25e-6 |

`mean_rel` est de l'ordre de 2e-8 à 4e-8 partout : c'est de la quantification
float32, pas une divergence.

**Le piège, mesuré, et il est réel.** Sur le volume synthétique 52³,
**3 voxels sur 58 390** présentent un écart de `scalars` **supérieur à 0.25**,
c'est-à-dire **un pas de marche entier** (le pas de discrétisation vaut 0.5
dans la direction des axes). La cause n'est pas l'arrondi : c'est la
**discontinuité à 1 ulp de direction** de §6. Une composante quantifiée en
float32 suffit à franchir la frontière où `int(p)` change de voxel, donc la
marche s'arrête une étape plus tôt ou plus tard. Sur le golden 100³ ce
phénomène n'est **pas** apparu (0 voxel au-delà de 0.25, `max_rel` 5.9e-8),
mais il n'est pas garanti absent.

### 8.4 Marge de tolerance

La quantification de stockage float32 vaut **~6e-8 en relatif**. Les goldens
sont **déjà** stockés en float32 (§9.2), donc cette quantification est déjà
présente dans la référence : elle ne dégrade pas la comparaison au golden, elle
l'aligne. En revanche la tolérance relative `rtol = 1e-5` (harnais de test)
ne conserve plus que **~2,4 decades** de marge au lieu de ~2,9 face à une
erreur d'arrondi de 6e-8.

**Écart réel mesuré contre les goldens, et il est indépendant du dtype** :

| comparaison | `dtype=float64` | `dtype=float32` |
|---|---|---|
| `SCALAR-R2` : `n_bad` / `max_abs` / `max_rel` | 74 442 / 51.8325 / 79.2059 | **74 442 / 51.8325 / 79.2059** |
| `VEC-R2` : `mean\|cos\|` / `min\|cos\|` / `n<0.99` | 0.982193789 / 4.253e-5 / 16 003 | **0.982193789 / 4.253e-5 / 16 003** |

Les chiffres sont **identiques au bit** : le default float32 ne dégrade pas la
comparaison au golden. L'écart lui-même est **hérité du jalon A**, pas de ce
chantier, et il reste à expliquer par l'agent de non-régression. Caractérisation
(deux tests indépendants, sur le champ **non** lissé, 78 721 voxels) :

| tranche `\|cos\|` | n | `max\|Δ\|` scalaire | `\|Δ\|` moyen | ratio médian golden/nous |
|---|---|---|---|---|
| [0, 0.9) | 2 703 | 38.1854 | 4.47101 | 1.091825556 |
| [0.9, 0.99) | 13 300 | 51.8325 | 4.43480 | 1.041166274 |
| [0.99, 0.999) | 38 090 | 47.3604 | 3.87259 | 1.010101873 |
| [0.999, 0.9999) | 21 050 | 43.9902 | 2.41113 | 1.000000255 |
| [0.9999, 1.0001) | 3 578 | 39.0306 | 1.16882 | 1.000000022 |

Sur les 3 578 voxels où la direction est identique à 1e-4 près, le scalaire
diffère encore de `max 39.03`, `mean -0.0487`, `std 2.945`, et **1 655 de ces
3 578 écarts sont des multiples exacts de 0.5** (fréquences : 0.0 → 1 680
voxels, 0.5 → 747, 1.0 → 372, 1.5 → 193, 2.0 → 117). Autrement dit : même
direction, **nombre de pas de marche différent**. La divergence est donc dans la
**discrétisation de la marche**, pas dans l'algèbre linéaire — ce qui pointe
vers `limit` / `nstep` (§6), pas vers `eigh`.

---

## 9. `pymiam.io` — API unifiée vtk / hdf5 / npy

### 9.1 Contrat

```python
def read_image(path, dataset=None, dtype=None)          -> ndarray
def write_image(arr, path, dataset="data", dtype=None)  -> None
def read_scalar_field(path, dataset=None, dtype=None)   -> ndarray
def read_vector_field(path, dataset=None, dtype=None)   -> (x, y, z)
def write_vector_field(x, y, z, path, dataset="vectors", dtype=None) -> None

# champ + sidecar en une passe
def write_orientation_field(path, x, y, z, scalars, metadata=None,
                            vector_dataset="vectors",
                            scalar_dataset="scalars", dtype=None,
                            suffixes=("-vectors", "-scalars")) -> dict

# sidecar
METADATA_SCHEMA = "pymiam.run/1"
def build_run_metadata(parameters=None, input_path=None, input_array=None,
                       input_box=None, input_normalization="auto",
                       pad_before_compute=0, pad_value=0,
                       input_dtype=np.uint8, created_utc=None,
                       environment=None)               -> dict
def write_run_metadata(output_path, metadata)           -> chemin
def read_run_metadata(metadata_path)                   -> dict
def verify_run_metadata(metadata_path, input_path=None, strict=False,
                        output_paths=None)             -> dict
def metadata_path(output_path)                         -> chemin
def rebuild_input(metadata, input_path=None)            -> ndarray

# pieces du sidecar, reutilisables seules
def describe_environment()                             -> dict
def describe_input(path=None, array=None, box=None, normalization="auto",
                   pad_before_compute=0, pad_value=0, dtype=np.uint8) -> dict
def summarize_list_of_coords(list_of_coords)           -> "auto" | dict
def image_digest(arr)                                  -> hex
def sha256_file(path, chunk=1 << 20)                   -> hex

# recurrence d'entree
def resolve_binary_policy(img)                         -> str
def binarize(img, policy="auto")                       -> ndarray uint8
def pad_array(arr, pad=1, value=0)                     -> ndarray
def apply_box(arr, box)                                -> ndarray

# noms de fichiers
def safe_filename(text)                                -> str
def illegal_output_chars(path)                         -> (liste, disque)
```

`write_orientation_field` renvoie
`{"vector": chemin, "scalar": chemin, "metadata": chemin ou None}` ; en hdf5
`vector` et `scalar` désignent le **même** fichier. En `.vtk` / `.vti` /
`.npy`, deux fichiers : `<base>-vectors<ext>` et `<base>-scalars<ext>`.

Dispatch par extension :

| extension | lecture | écriture |
|---|---|---|
| `.vtk` | `vtkStructuredPointsReader` | `vtkStructuredPointsWriter`, **binaire** |
| `.vti` | `vtkXMLImageDataReader` | `vtkXMLImageDataWriter`, binaire |
| `.h5`, `.hdf5` | `h5py` | `h5py`, un dataset |
| `.npy` | `np.load(allow_pickle=False)` | `np.save(allow_pickle=False)` |

Extension inconnue ⇒ **`ValueError` listant les extensions acceptées**. Plus de
`print('Unrecognized file extension')` suivi d'un `UnboundLocalError` : c'est le
comportement de l'ancien fichier.

`SPACING`/`ORIGIN` sont ignorés en lecture et valent `(1,1,1)`/`(0,0,0)` en
écriture, comme partout dans pymiam (raison en voxels unitaires).

### 9.2 Le piège d'ordre

VTK stocke **x-fastest** (`p = i + nx*j + nx*ny*k`), numpy stocke **z-fastest**.
La conversion canonique, utilisée partout dans `pymiam.io`, est :

```python
# lecture
vtk_to_numpy(arr).reshape(dims[2], dims[1], dims[0]).transpose()
# écriture
arr.transpose().ravel()
```

Un mauvais ordre ne lève rien : on obtient un volume transposé, c'est-à-dire une
image **plausible mais fausse**.

Pour un champ vecteur, `VECTORS` est **entrelacé** — vtk rend un tableau
`(npoints, 3)` où la ligne `p` est le vecteur du point `p`. Ce n'est **pas** du
component-major. Traité comme `(3, npoints)`, on obtient sur le golden
`VEC-R2` un `|v|` moyen sur l'objet de **0.12642824649810791** au lieu de
**0.99998730421066284** (l'unique voxel à vecteur nul `(0, 17, 64)` explique
l'écart à 1 ; sur les voxels non nuls la moyenne vaut exactement 1).

Pour l'écriture d'un vecteur, la forme correcte est
`np.ascontiguousarray(np.stack([x, y, z], 0).transpose()).reshape(-1, 3)` :
le `transpose()` met l'axe composante en dernier, donc le `ravel` en ordre
C donne x-fastest puis composante, soit l'entrelacement VTK. *(Erreur
mesurée pendant le port : `np.ascontiguousarray(V.transpose(1,2,3,0))` donne
un ravel C-order de `(nx,ny,nz,3)`, donc **z**-fastest, et le round-trip
échoue sur 102 éléments sur 105.)*

**Round-trip vérifié, octet pour octet** : `write(read(f))` puis `read` redonne
exactement les mêmes octets. 40 combinaisons couvertes — scalaire `uint8`,
`float32`, `float64`, `int16` × `.vtk`, `.vti`, `.h5`, `.hdf5`, `.npy` ; vecteur
`float32` (le golden) et `float64` × les 5 extensions ; plus
golden → écriture → relecture pour les 8 combinaisons Scalaire/Vecteur × 4
formats.

Le résultat vtk est une **vue transposée** (non C-contigu) : c'est la
conversion canonique, sans copie. `np.ascontiguousarray` si un calcul en aval
l'exige.

### 9.3 Convention de champ vecteur — unique, jamais devinée

| format | vecteur | scalaire |
|---|---|---|
| hdf5 | un seul dataset `(3, nx, ny, nz)` | un dataset `(nx, ny, nz)` |
| npy | un seul tableau `(3, nx, ny, nz)` | un tableau `(nx, ny, nz)` |
| vtk | un `VECTORS` entrelace | un `SCALARS` |

`read_vector_field` **exige** cette forme. Sur hdf5/npy, un tableau qui n'est
pas 4D de première dimension 3 lève une `ValueError` qui nomme
`read_scalar_field` ; sur vtk, l'absence de `VECTORS` lève une `ValueError` qui
nomme `read_scalar_field`. `read_scalar_field` fait l'inverse. Rien n'est
deviné.

`dataset` ne sert qu'à hdf5. `dataset=None` signifie **« l'unique dataset du
fichier »** : si le fichier en contient plusieurs, une `ValueError` les liste.
L'ancien `load_hdf5` prenait « le premier dans l'ordre des clés », ce qui est
faux dès qu'un fichier en a deux, l'ordre des clés hdf5 n'étant pas l'ordre de
création. Sur `.npy`, passer `dataset` est une `ValueError` (un seul tableau
anonyme) ; sur `.npy` en écriture, `dataset` est ignoré.

Un scalaire 2D est promu en `(nx, ny, 1)` par `write_image` /
`write_vector_field`, comme le faisait l'ancien `save_image`.

### 9.4 `dtype` en IO

`dtype=None` (défaut) = le dtype du fichier en lecture, le dtype du tableau en
écriture. Sinon conversion explicite. C'est cohérent avec §8 : les goldens sont
déjà en float32, donc `read_scalar_field(..., dtype=np.float32)` est sans perte
sur eux.

### 9.5 Compatibilité ascendante — ce qui a été supprimé, et pourquoi

| élément | sort | pourquoi |
|---|---|---|
| `import scipy.misc` dans `vtk_to_png` | supprimé | `scipy.misc` retiré de scipy ≥ 1.12 (absent de 1.17). Il n'était de toute façon **pas utilisé** : seuls `vtk` et `PIL` l'étaient. `vtk_to_png` est réécrite sur `PIL` seul, et son bug `.replace("vti", "png")` dans la branche `.vtk` est corrigé. |
| `np.sctypeDict` (docstring de `load_raw`) | supprimé | supprimé dans numpy 2. Le corps de la fonction utilisait déjà `np.dtype`, qui reste valide. |
| `tvtk` dans `numpy_to_vtk` / `numpy_vector_field_to_vtk` | supprimé | non installé, sans Wheels Windows, non maintenu. Réécrit sur `vtk` + `vtk.util.numpy_support`. **Changement de type** : sans `filename`, ces fonctions renvoient un `vtk.vtkImageData` là où le py2 renvoyait un `tvtk.StructuredPoints`. |
| `h5py.File` laissé ouvert dans `load_hdf5` et `load_ma_from_hdf5` | corrigé | fuite de descripteur ; les deux sont passés en `with`. |
| « premier dataset dans l'ordre des clés » | corrigé | voir §9.3. |
| `print("OK")` à chaque appel de `vtk_to_numpy` | supprimé | des centaines de milliers de lignes sur un gros volume. |
| `print('Unrecognized file extension')` + `UnboundLocalError` | supprimé | voir §9.1. |
| chemin PIL de `open_image` / `save_image` | supprimé | plus de format « inconnu » silencieux ; `.png` passe par la nouvelle API explicite. |

Wrappers fins conservés : `open_image`, `save_image`, `vtk_file_to_numpy`,
`vtk_to_numpy`, `vtk_vectors_to_numpy`, `load_hdf5`, `save_as_hdf5`,
`numpy_to_vtk`, `numpy_vector_field_to_vtk`, `load_raw`, plus
`save_ma_as_hdf5` / `load_ma_from_hdf5`. `save_as_hdf5` **conserve** l'ajout
automatique de `.h5` quand le nom n'en a pas : `pymiam.analysis.granulo`
l'appelle avec `os.path.splitext(output)[0]`.

`load_raw` conserve son ordre **x-fastest** historique (mesuré : un tampon
écrit en ordre C numpy ne se relit pas avec ; il faut
`arr.transpose().ravel().tofile(...)`). C'est la convention VTK.

### 9.6 Typage vtk strict

`int64`, `uint64`, `complex128` sont **refusés** avec une `ValueError` nommant
les types acceptés : `numpy_support.get_vtk_array_type` mappe silencieusement
`complex128` sur `VTK_DOUBLE`, ce qui écrirait de la complexité en double sans
avertir. Acceptés : `uint8`, `int8`, `int16`, `uint16`, `int32`, `uint32`,
`float32`, `float64`.

Note d'octets : VTK 9.7 écrit un en-tête **5.1**, et `COLOR_SCALARS` pour un
`uint8` (au lieu de `SCALARS` en 4.0 dans les goldens py2). C'est le
comportement du writer de VTK lui-même ; le round-trip du tableau est exact,
les octets du fichier ne sont pas identiques à ceux des goldens.

---

## 10. État de la non-régression aux goldens

### 10.1 L'invariant du refactor `radius`, vérifié octet par octet

`rank=2`, `radius='length'`, `smooth=False`, sur `FILLED-PM5S-Etat0-100x100x100.vtk`
bordée d'un voxel puis recadrée (78 722 voxels). SHA256 de la **forme + dtype +
octets C-order**, avant et après le refactor :

| champ | `n_dir=3` (109 dir.) | `n_dir=2` (49 dir.) |
|---|---|---|
| `x` | `41204cdb…bf2c8f3` | `b24167b8…3bc3a4fd` |
| `y` | `d8c838b8…5c7bf7b48` | `2dec67ee…b608e18` |
| `z` | `999636e7…f842c9af9` | `472074679e…1693e3d` |
| `scalars` | `8ff77bce…92a65455` | `4dc4499f…f9fe85ff2` |

**Les 8 empreintes sont identiques avant et après**, aux deux `n_dir`.
Statistiques inchangées également : `scalars` min 0.0, max **55.989131927490234**,
moyenne 1.494038701057434, 0 NaN, 78 722 voxels non nuls.

C'est la conséquence attendue de §3 : avec `rank=2`, `length` marchait déjà
sur `eigenvec[:, 2]`.

Au-delà de cet invariant, la matrice avant/après donne **34 équivalences
scalaires et 23 équivalences complètes** (`x`, `y`, `z` **et** `scalars`),
**0 échec**, dont :

| après | avant | relation |
|---|---|---|
| `rank=0, radius='length'` | ancien `radius='min'` | **bit à bit identique** |
| `rank=1, radius='length'` | ancien `radius='max'` | **bit à bit identique** |
| `radius='length', smooth=True` | ancien `smooth_radius_mode='length'` | **bit à bit identique** |
| `radius='average', smooth=True` | ancien `smooth_radius_mode='radius'` | **bit à bit identique** |
| `radius='eigenval', smooth=True` | ancien `smooth_radius_mode='no'` | **bit à bit identique** |
| `radius='anisotropy', smooth=True` | ancien `smooth_radius_mode='no'` | **bit à bit identique** |

Et **4 changements deliberés**, tous confirmés : `radius='length'` et
`radius='average'` en `rank=0` et `rank=1` changent, parce qu'ils passent de
`u_2` codé en dur à `u_rank`. C'est le défaut corrigé, pas une régression.

Déterminisme du lissage, remesuré après refactor : **96 tableaux comparés**
(4 modes × `smooth_iter` ∈ {1,2,3} × 2 `dtype` × `parallel` × 2 runs) →
**0 divergence**, plus 4 comparaisons sans lissage. Gain `prange` intact :
**8,71×** (0.0886 s / 0.7716 s, 100³, `n_dir=2`, 20 threads) — ce qui prouve au
passage que l'entrée `parallel=False` n'est pas relire depuis le cache de
l'entrée `parallel=True`.

`average` respecte bien `rank`, croisé avec une **contre-référence Python pure**
(400 voxels réels, `dtype=float64`) : `max_rel` **4.4e-15** contre `u_0`,
**1.2e-14** contre `u_1`, **2.0e-14** contre `u_2`. Preuve négative : `u_2` ne
matche **pas** pour `rank=0` ni `rank=1`.

### 10.2 pytest

`pytest -q` : **12 failed, 66 passed, 4 xfailed, 13 errors** (41,5 s).

**Une seule cause racine**, qui explique les 12 échecs et les 13 erreurs : la
suite passe `smooth_radius_mode=…` à `local_orientation_field`, paramètre
désormais supprimé. Aucun échec ne provient d'un changement numérique, du
`RuntimeWarning`, ni de la recette de rejeu.

| où | pourquoi |
|---|---|
| `tests/test_regression_golden.py` — helper `_port_field` (l. 225) | passe `smooth_radius_mode=…` ; **13 tests** en dépendent (les `ERROR` de `test_the_reference_configuration_is_n_dir_3…` à `test_the_oracle_is_red_on_the_current_port…`, inclus) |
| `tests/test_smoothing_determinism.py` — 6 tests | idem, dont 4 par sous-processus `NUMBA_NUM_THREADS` ∈ {1, 2, 5, 20} qui lèvent `AssertionError` parce que le sous-processus sort en code 1 |
| `tests/test_regression_golden.py` — 3 tests | idem : `test_unsmoothed_scalar_is_float32_exact_where_the_direction_is_reproduced`, `test_average_radius_runs_and_stays_finite`, `test_the_input_image_is_never_mutated` |

Le harnais est **attendu rouge** : c'est l'autre agent qui l'adapte. Le correctif
est mechanical et dicté par §4.7 — `smooth_radius_mode='length'` →
`radius='length'`, `'radius'` → `radius='average'`, `'no'` → `radius='eigenval'`
ou `'anisotropy'`. Aucun test n'est à réécrire, seulement à mettre à jour.

Avant ce chantier, la suite était **90 passed, 1 skipped, 4 xfailed**.

### 10.3 Les 5 lectures golden, mesurées avec cette API

| lecture | résultat |
|---|---|
| `read_image("FILLED-PM5S-Etat0-100x100x100.vtk")` | `(100, 100, 100)`, `uint8` |
| … `frac > 0` | **0.078722** (78 722 voxels) |
| `read_vector_field("VEC-R2-…vtk")` `\|v\|` moyen sur l'objet | **0.99998730421066284** |
| `read_scalar_field("SCALAR-R2-…vtk")` | `float32`, min 0, max 55.9892, moyenne 19.4521 |
| `read_scalar_field("SCALAR-R2-SMOOTHED-…vtk")` | `float32`, max 8.92085, moyenne 3.47787 |
| … écart `max\|SCALAR − SCALAR_SMOOTHED\|` | 53.7715 |

---

## 11. Le sidecar (`pymiam.run/1`) — le fichier d'accompagnement

Un volume de directions locales ne dit rien de la configuration qui l'a produit.
Or la configuration **change le résultat** : `n_dir` change l'échantillonnage
angulaire, le bord de calcul change ce qui se passe sur les voxels qui le
touchent, le mode `radius` et le rang changent le scalaire et le vecteur. Un
fichier sans ces informations demande un **balayage complet** pour être
interprété.

### 11.1 Nommage — une règle, sans exception

Le sidecar d'une sortie est le **chemin de sortie sans extension**, plus `.json` :

    SCALAR-R2-toto.vtk  ->  SCALAR-R2-toto.json
    champ.h5            ->  champ.json
    out.mhd             ->  out.json

La règle porte sur le **nom de base**, pas sur le format. Pour une sortie
`.h5`, qui contient deux datasets (`vectors` et `scalars`) dans **un seul
fichier**, le sidecar est d'autant plus utile : rien dans le nom ne distingue le
champ vecteur du champ scalaire. C'est le bloc `outputs` qui dit lequel est
lequel.

`pymiam.io.metadata_path("SCALAR-R2-toto.vtk")` applique la règle, et accepte
une extension quelconque. `read_run_metadata` accepte **soit** le chemin du
JSON, **soit** celui d'une sortie.

### 11.2 Les quatre blocs

| bloc | ce qu'il contient | obligatoire ? |
|---|---|---|
| `environment` | `python`, `numpy`, `numba`, `numba_threads`, `platform`, `bitness` | facultatif (ajouté s'il manque) ; `describe_environment()` **mesure**, ne déclare pas |
| `input` | `path`, `file_sha256`, `box`, `normalization`, `dtype`, `shape`, `padded_shape`, `pad_before_compute`, `pad_value`, `n_object_voxels`, `sha256` | **exigé** par `write_run_metadata` |
| `parameters` | tous les arguments de `local_orientation_field`, `list_of_coords` résumé | **exigé** par `write_run_metadata` |
| `outputs` | `path` + `sha256` du vecteur et du scalaire | facultatif à la construction, rempli par `write_orientation_field` |

`environment.numba_threads` est `numba.get_num_threads()`, donc le nombre de
threads réellement utilisé au moment de l'écriture : il fait partie du contexte
d'exécution, au même titre que la version de numba.

### 11.3 Pourquoi `sha256` ET `file_sha256`

| | `input.file_sha256` | `input.sha256` |
|---|---|---|
| hache | les **octets du fichier** sur le disque | le **tableau de travail**, après box → binarisation → caste → bord |
| détecte | toute retouche du fichier : en-tête, ordre des données, compression | deux images **logiquement différentes** qui produiraient le même champ |

L'argument, mesuré sur une image 0-255 dont **un seul voxel** de l'objet passe
de **255 à 200** :

| champ | avant | après | identique ? |
|---|---|---|---|
| `input.file_sha256` | `f0…` | `1a…` | **non** |
| `input.sha256` | `f507…` | `f507…` | **oui** |
| `input.n_object_voxels` | 1728 | 1728 | oui |
| `input.normalization` | `threshold` | `threshold` | oui |

`file_sha256` voit le changement ; `sha256` ne le voit **pas**, parce que la
normalisation seuilise les deux images au même résultat binaire. Avec `sha256`
seul, le sidecar affirmerait que l'entrée est intacte alors qu'elle a changé.
Avec `file_sha256` seul, il affirmerait que deux images identiques ont des
contenus différents — vrai mais inexploitable, puisque le kernel ne voit jamais
le fichier. **Les deux ensemble ferment leilan.**

`image_digest` hacle la **forme** et le **dtype** en plus des octets, pour que
deux tableaux de mêmes octets mais de forme différente — ou transposés — n'aient
pas la même empreinte. C'est exactement le piège d'ordre VTK de ce module.

### 11.4 Pourquoi `pad_before_compute` existe

Dans le kernel, `limit = 2 * max(img.shape)`. Le nombre de pas de marche en
dépend, **donc la demi-corde en dépend**. Sans le champ, `shape` est ambigu :

| `pad_before_compute` | `shape` | `padded_shape` |
|---|---|---|
| `0` | `[100, 100, 100]` | `[100, 100, 100]` |
| `1` | `[100, 100, 100]` | `[102, 102, 102]` |
| `2` | `[100, 100, 100]` | `[104, 104, 104]` |

`shape` est l'image **avant** bord, `padded_shape` **après**. Les deux sont
présents parce que c'est précisément la confusion que `pad_before_compute` est
censé lever : sans lui, `shape == padded_shape` ne dit pas s'il y avait un bord,
et un bord de 1 ou de 2 voxels ne donne pas le même résultat. La valeur du py2
d'origine est **1**.

Ce n'est pas cosmétique : sur le golden 100³, **5 076 voxels d'objet touchent
le bord du volume**. Sans bord, la détection de sortie de la marche tronque leurs
demi-cordes.

### 11.5 Exemple réel

Extrait du sidecar produit par la CLI (§12) sur
`FILLED-PM5S-Etat0-100x100x100.vtk`, avec
`--box 10 90 10 90 10 90 --mode length --rank 2 --ndir 2` :

```json
{
  "schema": "pymiam.run/1",
  "created_utc": "2026-10-04T22:13:47+00:00",
  "environment": {
    "python": "3.13.12",
    "numpy": "2.4.2",
    "numba": "0.68.0",
    "numba_threads": 20,
    "bitness": 64,
    "platform": "Windows-11-10.0.26200-SP0"
  },
  "input": {
    "path": "...\\FILLED-PM5S-Etat0-100x100x100.vtk",
    "file_sha256": "4f211d94907eb698bfbb42410c78afe11b4084b27032ecef7d68e6edfff72b32",
    "box": [10, 90, 10, 90, 10, 90],
    "normalization": "already_binary",
    "dtype": "uint8",
    "shape": [80, 80, 80],
    "padded_shape": [82, 82, 82],
    "pad_before_compute": 1,
    "pad_value": 0,
    "n_object_voxels": 35494,
    "sha256": "f507b3d7f442bc04ad047ba740ccb7c45fdb1b7a3eef2de93913d3ead15600c2"
  },
  "parameters": {
    "rank": 2,
    "radius": "length",
    "n_dir": 2,
    "smooth": false,
    "smoothsize": 1,
    "parallel": true,
    "smooth_iter": 1,
    "dtype": "float32",
    "list_of_coords": "auto"
  },
  "outputs": {
    "vector": { "path": "...\\FIELD-R2-BOX_...-champ.h5", "sha256": "c1822a48..." },
    "scalar": { "path": "...\\FIELD-R2-BOX_...-champ.h5", "sha256": "c1822a48..." }
  }
}
```

`list_of_coords: "auto"` — jamais la liste. 78 722 triplets dans un JSON sont
illisibles et n'apportent rien à la reproductibilité ; `count` + `bbox` + une
empreinte suffisent (§11.6).

### 11.6 `summarize_list_of_coords`

`None` **et** `"auto"` → la chaîne `"auto"`, c'est-à-dire « tous les voxels de
l'objet ». Sinon un dict compact :

```json
{"kind": "explicit", "count": 78722,
 "bbox": [[0, 99], [0, 99], [0, 99]], "sha256": "..."}
```

Une description déjà formée (dict avec une clé `kind`, parmi `auto`,
`explicit`, `mask`, `region`, `file`) est acceptée telle quelle : l'appelant peut
décrire une sélection qui n'est pas une liste de triplets.

### 11.7 Recette de rejeu — bit à bit

```python
from pymiam import io
from pymiam.TODOconvert_from27_to_3.local_orientations import local_orientation_field

meta = io.read_run_metadata("FIELD-R2-...-champ.json")   # ou le .h5 de sortie
img  = io.rebuild_input(meta)                            # l'image exacte du kernel
x, y, z, scalars = local_orientation_field(img=img, **meta["parameters"])
```

`parameters.list_of_coords` vaut `"auto"` ; `local_orientation_field` accepte la
chaîne et la traite comme `None`. C'est ce qui rend la recette **littéralement**
exécutable, sans que l'appelant ait à connaître une convention. Avant, la chaîne
était itérée caractère par caractère et levait
`invalid literal for int() with base 10: 'a'`.

`rebuild_input` rejoue la récurrence : lecture → `input.box` →
`input.normalization` → `input.dtype` → bord de `input.pad_before_compute` voxels
de `input.pad_value`.

**Vérifié : le rejeu reproduit le champ au bit près.** Sur le sidecar de §11.5,
les quatre tableaux comparés **octet par octet** à ceux écrits par la CLI :

| champ | octets identiques | `max|Δ|` |
|---|---|---|
| `x` | `True` | `0.000e+00` |
| `y` | `True` | `0.000e+00` |
| `z` | `True` | `0.000e+00` |
| `scalars` | `True` | `0.000e+00` |

Contrôle d'intégrité : `io.verify_run_metadata(sidecar, input_path=...)`
recalcule les deux empreintes et les compare. Il renvoie
`{"ok": bool, "checks": [...], "path", "checked", "skipped"}`, chaque contrôle
étant `{"name", "ok", "detail"}` avec `ok ∈ {True, False, None}`. Un contrôle
impossible est enregistré **skalé** (`ok=None`) plutôt que compté comme réussi ;
`strict=True` transforme un contrôle skilé en échec.

---

## 12. La CLI

```bash
python -m pymiam.TODOconvert_from27_to_3.local_orientations \
    --input IM --output OUT [--rank 2] [--ndir 2] [--mode length] \
    [--smooth] [--smoothsize 1] [--nometa] [--box i0 i1 j0 j1 k0 k1]
```

### 12.1 `--input` : les 5 extensions

`.vtk`, `.vti`, `.h5`, `.hdf5`, `.npy` — les mêmes que `pymiam.io`. Extension
inconnue ⇒ `ValueError` **avant** la lecture, listant ce qui est accepté. Le
py2 affichait `Unrecognized file extension` puis levait un `UnboundLocalError`,
sans/message.

### 12.2 `--output`

Défaut : l'entrée avec l'extension `.vtk`. Un seul nom de base est produit —
`FIELD-R<rank>-`, précédé de `SMOOTHED-` et du tag `BOX[…]-` — et
`write_orientation_field` en dérive `-vectors` / `-scalars` + le `.json`. Le py2
produisait `VEC-R2-…` **et** `SCALAR-R2-…`, donc deux noms pour un seul calcul.

Le tag `BOX[…]` passe par `safe_filename()` : `[`, `]` et `:` sont interdits sous
Windows, et le nom historique `BOX[4:20x4:20x4:20]-` est invalide — vtk répondait
`Unable to open file` sans lever, et l'échec n'apparaissait qu'à la relecture,
après le calcul. `illegal_output_chars()` contrôle le chemin **entier** et rend
la lettre de lecteur, parce que `os.path.basename("a:b.vtk")` vaut `"b.vtk"`
(`splitdrive` a lu le `:` comme un disque) et que
`os.path.join(cwd, "a:b.vtk")` écrit dans le répertoire courant en ignorant le
disque demandé.

**Limite connue, non corrigée** : `-o` avec un chemin **absolu** échoue *après*
le calcul (`output_base_name` concatène le préfixe au chemin complet, puis
`os.path.join(cwd, …)`). Un chemin **relatif** est le chemin d'usage prévu et
fonctionne. Bug préexistant, hors du périmètre du refactor `radius`.

### 12.3 `--nometa`

N'écrit pas le sidecar. C'est le seul moyen de s'en passer, et le résultat est
alors **non interprétable** : personne ne peut dire avec quelles options il a été
produit. Par défaut le `.json` **est** écrit.

### 12.4 `--box i0 i1 j0 j1 k0 k1`

Sous-volume, bornes **exclusives** à la haute, appliqué **avant** la
binarisation et avant le bord. Validé contre la forme de l'image, et l'ordre
`i0 < i1`, `j0 < j1`, `k0 < k1` est exigé.

### 12.5 Politique de normalisation

Recette d'entrée, dans cet ordre :

    lire  ->  sous-volume --box  ->  binariser  ->  bord de 1 voxel de fond

Le py2 écrivait `input_image % 2` — un **modulo**, pas une normalisation. Or
`255 % 2 == 1`, `254 % 2 == 0`, et surtout `128 % 2 == 0` : sur une image 0-255
il ne conservait que la **parité** des niveaux de gris. C'est un bruit, pas une
segmentation, et cela **détruisait l'image**.

La politique retenue, qui fonctionne sur les deux cas :

| condition | politique | effet |
|---|---|---|
| `0 <= min` **et** `max <= 1` | `already_binary` | image déjà binaire, prise **telle quelle** |
| sinon | `threshold` | `img > 127` |

Le test est `0 <= min` **et** `max <= 1`, et non `max <= 1` : une image
entièrement négative doit être seuilisée, pas réinterprétée en `uint8` — ce qui
la convertirait en bruit par débordement.

### 12.6 `--mode` et le lissage

`--mode` prend les 4 modes de §3. `--smoothmode` **n'existe plus** : il est
enregistré avec `default=None` uniquement pour pouvoir nommer le paramètre dans
le message d'erreur, qui reprend le tableau de correspondance de §4.7.

Plus aucune correction silencieuse : l'ancien code forçait `radius="length"`
quand `smooth_radius_mode="radius"`, et ne prévenait que par un `print`. C'est
supprimé, donc le sidecar décrit exactement ce qui a été calculé, et rejouable
tel quel.