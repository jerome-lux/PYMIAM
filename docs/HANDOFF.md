# Handoff — migration py2 → py3 PYMIAM

État au 2026-10-04 22:37. Branche `dev`, commit `cefd3eb` (premier commit du
dépôt). `master` pointe sur le même commit et sert de référence gelée. Arbre
de travail propre. **Aucun remote configuré.**

Ce fichier est une note de reprise, pas un contrat. Le contrat d'API et les
mesures font foi dans `docs/API.md` ; ici on ne fait que dire par où reprendre.

## 1. Le seul obstacle immédiat : la suite de tests est rouge

`pytest -q` → **12 failed, 66 passed, 4 xfailed, 13 errors**.

**Une seule cause racine**, déjà établie et documentée dans `docs/API.md` §10.2 :
la suite passe encore `smooth_radius_mode=…` à `local_orientation_field`, paramètre
**volontairement supprimé**. `pymiam/local_orientations.py:997-998` lève une
`TypeError` qui nomme le paramètre et reproduit la table de correspondance.

Ce n'est **pas** une dérive numérique du port. C'est un décalage d'API : le
nouveau contrat est écrit, le code le respecte, les tests ne l'ont pas encore
suivi. Avant ce chantier la suite était **90 passed, 1 skipped, 4 xfailed**.

### Correctif, dicté par `docs/API.md` §4.7

| ancien `smooth_radius_mode` | nouveau |
|---|---|
| `"length"` | `radius="length"` (bit à bit identique, mesuré) |
| `"radius"` | `radius="average"` (bit à bit identique, mesuré) |
| `"no"` | `radius="eigenval"` **ou** `"anisotropy"` (les deux bit à bit identiques, mesuré) |
| `"maxlength"` / `"minlength"` | aucun équivalent → `ValueError` (longueur de segment, pas un axe) |

### Sites à mettre à jour (relevé exact, 2026-10-04)

| fichier | ligne | ancien appel |
|---|---|---|
| `tests/test_regression_golden.py` | 223 (helper `_port_field`) | `smooth_radius_mode="no"` |
| `tests/test_regression_golden.py` | 797 | `smooth_radius_mode=PY2_SMOOTH_RADIUS_MODE` |
| `tests/test_regression_golden.py` | 996 | `smooth_radius_mode="length"` |
| `tests/test_smoothing_determinism.py` | 98 et 233 | `smooth_radius_mode="length"` |
| `tests/test_harness_mechanics.py` | 76 et 79 | `smooth_radius_mode="no"` (dont une assertion) |
| `tests/reference_impl.py` | 438 et 513 | recette de rejeu py2, à adapter |
| `docs/check_sidecar.py` | 91 et 244 | script de contrôle, à adapter |

Rien n'est à réécrire : uniquement à mettre à jour. Les 13 `ERROR` de
`test_regression_golden.py` ne sont pas 13 bugs, ce sont 13 tests qui dépendent
du même helper.

### Deux pièges à ne pas rater

1. **`"no"` a deux remplacements équivalents.** Prendre `radius="eigenval"`,
   sauf si le test assert sur un rapport d'anisotropie. L'ancien `"no"`
   voulait dire « garder le scalaire de la passe précédente », famille tenseur
   (§4.7) ; les deux modes tenseur sont mesurés identiques.
2. **Pour les goldens lissés, c'est `"radius"` → `radius="average"`, pas
   `"length"`.** Le commentaire de `tests/test_regression_golden.py:784` et la
   constante `PY2_SMOOTH_RADIUS_MODE` (l. 120) le disent : le mode se trompe
   d'un facteur 5.4 sur la moyenne.

## 2. Ce qui est acquis et ne pas casser

- Backend de performance **tranché et implémenté : numba** (`prange`,
  `cache=True`). Gain mesuré **8,71×** sur 100³, `n_dir=2`, 20 threads
  (`0.0886 s` / `0.7716 s`) — `docs/API.md` §10.1. Le multiprocessing +
  tableau partagé `ctypes` cassé sous Windows a disparu.
- Déterminisme du lissage vérifié : **96 tableaux comparés**, 0 divergence,
  y compris `parallel=True` vs `False` et `NUMBA_NUM_THREADS` ∈ {1, 2, 3, 20}.
- `eigh` a remplacé `np.linalg.eig` : plus correct (pas de troncature silencieuse
  de vecteurs complexes) **et** plus rapide.
- `import pymiam` fonctionne sans dépendance optionnelle : `numba` dans
  `extras_require['kernels']`, `cupy`/`vtk`/`mayavi` importés paresseusement.
- Oracle de non-régression en place : `tests/data/*.vtk`, ~31 Mo versionnés en
  clair, **seule copie de la vérité numérique** issue du vrai weave sur une
  image 100³. `tests/data/SHA256SUMS.txt` pour l'intégrité.

## 3. Règle de comparaison au golden (sinon faux positifs garantis)

`np.linalg.eig`/`eigh` ne fixe pas le signe des vecteurs propres : un port
parfaitement fidèle produit un `VEC-R2` de signe opposé. **Ne jamais comparer
`x`/`y`/`z` composant par composant.** Comparer valeurs propres, corrélation
**en valeur absolue** des vecteurs, et `scalars`.

## 4. Suite du chantier, par ordre

1. **Débloquer la suite** (§1 ci-dessus). C'est le bloqueur n°1.
2. `pymiam/TODOconvert_from27_to_3/` : 4 fichiers ne parsent pas sous py3 —
   `local_orientations.py:539`, `orientations.py:479`,
   `PythonFCSTGridGenerator.py:18` (print statement), `misc.py:29` (`def _`
   orphelin, doublon de `pymiam/misc.py`).
3. Backlog modules : `analysis.py` (`np.product` supprimé par numpy 2, l. 181),
   `filters.py`, `PythonFCSTGridGenerator.py`.
4. Variantes py2 non encore portées (`C:\Users\jerom\Nextcloud\Codes\python27\local-directions\`) :
   `anisotropy_map.py`, `directions_tensor_map.py`, `directional_analysis.py`,
   `directions_map-mp*.py`, `locdir-field.py`, `3D-dirmap-view.py`. Piste de
   gain ×2 : `directions_endpoints_alt(n)` dans `test.py` de l'archive py2 donne
   un jeu de directions **pleinement symétrique**, absent de la version
   actuelle, qui traite `+v` et `-v` séparément alors que l'antisymétrie est
   déjà exploitée pour le tenseur.

## 5. Garde-fous

- **L'archive py2 est intouchable** :
  `C:\Users\jerom\Nextcloud\Codes\python27\` en lecture seule. C'est l'oracle.
  `directional_analysis_shared_array_1.0.py` y est identique octet pour octet à
  `pymiam/TODOconvert_from27_to_3/local_orientations.py` (SHA256
  `91D71566627758C506F1084D2746E3B7C6F8905EEFBC71F6E745062201CC5353`) : c'est
  la version de référence.
- `pymiam/**` est la zone d'écriture du sous-agent `developpeur`,
  `tests/**` celle de `qualite-tests`. Ne pas les faire écrire le même fichier.
- Aucun commit sans avoir lu `git status`, `git diff`, `git log --oneline -10`.