"""Métriques de codage : accord modèle/experts et calibration de la confiance.

Complète :mod:`evaluation_dictee.metrics` (fidélité de transcription) : ici on
compare les **codes produits** par le pipeline aux **codes experts** du CSV de
correction. Les formules et les règles d'intervalle suivent le site public
InseeFrLab/evaluation_dictee (page « Évaluation & métriques ») :

- **lecture multi-classes** (les codes tels quels) : accord brut, kappa de
  Cohen, matrice de confusion, F1 pondéré par effectif de classe ;
- **lecture binaire** (erreur ⟺ code ≠ ``"1"`` — absent compte comme erreur) :
  rappel, précision, sur-correction (``FN`` / fautes expert = 1 − rappel),
  sur-détection (``FP`` / items corrects chez l'expert) ;
- **calibration** : ECE (``B = 10`` tranches) et courbe de renvoi humain ;
- **intervalles de confiance** : les 83 items d'une copie ne sont pas
  indépendants (un élève faible se trompe partout).

  - une **proportion** (accord, rappel, précision, sur-correction,
    sur-détection) : intervalle de **Wilson** avec le **design effect de
    Kish** de l'indicatrice concernée — ``deff = 1 + (m − 1) × ICC``,
    ``ICC`` par décomposition ANOVA. Le design effect *appartient à une
    indicatrice*, pas au corpus : chaque métrique est corrigée par le sien ;
  - le **kappa** n'est la moyenne d'aucune indicatrice : **bootstrap par
    grappes** (copies rééchantillonnées avec remise, 1 000 tirages,
    centiles 2,5 / 97,5) ; le corriger par un design effect le sur-corrige ;
  - la **prévalence par item** est une observation par copie : observations
    indépendantes, Wilson simple (``deff = 1``).

Convention de codes : **convention experts** (``"1"`` correct, ``"9"`` erreur,
``"0"`` absent ; complète : ``"1"/"3"/"4"/"5"/"9"/"0"``). Les codes du mode
``alignment`` (convention locale) sont convertis par
:func:`local_code_to_expert` **avant** tout calcul.
"""

from __future__ import annotations

import math

import numpy as np

# ----------------------------------------------------------------------
# Codes
# ----------------------------------------------------------------------

CODE_CORRECT = "1"
CODE_ABSENT = "0"
CODE_ERREUR = "9"

#: Code expert « illisible » : l'annotateur n'a pas pu lire l'item. Ce n'est
#: pas un jugement sur la production de l'élève : l'item est écarté des
#: métriques (et listé pour vérification humaine).
CODE_ILLISIBLE = "i"

#: Codes « erreur » de la grille complète.
_CODES_ERREUR_COMPLET = {"3", "4", "5", "9"}

#: Pont de convention : codes du mode ``alignment`` (0 = correct, 1 = omission,
#: 3/4/5/9 = erreurs) → convention experts (1 = correct, 0 = absent, 9 = erreur).
_LOCAL_TO_EXPERT = {"0": "1", "1": "0", "3": "9", "4": "9", "5": "9", "9": "9"}

_Z = {0.90: 1.645, 0.95: 1.96, 0.99: 2.576}


def local_code_to_expert(code: object) -> str:
    """Convertit un code du mode ``alignment`` (convention locale) en convention experts.

    Args:
        code: code local (``0`` correct, ``1`` omission, ``3/4/5/9`` erreurs),
            entier ou chaîne.

    Returns:
        Le code en convention experts (``"1"``/``"9"``/``"0"``). Un code
        inattendu est renvoyé tel quel (en chaîne) pour rester visible.
    """
    c = str(code).strip()
    return _LOCAL_TO_EXPERT.get(c, c)


def simplify_expert_code(code: object) -> str:
    """Aplati un code expert complet vers la grille simplifiée ``1/9/0``.

    Args:
        code: code expert (``"1"/"3"/"4"/"5"/"9"/"0"`` ou déjà simplifié).

    Returns:
        Le code simplifié (3/4/5 → 9) ; un code inattendu est renvoyé tel quel.
    """
    c = str(code).strip()
    if c in _CODES_ERREUR_COMPLET:
        return CODE_ERREUR
    return c


def est_evaluable(code: object) -> bool:
    """Le code expert permet-il de juger le modèle sur cet item ?

    Faux pour « illisible » (``i``) et pour un code vide : l'expert n'a pas
    rendu de jugement comparable, et compter l'item comme désaccord imputerait
    au modèle un défaut d'annotation.
    """
    return str(code).strip().lower() not in {CODE_ILLISIBLE, ""}


def est_erreur(code: str) -> bool:
    """Lecture binaire : l'item est en erreur ⟺ le code n'est pas ``"1"``.

    L'absent (``"0"``) compte comme erreur, comme la convention du site public
    (la faute « mot absent » doit être détectée).
    """
    return code != CODE_CORRECT


# ----------------------------------------------------------------------
# Scoring : multi-classes + binaire
# ----------------------------------------------------------------------


def matrice_confusion(
    y_true: list[str], y_pred: list[str], labels: list[str] | None = None
) -> tuple[list[str], list[list[int]]]:
    """Matrice de confusion codes experts (lignes) × codes modèle (colonnes).

    Args:
        y_true: codes experts, alignés sur ``y_pred``.
        y_pred: codes du modèle.
        labels: codes de la matrice (défaut : union triée des codes vus).

    Returns:
        ``(labels, matrice)`` — comptes entiers.
    """
    if len(y_true) != len(y_pred):
        raise ValueError("y_true et y_pred doivent avoir la même longueur.")
    if labels is None:
        labels = sorted(set(y_true) | set(y_pred))
    idx = {c: i for i, c in enumerate(labels)}
    mat = [[0] * len(labels) for _ in range(len(labels))]
    for t, p in zip(y_true, y_pred, strict=True):
        mat[idx[t]][idx[p]] += 1
    return labels, mat


def cohen_kappa(mat: list[list[int]]) -> float:
    """Kappa de Cohen à partir d'une matrice de confusion (comptes).

    ``kappa = (p_o − p_e) / (1 − p_e)`` avec ``p_o`` l'accord observé et
    ``p_e`` l'accord attendu au hasard selon les marges.

    Returns:
        Le kappa, ou NaN si la matrice est vide ou ``p_e = 1``.
    """
    n = sum(sum(r) for r in mat)
    if n == 0:
        return float("nan")
    p_o = sum(mat[i][i] for i in range(len(mat))) / n
    marges_col = [sum(mat[i][j] for i in range(len(mat))) for j in range(len(mat))]
    marges_lig = [sum(r) for r in mat]
    p_e = sum(c * m for c, m in zip(marges_col, marges_lig, strict=True)) / (n * n)
    if p_e >= 1.0:
        return float("nan")
    return (p_o - p_e) / (1 - p_e)


def f1_pondere(y_true: list[str], y_pred: list[str], labels: list[str] | None = None) -> float:
    """F1 par classe, moyenne pondérée par l'effectif de chaque classe (support).

    Args:
        y_true: codes experts.
        y_pred: codes du modèle.
        labels: classes (défaut : union triée des codes vus).

    Returns:
        Le F1 pondéré (NaN si aucune observation).
    """
    if labels is None:
        labels = sorted(set(y_true) | set(y_pred))
    n = len(y_true)
    if n == 0:
        return float("nan")
    total = 0.0
    for c in labels:
        tp = sum(1 for t, p in zip(y_true, y_pred, strict=True) if t == c and p == c)
        fp = sum(1 for t, p in zip(y_true, y_pred, strict=True) if t != c and p == c)
        fn = sum(1 for t, p in zip(y_true, y_pred, strict=True) if t == c and p != c)
        support = sum(1 for t in y_true if t == c)
        if tp + fp + fn == 0:
            continue
        prec = tp / (tp + fp) if (tp + fp) else 0.0
        rapp = tp / (tp + fn) if (tp + fn) else 0.0
        f1 = 2 * prec * rapp / (prec + rapp) if (prec + rapp) else 0.0
        total += f1 * support
    return total / n


def scoring(y_true: list[str], y_pred: list[str]) -> dict:
    """Toutes les métriques d'accord d'un run (multi-classes + binaire).

    Args:
        y_true: codes experts (convention experts), items évaluables seulement.
        y_pred: codes du modèle, alignés sur ``y_true``.

    Returns:
        Dictionnaire : ``n_items``, ``labels``, ``confusion``, ``accord_brut``,
        ``kappa``, ``rappel``, ``precision``, ``sur_correction`` (1 − rappel),
        ``sur_detection`` (FP / items corrects chez l'expert), ``f1_pondere``
        et les effectifs ``vp``/``fn``/``fp``/``vn``.

    Raises:
        ValueError: si les séries sont vides ou de longueurs différentes.
    """
    n = len(y_true)
    if n == 0:
        raise ValueError("Aucun item évalué : aucune métrique calculable.")
    labels, conf = matrice_confusion(y_true, y_pred)
    pairs = list(zip(y_true, y_pred, strict=True))
    vp = sum(1 for t, p in pairs if est_erreur(t) and est_erreur(p))
    fn = sum(1 for t, p in pairs if est_erreur(t) and not est_erreur(p))
    fp = sum(1 for t, p in pairs if not est_erreur(t) and est_erreur(p))
    vn = n - vp - fn - fp
    return {
        "n_items": n,
        "labels": labels,
        "confusion": conf,
        "accord_brut": sum(1 for t, p in pairs if t == p) / n,
        "kappa": cohen_kappa(conf),
        "rappel": vp / (vp + fn) if (vp + fn) else float("nan"),
        "precision": vp / (vp + fp) if (vp + fp) else float("nan"),
        # Sur-correction : part des fautes de l'élève que le modèle valide à tort.
        "sur_correction": fn / (vp + fn) if (vp + fn) else float("nan"),
        # Sur-détection : part des mots corrects que le modèle sanctionne à tort.
        "sur_detection": fp / (fp + vn) if (fp + vn) else float("nan"),
        "f1_pondere": f1_pondere(y_true, y_pred, labels),
        "vp": vp,
        "fn": fn,
        "fp": fp,
        "vn": vn,
    }


# ----------------------------------------------------------------------
# Calibration : ECE et courbe de renvoi humain
# ----------------------------------------------------------------------


def _z(level: float) -> float:
    return _Z.get(level, 1.96)


def reliability_bins(
    y_true: list[str],
    y_pred: list[str],
    confidences: list[float | None],
    n_bins: int = 10,
) -> list[dict]:
    """Regroupe les items par tranche de confiance et mesure l'accord réel.

    Un modèle bien calibré a ``accord ≈ confiance moyenne`` dans chaque tranche.

    Args:
        y_true: codes experts.
        y_pred: codes du modèle, alignés sur ``y_true``.
        confidences: confiance de chaque prédiction (``None`` = ignorée).
        n_bins: nombre de tranches sur ``[0, 1]`` (défaut 10, convention ECE).

    Returns:
        Les tranches non vides : bornes, confiance moyenne, accord, effectif.
    """
    bins: list[dict] = []
    for b in range(n_bins):
        lo, hi = b / n_bins, (b + 1) / n_bins
        confs: list[float] = []
        corrects: list[bool] = []
        for t, p, c in zip(y_true, y_pred, confidences, strict=True):
            if c is None:
                continue
            # Dernière tranche inclusive à droite pour capter c == 1.0.
            if (lo <= c < hi) or (b == n_bins - 1 and c == hi):
                confs.append(c)
                corrects.append(t == p)
        if confs:
            bins.append(
                {
                    "borne_basse": lo,
                    "borne_haute": hi,
                    "confiance_moyenne": sum(confs) / len(confs),
                    "accord": sum(corrects) / len(corrects),
                    "n": len(confs),
                }
            )
    return bins


def ece(
    y_true: list[str],
    y_pred: list[str],
    confidences: list[float | None],
    n_bins: int = 10,
) -> float:
    """ECE : écart moyen pondéré entre confiance annoncée et accord observé.

    ``ECE = Σ_b (n_b / N) × |accord_b − confiance_b|``. 0 = calibration
    parfaite ; au-delà de ~0,10, la confiance doit être recalibrée avant de
    servir de seuil de renvoi humain. Ne mesure pas le pouvoir de tri (un
    score constant à 1,0 obtient un ECE égal à son taux d'erreur).

    Returns:
        L'ECE, ou NaN si aucun item n'a de confiance.
    """
    tranches = reliability_bins(y_true, y_pred, confidences, n_bins)
    n_total = sum(b["n"] for b in tranches)
    if n_total == 0:
        return float("nan")
    return sum(b["n"] * abs(b["accord"] - b["confiance_moyenne"]) for b in tranches) / n_total


def referral_curve(
    y_true: list[str],
    y_pred: list[str],
    confidences: list[float | None],
    seuils: list[float] | None = None,
) -> list[dict]:
    """Courbe « renvoi humain » : taux de renvoi vs erreur résiduelle.

    Un item est renvoyé à un correcteur humain si sa confiance est inférieure
    au seuil (ou absente) ; l'erreur résiduelle est mesurée sur les items
    auto-validés. La DEPP lit sur la courbe son point de fonctionnement
    (ex. : pour 2 % d'erreur résiduelle, combien d'items relire ?).

    Args:
        y_true: codes experts.
        y_pred: codes du modèle, alignés sur ``y_true``.
        confidences: confiance de chaque prédiction (``None`` = renvoi).
        seuils: seuils à balayer (défaut : 0,0 à 1,0 par pas de 0,1).

    Returns:
        Un point par seuil : ``seuil``, ``taux_renvoye``, ``erreur_residuelle``,
        ``n_auto``.
    """
    if seuils is None:
        seuils = [i / 10 for i in range(11)]
    n_total = len(y_true)
    points: list[dict] = []
    for seuil in seuils:
        keep = [
            (t == p)
            for t, p, c in zip(y_true, y_pred, confidences, strict=True)
            if c is not None and c >= seuil
        ]
        n_kept = len(keep)
        erreur = (sum(1 for ok in keep if not ok) / n_kept) if n_kept else 0.0
        points.append(
            {
                "seuil": seuil,
                "taux_renvoye": (n_total - n_kept) / n_total if n_total else float("nan"),
                "erreur_residuelle": erreur,
                "n_auto": n_kept,
            }
        )
    return points


# ----------------------------------------------------------------------
# Intervalles de confiance (structure en grappes : la copie)
# ----------------------------------------------------------------------


def wilson_interval(
    successes: int, n: int, level: float = 0.95, deff: float = 1.0
) -> tuple[float, float, float]:
    """Intervalle de Wilson pour une proportion, corrigé du design effect.

    ``deff`` (≥ 1) remplace ``n`` par l'effectif équivalent ``n / deff`` :
    l'intervalle s'élargit d'un facteur ``√deff``. La valeur ponctuelle reste
    celle des données brutes.

    Args:
        successes: nombre de succès observés.
        n: nombre total d'observations.
        level: niveau de confiance (0,90 / 0,95 / 0,99).
        deff: design effect de Kish de l'indicatrice (1,0 = indépendantes).

    Returns:
        ``(proportion, borne_basse, borne_haute)``, bornes dans ``[0, 1]``.
        ``(NaN, NaN, NaN)`` si ``n = 0``.

    Raises:
        ValueError: si ``deff < 1``.
    """
    if deff < 1.0:
        raise ValueError("deff doit être >= 1 (1.0 = observations indépendantes).")
    if n == 0:
        return float("nan"), float("nan"), float("nan")
    z = _z(level)
    p = successes / n
    n_eff = n / deff
    denom = 1 + z**2 / n_eff
    centre = (p + z**2 / (2 * n_eff)) / denom
    demi = (z / denom) * math.sqrt(p * (1 - p) / n_eff + z**2 / (4 * n_eff**2))
    return p, max(0.0, centre - demi), min(1.0, centre + demi)


def design_effect(indicator: list, clusters: list) -> float:
    """Design effect de Kish d'une indicatrice : ``deff = 1 + (m − 1) × ICC``.

    Les items d'une même copie ne sont pas indépendants : la moyenne d'une
    indicatrice sur N items porte moins d'information que N observations
    indépendantes. ``m`` est la taille moyenne de grappe et l'``ICC`` le
    rapport de la variance entre copies à la variance totale (décomposition
    ANOVA à un facteur).

    **Le design effect appartient à une indicatrice, pas au corpus** : ``m`` et
    l'``ICC`` changent d'une indicatrice à l'autre (celle du rappel ne porte
    que sur les items en erreur chez l'expert). Chaque métrique doit être
    corrigée par le sien.

    Args:
        indicator: indicatrice binaire (0/1) dont on estime la moyenne.
        clusters: identifiant de grappe (copie) de chaque observation.

    Returns:
        Le design effect, dans ``[1, m]``. 1,0 si la variance n'est pas
        estimable (effectif trop petit, grappes dégénérées).
    """
    ind = np.asarray(indicator, dtype=float)
    cl = np.asarray(clusters, dtype=object)
    if len(ind) != len(cl):
        raise ValueError("indicator et clusters doivent avoir la même longueur.")
    if len(ind) < 2:
        return 1.0
    _, pos = np.unique(cl, return_inverse=True)
    n_g = int(pos.max()) + 1
    m = len(ind) / n_g
    if n_g < 2 or m <= 1:
        return 1.0
    moyennes = np.array([ind[pos == i].mean() for i in range(n_g)])
    var_totale = float(ind.var(ddof=1))
    if var_totale == 0:
        return 1.0
    var_inter = float(moyennes.var(ddof=1))
    var_intra = (var_totale - var_inter) / (m - 1)
    denom = var_inter + (m - 1) * var_intra
    if denom <= 0:
        return 1.0
    icc = min(1.0, max(0.0, (var_inter - var_intra) / denom))
    return max(1.0, 1 + (m - 1) * icc)


def kappa_bootstrap_grappes(
    y_true: list[str],
    y_pred: list[str],
    clusters: list,
    n_boot: int = 1000,
    level: float = 0.95,
    seed: int = 42,
) -> tuple[float, float, float]:
    """Kappa de Cohen + IC par bootstrap par grappes (copies rééchantillonnées).

    Le kappa est un rapport, pas la moyenne d'une indicatrice : il n'a pas
    d'ICC propre, et le corriger par le design effect d'une proportion voisine
    le sur-corrige. Le bootstrap par grappes ne suppose rien : on tire autant
    de copies que le corpus en compte, avec remise, on recalcule le kappa, on
    répète ``n_boot`` fois et on prend les centiles 2,5 / 97,5.

    Implémentation rapide : la matrice de confusion de chaque copie est
    calculée une fois, chaque tirage somme les matrices des copies tirées
    (équivalent exact au rééchantillonnage des lignes par grappes).

    Args:
        y_true: codes experts.
        y_pred: codes du modèle, alignés sur ``y_true``.
        clusters: identifiant de copie de chaque item.
        n_boot: nombre de tirages (défaut 1 000, convention du projet).
        level: niveau de confiance.
        seed: graine (défaut 42, convention du projet).

    Returns:
        ``(kappa, borne_basse, borne_haute)``.

    Raises:
        ValueError: si les séries sont vides ou de longueurs différentes.
    """
    if not (len(y_true) == len(y_pred) == len(clusters)):
        raise ValueError("y_true, y_pred et clusters doivent avoir la même longueur.")
    if not y_true:
        raise ValueError("Séries vides : le kappa n'est pas défini.")

    labels = sorted(set(y_true) | set(y_pred))
    idx = {c: i for i, c in enumerate(labels)}
    yt = np.array([idx[t] for t in y_true])
    yp = np.array([idx[p] for p in y_pred])
    _, pos = np.unique(np.asarray(clusters, dtype=object), return_inverse=True)
    k = len(labels)

    def kappa_conf(mat: np.ndarray) -> float:
        n = int(mat.sum())
        if n == 0:
            return float("nan")
        p_o = np.trace(mat) / n
        p_e = float((mat.sum(axis=0) * mat.sum(axis=1)).sum()) / (n * n)
        if p_e >= 1.0:
            return float("nan")
        return (p_o - p_e) / (1 - p_e)

    par_grappe = np.zeros((int(pos.max()) + 1, k, k))
    np.add.at(par_grappe, (pos, yt, yp), 1)

    observe = kappa_conf(par_grappe.sum(axis=0))
    rng = np.random.default_rng(seed)
    n_g = len(par_grappe)
    tirages = np.empty(n_boot)
    for b in range(n_boot):
        tirages[b] = kappa_conf(par_grappe[rng.integers(0, n_g, n_g)].sum(axis=0))
    if np.isnan(tirages).all():
        # Kappa dégénéré (aucun désaccord : p_e = 1) — IC non défini.
        return float(observe), float("nan"), float("nan")
    alpha = (1 - level) / 2
    return (
        float(observe),
        float(np.nanquantile(tirages, alpha)),
        float(np.nanquantile(tirages, 1 - alpha)),
    )
