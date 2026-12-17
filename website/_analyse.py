"""Chargement et calculs partagés par les pages du site.

Le site **relit les résultats agrégés déjà exportés** (``website/data/``)
et recalcule tableaux et figures au rendu : aucun pipeline n'est réexécuté,
aucune figure n'est figée. Toute défaillance (fichier absent, illisible)
est capturée dans :data:`NOTES` et laisse la page rendable, avec des
« — » à la place des chiffres.

Ce module est préfixé par ``_`` : Quarto ne le rend pas comme une page, il
est seulement importé par les ``.qmd`` (dont le répertoire de travail est
``website/``).
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pandas as pd

#: Dossier des agrégats versionnés avec le site (aucune donnée d'élève).
DATA: Path = Path(__file__).resolve().parent / "data"

#: Incidents rencontrés au chargement, affichés en fin de page par
#: :func:`bloc_notes`.
NOTES: list[str] = []

#: Les 9 runs de la matrice, dans l'ordre d'affichage :
#: ``nom du run`` → ``(segmenteur, transcribeur)``.
RUNS: dict[str, tuple[str, str]] = {
    "cmp_blla_default_trocr-large-fr": ("BLLA (défaut)", "TrOCR large FR"),
    "cmp_blla_filt_off_trocr-large-fr": ("BLLA (filtres off)", "TrOCR large FR"),
    "cmp_legacy_default_trocr-large-fr": ("Legacy", "TrOCR large FR"),
    "cmp_blla_default_trocr-large-en": ("BLLA (défaut)", "TrOCR large EN"),
    "cmp_legacy_default_trocr-large-en": ("Legacy", "TrOCR large EN"),
    "cmp_blla_filt_off_trocr-large-en": ("BLLA (filtres off)", "TrOCR large EN"),
    "cmp_blla_default_trocr-small-fr": ("BLLA (défaut)", "TrOCR small FR"),
    "cmp_blla_filt_off_trocr-small-fr": ("BLLA (filtres off)", "TrOCR small FR"),
    "cmp_legacy_default_trocr-small-fr": ("Legacy", "TrOCR small FR"),
}

#: Couleurs par famille de transcribeur (stables sur toutes les figures).
COULEURS: dict[str, str] = {
    "TrOCR large FR": "#1f77b4",
    "TrOCR large EN": "#ff7f0e",
    "TrOCR small FR": "#d62728",
}

#: Libellés courts des runs (figures et tableaux).
LIBELLES: dict[str, str] = {
    "cmp_blla_default_trocr-large-fr": "BLLA × large FR",
    "cmp_blla_filt_off_trocr-large-fr": "BLLA (filtres off) × large FR",
    "cmp_legacy_default_trocr-large-fr": "Legacy × large FR",
    "cmp_blla_default_trocr-large-en": "BLLA × large EN",
    "cmp_legacy_default_trocr-large-en": "Legacy × large EN",
    "cmp_blla_filt_off_trocr-large-en": "BLLA (filtres off) × large EN",
    "cmp_blla_default_trocr-small-fr": "BLLA × small FR",
    "cmp_blla_filt_off_trocr-small-fr": "BLLA (filtres off) × small FR",
    "cmp_legacy_default_trocr-small-fr": "Legacy × small FR",
    # Run de la page Codage (three_stage : HTR élaguée par LLM + LLM correcteur)
    # — la comparaison part de la transcription HTR (Kraken + TrOCR) élaguée
    # des parties parasites, pas du VLM.
    "dictee2015_three_stage_correc_qwen3-8-27b_c40": "HTR (élaguée) + LLM correcteur",
    # Run two_stage (VLM + LLM correcteur), conservé pour une éventuelle
    # comparaison côte à côte.
    "dictee2015_two_stage_correc_qwen3-8-27b_c40": "VLM + LLM correcteur",
}


_CACHE: tuple[pd.DataFrame, pd.DataFrame, dict] | None = None


def charger() -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """Charge les agrégats versionnés (``metrics.csv``, ``per_copy.csv``,
    ``metrics.json``). Appelé par plusieurs cellules : le résultat est
    mis en cache (et les incidents ne sont ajoutés qu'une fois).

    Returns:
        ``(metrics, per_copy, metrics_json)`` : tableau des moyennes par run
        (avec une ligne ``<run>@corpus`` pour le contrôle sur 400 copies),
        tableau par copie, et agrégats complets (IC 95 %) issus de
        ``metrics.json``. En cas de défaillance, un objet vide est renvoyé
        pour le fichier concerné et un incident est ajouté à :data:`NOTES`.
    """
    global _CACHE
    if _CACHE is not None:
        return _CACHE
    metrics: pd.DataFrame = pd.DataFrame()
    per_copy: pd.DataFrame = pd.DataFrame()
    metrics_json: dict = {}
    for nom, chargeur in (
        ("metrics.csv", pd.read_csv),
        ("per_copy.csv", pd.read_csv),
        ("metrics.json", None),
    ):
        chemin = DATA / nom
        if not chemin.exists():
            NOTES.append(
                f"Le fichier ``{nom}`` est absent de ``website/data/`` : "
                "les chiffres correspondants sont affichés « — »."
            )
            continue
        try:
            if chargeur is not None:
                resultat = chargeur(chemin)
            else:
                import json

                resultat = json.loads(chemin.read_text(encoding="utf-8"))
        except Exception as exc:
            NOTES.append(f"Lecture de ``{nom}`` impossible : {exc}")
            continue
        if nom == "metrics.csv":
            metrics = resultat
        elif nom == "per_copy.csv":
            per_copy = resultat
        else:
            metrics_json = resultat
    _CACHE = (metrics, per_copy, metrics_json)
    return _CACHE


_CODAGE_CACHE: tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, dict] | None = None

#: Couleurs stables des runs de codage (jusqu'à 6 runs distincts).
COULEURS_CODAGE: tuple[str, ...] = (
    "#1f77b4",
    "#ff7f0e",
    "#2ca02c",
    "#d62728",
    "#9467bd",
    "#8c564b",
)


def charger_codage() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, dict]:
    """Charge les agrégats de codage (page « Codage »).

    Fichiers (exportés par ``evaluation/scripts/coding_metrics.py --out
    website/data``) :

    - ``coding_metrics.json`` — agrégats par run (IC 95 % : Wilson + design
      effect de Kish pour les proportions, bootstrap par grappes pour le
      kappa) ;
    - ``per_item.csv`` — une ligne par (run, item) ;
    - ``per_copy_coding.csv`` — une ligne par (run, copie) ;
    - ``referral_curve.csv`` — courbe de renvoi humain par run.

    Comme :func:`charger`, le résultat est mis en cache et une défaillance
    (fichier absent, illisible) laisse la page rendable avec des « — ».

    Returns:
        ``(per_item, per_copy, referral, codage_json)`` ; objets vides si un
        fichier est absent (incident ajouté à :data:`NOTES`).
    """
    global _CODAGE_CACHE
    if _CODAGE_CACHE is not None:
        return _CODAGE_CACHE
    per_item: pd.DataFrame = pd.DataFrame()
    per_copy: pd.DataFrame = pd.DataFrame()
    referral: pd.DataFrame = pd.DataFrame()
    codage_json: dict = {}
    import json

    for nom in ("per_item.csv", "per_copy_coding.csv", "referral_curve.csv"):
        chemin = DATA / nom
        if not chemin.exists():
            NOTES.append(
                f"Le fichier ``{nom}`` est absent de ``website/data/`` : "
                "les figures par item / par copie / la courbe de renvoi sont vides."
            )
            continue
        try:
            df = pd.read_csv(chemin)
        except Exception as exc:
            NOTES.append(f"Lecture de ``{nom}`` impossible : {exc}")
            continue
        if nom == "per_item.csv":
            per_item = df
        elif nom == "per_copy_coding.csv":
            per_copy = df
        else:
            referral = df
    chemin_json = DATA / "coding_metrics.json"
    if not chemin_json.exists():
        NOTES.append(
            "Le fichier ``coding_metrics.json`` est absent de ``website/data/`` : "
            "la synthèse des métriques de codage est vide."
        )
    else:
        try:
            codage_json = json.loads(chemin_json.read_text(encoding="utf-8"))
        except Exception as exc:
            NOTES.append(f"Lecture de ``coding_metrics.json`` impossible : {exc}")
    _CODAGE_CACHE = (per_item, per_copy, referral, codage_json)
    return _CODAGE_CACHE


_VERIF_CACHE: dict | None = None


def charger_verif() -> dict:
    """Charge l'agrégat « vérification de fidélité du correcteur ».

    Fichier (exporté par ``evaluation/scripts/verif_examinateur.py
    --export-website website/data``) : ``verif_examinateur.json`` — codes du
    LLM correcteur sur la **transcription de référence** (sans bruit HTR)
    comparés aux codes experts : accord exact/binaire, kappa, matrice de
    confusion, accord par item. Agrégats seulement, aucune donnée d'élève
    (les microdonnées restent sur S3).

    Comme :func:`charger_codage`, le résultat est mis en cache et une
    défaillance (fichier absent, illisible) laisse la page rendable avec des
    « — ».

    Returns:
        Le dictionnaire d'agrégats ; ``{}`` si le fichier est absent
        (incident ajouté à :data:`NOTES`).
    """
    global _VERIF_CACHE
    if _VERIF_CACHE is not None:
        return _VERIF_CACHE
    resultat: dict = {}
    chemin = DATA / "verif_examinateur.json"
    if not chemin.exists():
        NOTES.append(
            "Le fichier ``verif_examinateur.json`` est absent de ``website/data/`` : "
            "la section « Fidélité du correcteur (test sans bruit HTR) » est vide."
        )
    else:
        try:
            import json

            resultat = json.loads(chemin.read_text(encoding="utf-8"))
        except Exception as exc:
            NOTES.append(f"Lecture de ``verif_examinateur.json`` impossible : {exc}")
    _VERIF_CACHE = resultat
    return resultat


def triple(c: dict, cle: str) -> tuple:
    """(moyenne, borne basse, borne haute) d'une métrique d'un run.

    Args:
        c: bloc d'un run dans un JSON d'agrégats (``{cle: {"mean", "ci95"}}``).
        cle: clé de la métrique.

    Returns:
        Le triple ; éléments « nan » si la métrique est absente (affiché « — »).
    """
    entree = c.get(cle) or {}
    ci = entree.get("ci95") or [float("nan")] * 2
    return entree.get("mean", float("nan")), ci[0], ci[1]


def runs_codage(codage_json: dict) -> list[str]:
    """Noms des runs de codage dans l'ordre d'affichage (sans ``@corpus``).

    Args:
        codage_json: agrégats de :func:`charger_codage`.

    Returns:
        Les runs principaux (``@corpus`` à part) ; liste vide si rien.
    """
    return [run for run in codage_json if not run.endswith("@corpus")]


def libelle_run(run: str) -> str:
    """Libellé court d'un run (figures et tableaux).

    Inconnu → le nom brut (ex. un run ``<run>@corpus`` ou un nouveau nom).
    """
    return LIBELLES.get(run, run)


def couleur_run(index: int) -> str:
    """Couleur stable du run n° ``index``."""
    return COULEURS_CODAGE[index % len(COULEURS_CODAGE)]


def init_matplotlib() -> None:
    """Configure matplotlib pour les figures du site (grille, polices)."""
    import matplotlib as mpl

    mpl.rcParams.update(
        {
            "figure.facecolor": "white",
            "axes.grid": True,
            "grid.alpha": 0.3,
            "axes.axisbelow": True,
            "font.size": 10,
            "axes.titlesize": 12,
            "axes.titleweight": "bold",
            "legend.fontsize": 9,
        }
    )


def enregistrer_figure(fig, nom: str, legende: str = "") -> str:
    """Enregistre une figure dans ``figures/`` et rend l'insertion Markdown.

    Les figures sont régénérées à **chaque** rendu (le dossier est ignoré
    par Git) : aucune figure figée n'est versionnée dans le dépôt.

    Args:
        fig: figure matplotlib à enregistrer.
        nom: nom de fichier (sans extension).
        legende: légende de la figure (texte de l'image).

    Returns:
        L'insertion Markdown de la figure, à évaluer dans la page.
    """
    import matplotlib.pyplot as plt

    dossier = Path(__file__).resolve().parent / "figures"
    dossier.mkdir(exist_ok=True)
    chemin = dossier / f"{nom}.png"
    fig.savefig(chemin, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return f"![{legende or ' '}](figures/{chemin.name})"


def num(x: object, d: int = 3) -> str:
    """Formate un nombre à ``d`` décimales ; « — » si la valeur est absente."""
    if x is None or (isinstance(x, float) and pd.isna(x)):
        return "—"
    return f"{float(x):.{d}f}"


def ic(valeur: object, bas: object, haut: object, d: int = 3) -> str:
    """Moyenne et IC 95 % : ``valeur [bas ; haut]`` (ou « — »)."""
    if valeur is None or (isinstance(valeur, float) and pd.isna(valeur)):
        return "—"
    return f"{num(valeur, d)} [{num(bas, d)} ; {num(haut, d)}]"


def _nan(x: object) -> bool:
    """Vrai si la valeur est absente/NaN (affiché « — »)."""
    if x is None:
        return True
    try:
        return bool(pd.isna(x))
    except (TypeError, ValueError):
        return False


def pct(x: object, d: int = 1) -> str:
    """Formate une proportion en pourcentage : ``82.9 %`` (ou « — »)."""
    if _nan(x):
        return "—"
    return f"{100.0 * float(x):.{d}f} %"


def pct_ic(valeur: object, bas: object, haut: object, d: int = 1) -> str:
    """Pourcentage avec IC 95 % entre crochets : ``82.9 % [82.7 % ; 83.2 %]``."""
    if _nan(valeur):
        return "—"
    return f"{pct(valeur, d)} [{pct(bas, d)} ; {pct(haut, d)}]"


def _rangs(v: np.ndarray) -> np.ndarray:
    """Rangs (1..n) avec moyenne des rangs en cas d'égalité (ties)."""
    ordre = np.argsort(v, kind="mergesort")
    tri = v[ordre]
    rangs = np.empty(len(v), dtype=float)
    i = 0
    while i < len(v):
        j = i
        while j + 1 < len(v) and tri[j + 1] == tri[i]:
            j += 1
        rangs[ordre[i : j + 1]] = (i + j) / 2.0 + 1.0
        i = j + 1
    return rangs


def pearson(x: np.ndarray, y: np.ndarray) -> float:
    """Coefficient de corrélation de Pearson ; NaN si variance nulle."""
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    if len(x) < 2 or np.std(x) == 0 or np.std(y) == 0:
        return float("nan")
    return float(np.corrcoef(x, y)[0, 1])


def spearman(x: np.ndarray, y: np.ndarray) -> float:
    """Coefficient de corrélation de Spearman (Pearson sur les rangs)."""
    return pearson(_rangs(np.asarray(x, dtype=float)), _rangs(np.asarray(y, dtype=float)))


def kendall_tau(x: np.ndarray, y: np.ndarray) -> float:
    """Tau-b de Kendall (corrigé des égalités) ; NaN si n < 2.

    Calcul O(n²) en boucle vectorisée — sans problème jusqu'à ~10 000 copies.
    """
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    n = len(x)
    if n < 2:
        return float("nan")
    conc = disc = 0.0
    for i in range(n - 1):
        dx = x[i + 1 :] - x[i]
        dy = y[i + 1 :] - y[i]
        conc += float(np.sum((dx > 0) & (dy > 0)) + np.sum((dx < 0) & (dy < 0)))
        disc += float(np.sum((dx > 0) & (dy < 0)) + np.sum((dx < 0) & (dy > 0)))
    n0 = n * (n - 1) / 2.0

    def _paires_liees(v: np.ndarray) -> float:
        comptes = pd.Series(v).value_counts()
        return float(np.sum(comptes * (comptes - 1)) / 2.0)

    n1, n2 = _paires_liees(x), _paires_liees(y)
    denom = math.sqrt((n0 - n1) * (n0 - n2))
    return (conc - disc) / denom if denom > 0 else float("nan")


def pente_r2(x: np.ndarray, y: np.ndarray) -> tuple[float, float]:
    """(pente, R²) de la régression linéaire ordinaire ; NaN si variance nulle."""
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    if len(x) < 2 or np.std(x) == 0:
        return float("nan"), float("nan")
    b1 = float(np.cov(x, y, ddof=0)[0, 1] / np.var(x, ddof=0))
    y_hat = b1 * (x - x.mean()) + y.mean()
    sse = float(np.sum((y - y_hat) ** 2))
    sst = float(np.sum((y - y.mean()) ** 2))
    return b1, (1.0 - sse / sst) if sst > 0 else float("nan")


def wilson(k: float, n: float, z: float = 1.959964) -> tuple[float, float, float]:
    """Intervalle de Wilson à 95 % d'une proportion k/n (simple, deff = 1)."""
    if n == 0:
        return float("nan"), float("nan"), float("nan")
    p = k / n
    denom = 1.0 + z * z / n
    centre = p + z * z / (2.0 * n)
    marge = z * math.sqrt(p * (1.0 - p) / n + z * z / (4.0 * n * n))
    return p, max(0.0, (centre - marge) / denom), min(1.0, (centre + marge) / denom)


def ks_stat(a: np.ndarray, b: np.ndarray) -> tuple[float, float]:
    """Test de Kolmogorov–Smirnov à deux échantillons (D, p asymptotique)."""
    a = np.sort(np.asarray(a, dtype=float))
    b = np.sort(np.asarray(b, dtype=float))
    n1, n2 = len(a), len(b)
    if n1 == 0 or n2 == 0:
        return float("nan"), float("nan")
    toutes = np.concatenate([a, b])
    d = float(np.max(np.abs(np.searchsorted(a, toutes) / n1 - np.searchsorted(b, toutes) / n2)))
    n_ens = n1 * n2 / (n1 + n2)
    lam = (math.sqrt(n_ens) + 0.12 + 0.11 / math.sqrt(n_ens)) * d
    p = 0.0
    for k in range(1, 101):
        terme = 2.0 * ((-1) ** (k - 1)) * math.exp(-2.0 * k * k * lam * lam)
        p += terme
        if abs(terme) < 1e-10:
            break
    return d, min(max(p, 0.0), 1.0)


def _html_gras(texte: str) -> str:
    """Échappe le texte et convertit le Markdown **gras** en <strong>."""
    import html
    import re

    return re.sub(r"\*\*(.+?)\*\*", r"<strong>\1</strong>", html.escape(texte))


def _cell_html(c) -> str:
    """HTML d'une cellule : string (**gras** toléré) ou `(texte, href)` → lien."""
    import html

    if isinstance(c, tuple):
        texte, href = c
        return f'<a href="{html.escape(href, quote=True)}">{_html_gras(texte)}</a>'
    return _html_gras(c)


def table_html(entetes: list[str], lignes: list[list], legende: str = "") -> str:
    """Construit un tableau HTML (style Bootstrap de Quarto) pour la page.

    Args:
        entetes: libellés des colonnes.
        lignes: cellules du tableau (déjà formatées ; **gras** toléré, et
            cellules lien ``(texte, href)``).
        legende: texte de légende ajouté sous le tableau.

    Returns:
        La chaîne HTML, à afficher via ``IPython.display.HTML``.
    """
    thead = "".join(f'<th scope="col">{_html_gras(e)}</th>' for e in entetes)
    body = "".join(
        "<tr>" + "".join(f"<td>{_cell_html(c)}</td>" for c in ligne) + "</tr>" for ligne in lignes
    )
    resultat = (
        '<div class="table-responsive"><table class="table table-sm">'
        f"<thead><tr>{thead}</tr></thead><tbody>{body}</tbody></table></div>"
    )
    if legende:
        resultat += f'<p class="small text-muted">{_html_gras(legende)}</p>'
    return resultat


def callout_html(niveau: str, titre: str, corps: str) -> str:
    """Construit une callout HTML (classement des classes de Quarto).

    Args:
        niveau: ``note`` / ``tip`` / ``success`` / ``warning`` / ``danger``.
        titre: titre court (**gras** toléré).
        corps: corps de texte (**gras** toléré, sauts de ligne conservés).

    Returns:
        La chaîne HTML, à afficher via ``IPython.display.HTML``.
    """
    icone = {
        "note": "fa-circle-info",
        "tip": "fa-lightbulb",
        "success": "fa-circle-check",
        "warning": "fa-triangle-exclamation",
        "danger": "fa-circle-exclamation",
    }.get(niveau, "fa-circle-info")
    corps_html = _html_gras(corps).replace("\n", "<br>")
    return (
        f'<div class="callout callout-{niveau} default">'
        f'<div class="callout-header"><i class="fa-solid {icone}"></i> '
        f'<div class="callout-title">{_html_gras(titre)}</div></div>'
        f'<div class="callout-body">{corps_html}</div></div>'
    )


def items_html(points: list[str]) -> str:
    """Construit une liste à puces HTML (points en Markdown léger, **gras** toléré)."""
    return "<ul>" + "".join(f"<li>{_html_gras(p)}</li>" for p in points) + "</ul>"


def bloc_notes() -> str:
    """Callout HTML « incidents rencontrés » en fin de page (vide sinon)."""
    import html
    import re

    if not NOTES:
        return ""
    items = "<br>".join(
        "• " + re.sub(r"``(.+?)``", r"<code>\1</code>", html.escape(n)) for n in NOTES
    )
    return callout_html(
        "note",
        "Incidents rencontrés au chargement",
        f"La page reste rendable, les valeurs manquantes sont « — ».\n{items}",
    )
