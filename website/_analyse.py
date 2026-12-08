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

from pathlib import Path

import pandas as pd

#: Dossier des agrégats versionnés avec le site (aucune donnée d'élève).
DATA: Path = Path(__file__).resolve().parent / "data"

#: Incidents rencontrés au chargement, affichés en fin de page par
#: :func:`bloc_notes`.
NOTES: list[str] = []

#: Les 7 runs de la matrice, dans l'ordre d'affichage :
#: ``nom du run`` → ``(segmenteur, transcribeur)``.
RUNS: dict[str, tuple[str, str]] = {
    "cmp_blla_default_trocr-large-fr": ("BLLA (défaut)", "TrOCR large FR"),
    "cmp_blla_filt_off_trocr-large-fr": ("BLLA (filtres off)", "TrOCR large FR"),
    "cmp_legacy_default_trocr-large-fr": ("Legacy", "TrOCR large FR"),
    "cmp_blla_default_trocr-large-en": ("BLLA (défaut)", "TrOCR large EN"),
    "cmp_legacy_default_trocr-large-en": ("Legacy", "TrOCR large EN"),
    "cmp_blla_default_trocr-small-fr": ("BLLA (défaut)", "TrOCR small FR"),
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
    "cmp_blla_default_trocr-small-fr": "BLLA × small FR",
    "cmp_legacy_default_trocr-small-fr": "Legacy × small FR",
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


def _html_gras(texte: str) -> str:
    """Échappe le texte et convertit le Markdown **gras** en <strong>."""
    import html
    import re

    return re.sub(r"\*\*(.+?)\*\*", r"<strong>\1</strong>", html.escape(texte))


def table_html(entetes: list[str], lignes: list[list[str]], legende: str = "") -> str:
    """Construit un tableau HTML (style Bootstrap de Quarto) pour la page.

    Args:
        entetes: libellés des colonnes.
        lignes: cellules du tableau (déjà formatées ; **gras** toléré).
        legende: texte de légende ajouté sous le tableau.

    Returns:
        La chaîne HTML, à afficher via ``IPython.display.HTML``.
    """
    thead = "".join(f'<th scope="col">{_html_gras(e)}</th>' for e in entetes)
    body = "".join(
        "<tr>" + "".join(f"<td>{_html_gras(c)}</td>" for c in ligne) + "</tr>" for ligne in lignes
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
