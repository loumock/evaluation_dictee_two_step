"""Garde-fous et chronomètre des commandes lancées par openCode.

Ce script n'utilise que la bibliothèque standard. Il est appelé par la
commande openCode ``/exec`` (``.opencode/command/exec.md``) et ne duplique
aucune logique du lanceur ``launchers/launch_eval.sh``.

Usage :
    uv run scripts/opencode_chrono.py verifier  -- <commande>
    uv run scripts/opencode_chrono.py estimer   -- <commande>
    uv run scripts/opencode_chrono.py lancer    -- <commande>
    uv run scripts/opencode_chrono.py extrapoler --duree 120 --n-test 5 --n-total 3469
    uv run scripts/opencode_chrono.py historique --derniers 5

Codes de sortie : 0 = ok, 2 = commande refusée, 3 = confirmation requise,
4 = exécution longue (passer par le lanceur détaché).
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shlex
import statistics
import subprocess
import sys
import time
from datetime import datetime, timedelta
from pathlib import Path

# --------------------------------------------------------------------------
# Constantes
# --------------------------------------------------------------------------

# Le dossier logs/ ne doit jamais être commité (règle du projet).
HISTORIQUE_DEFAUT = Path(os.environ.get("OPENCODE_TIMINGS", "logs/opencode_timings.jsonl"))
SEUIL_LONG_S = 300.0  # au-delà : lanceur détaché + suivi par --status
BATTEMENT_S = 30.0  # intervalle des messages de progression
TOLERANCE_DEPASSEMENT = 1.5  # alerte si durée réelle > 1,5 x l'estimation

REFUSER, CONFIRMER, OK = "refuser", "confirmer", "ok"
CODES_SORTIE = {OK: 0, REFUSER: 2, CONFIRMER: 3}
CODE_DUREE_LONGUE = 4

# (motif, raison) : commandes toujours refusées.
REGLES_REFUS: list[tuple[str, str]] = [
    (r"\bsudo\b", "pas de droits administrateur"),
    (r"\bgit\s+push\b.*(--force|--force-with-lease|\s-f\b)", "force-push interdit"),
    (
        r"\brm\s+-[a-zA-Z]*[rf][a-zA-Z]*\s+(/|~|\.{1,2}|\*)(\s|$)",
        "suppression récursive trop large",
    ),
    (
        r"\b(pip3?|conda|mamba)\s+install\b|python3?\s+-m\s+pip\b",
        "uv est le seul gestionnaire d'environnement (uv sync / uv add)",
    ),
    (
        r"\bkill\s+(-\S+\s+)*\d+",
        "ne jamais arrêter un run par son PID : launch_eval.sh --config <cfg> --stop",
    ),
    (r"\bgit\s+add\s+(-A|--all|\.)(\s|$)", "ajouter les fichiers un par un"),
    (
        r"\bgit\s+add\b.*(\.env\b|\bdata/|\blogs/|\.jsonl\b|checkpoint)",
        "données, logs, checkpoints et .env ne sont jamais commités",
    ),
    (r"\b(cat|less|more|head|tail|bat)\s+\S*\.env\b", "ne jamais afficher .env"),
    (r"^\s*(printenv|env)\s*($|\|)", "ne jamais lister l'environnement (secrets)"),
    (
        r"echo\s+.*\$\{?(LLM_API_KEY|LANGFUSE_\w+|AWS_\w+)",
        "ne jamais afficher un secret",
    ),
    (
        r"\b(scp|rsync|sftp|nc|ncat)\b|\bgh\s+gist\b",
        "les données ne quittent jamais le SSP Cloud",
    ),
    (
        r"\bcurl\b.*(\s-T\b|--upload-file|--data-binary\s+@|\s-F\s+\S*@|\s-d\s+@)",
        "les données ne quittent jamais le SSP Cloud",
    ),
    (r"\b(curl|wget)\b.*\|\s*(ba|z)?sh\b", "pas d'exécution de script distant"),
]

# (motif, raison) : commandes à confirmer auprès de l'utilisateur.
REGLES_CONFIRMATION: list[tuple[str, str]] = [
    (
        r"^(?!.*--limit).*scripts/run_(htr_)?benchmark\.py",
        "run complet (~15 h selon le README) : passer par launchers/launch_eval.sh",
    ),
    (r"scripts/finetune_htr_scoledit\.py", "fine-tuning : GPU H100, long et coûteux"),
    (r"scripts/export_predictions\.py", "écriture sur le S3 partagé"),
    (r"\bgit\s+push\b", "vérifier d'abord que le diff ne contient rien de sensible"),
    (r"\brm\b.*\.jsonl", "supprimer un .jsonl fait repartir le run de zéro"),
]


# --------------------------------------------------------------------------
# Sécurité
# --------------------------------------------------------------------------


def verifier_commande(commande: str) -> tuple[str, str]:
    """Classe une commande selon les règles de sécurité du projet.

    Args:
        commande: ligne de commande complète, telle que tapée dans un terminal.

    Returns:
        Un couple (décision, raison). La décision vaut "refuser", "confirmer"
        ou "ok" ; la raison est vide quand la décision est "ok".
    """
    for motif, raison in REGLES_REFUS:
        if re.search(motif, commande):
            return REFUSER, raison
    for motif, raison in REGLES_CONFIRMATION:
        if re.search(motif, commande):
            return CONFIRMER, raison
    return OK, ""


def nettoyer_commande(morceaux: list[str]) -> list[str]:
    """Retire le séparateur ``--`` laissé par argparse en tête de commande.

    Args:
        morceaux: liste brute des arguments qui suivent la sous-commande.

    Returns:
        La commande sous forme de liste d'arguments (argv), sans ``--``.
    """
    if morceaux and morceaux[0] == "--":
        return morceaux[1:]
    return morceaux


# --------------------------------------------------------------------------
# Historique des durées
# --------------------------------------------------------------------------


def lire_historique(chemin: Path) -> list[dict]:
    """Lit l'historique des durées mesurées.

    Args:
        chemin: fichier JSONL, une mesure par ligne.

    Returns:
        La liste des mesures valides, de la plus ancienne à la plus récente.
        Liste vide si le fichier n'existe pas ; les lignes corrompues sont
        ignorées.
    """
    if not chemin.exists():
        return []
    mesures = []
    for ligne in chemin.read_text(encoding="utf-8").splitlines():
        try:
            mesures.append(json.loads(ligne))
        except json.JSONDecodeError:
            continue
    return mesures


def ajouter_mesure(chemin: Path, commande: str, duree_s: float, code: int) -> None:
    """Ajoute une mesure de durée à l'historique, avec écriture immédiate.

    Args:
        chemin: fichier JSONL de l'historique (créé s'il est absent).
        commande: ligne de commande mesurée.
        duree_s: durée réelle en secondes.
        code: code de retour de la commande.

    Returns:
        Rien. Écrit une ligne puis force l'écriture sur disque (flush + fsync),
        comme le benchmark du projet.
    """
    chemin.parent.mkdir(parents=True, exist_ok=True)
    mesure = {
        "date": datetime.now().isoformat(timespec="seconds"),
        "commande": commande,
        "duree_s": round(duree_s, 1),
        "code": code,
    }
    with open(chemin, "a", encoding="utf-8") as f:
        f.write(json.dumps(mesure, ensure_ascii=False) + "\n")
        f.flush()
        os.fsync(f.fileno())


# --------------------------------------------------------------------------
# Estimation du temps
# --------------------------------------------------------------------------


def estimer_duree(commande: str, historique: list[dict], nb_max: int = 5) -> float | None:
    """Estime la durée d'une commande d'après ses exécutions passées.

    Args:
        commande: ligne de commande à estimer (comparée à l'identique).
        historique: mesures lues par ``lire_historique``.
        nb_max: nombre de mesures récentes réussies à prendre en compte.

    Returns:
        La médiane des durées en secondes, ou None si la commande n'a jamais
        été mesurée avec succès.
    """
    durees = [
        m["duree_s"]
        for m in historique
        if m.get("commande") == commande and m.get("code") == 0
    ][-nb_max:]
    return statistics.median(durees) if durees else None


def extrapoler_duree(duree_test_s: float, n_test: int, n_total: int) -> float:
    """Extrapole la durée d'un run complet à partir d'un petit test.

    Args:
        duree_test_s: durée mesurée sur le test, en secondes.
        n_test: nombre de copies du test (ex. ``--limit 5``).
        n_total: nombre de copies du run complet.

    Returns:
        La durée estimée du run complet, en secondes (extrapolation linéaire,
        ordre de grandeur : relances et goulots de concurrence l'allongent).
    """
    return duree_test_s * n_total / max(n_test, 1)


def classer_duree(estimation_s: float | None) -> str:
    """Range une estimation dans une catégorie d'usage.

    Args:
        estimation_s: durée estimée en secondes, ou None si inconnue.

    Returns:
        "inconnue", "courte" (exécution directe) ou "longue" (lanceur détaché
        puis suivi avec --status).
    """
    if estimation_s is None:
        return "inconnue"
    return "longue" if estimation_s >= SEUIL_LONG_S else "courte"


# --------------------------------------------------------------------------
# Affichage
# --------------------------------------------------------------------------


def formater_duree(secondes: float) -> str:
    """Met une durée en forme lisible.

    Args:
        secondes: durée en secondes.

    Returns:
        Une chaîne comme "45s", "03min 05s" ou "1h 23min 05s".
    """
    total = int(round(secondes))
    heures, reste = divmod(total, 3600)
    minutes, sec = divmod(reste, 60)
    if heures:
        return f"{heures}h {minutes:02d}min {sec:02d}s"
    if minutes:
        return f"{minutes:02d}min {sec:02d}s"
    return f"{sec}s"


def decrire_progression(ecoule_s: float, estimation_s: float | None) -> str:
    """Décrit l'avancement d'une commande en cours.

    Args:
        ecoule_s: temps écoulé depuis le lancement, en secondes.
        estimation_s: durée estimée en secondes, ou None si inconnue.

    Returns:
        Un message d'une ligne : temps écoulé, estimation, pourcentage, heure
        de fin prévue, et une alerte en cas de dépassement net.
    """
    if estimation_s is None:
        return f"[chrono] écoulé {formater_duree(ecoule_s)} (estimation inconnue)"
    pourcent = min(100, int(100 * ecoule_s / max(estimation_s, 1)))
    restant = max(estimation_s - ecoule_s, 0)
    fin = (datetime.now() + timedelta(seconds=restant)).strftime("%H:%M")
    message = (
        f"[chrono] écoulé {formater_duree(ecoule_s)} / estimé "
        f"{formater_duree(estimation_s)} ({pourcent} %), fin vers {fin}"
    )
    if ecoule_s > TOLERANCE_DEPASSEMENT * estimation_s:
        message += " | DÉPASSEMENT : prévenir l'utilisateur"
    return message


# --------------------------------------------------------------------------
# Exécution
# --------------------------------------------------------------------------


def executer_avec_chrono(
    argv: list[str], estimation_s: float | None, battement_s: float = BATTEMENT_S
) -> tuple[int, float]:
    """Exécute une commande en affichant régulièrement sa progression.

    Args:
        argv: commande et arguments (pas de shell : pas de pipe ni de &&).
        estimation_s: durée estimée en secondes, ou None si inconnue.
        battement_s: intervalle entre deux messages de progression (stderr).

    Returns:
        Un couple (code de retour, durée réelle en secondes). Un Ctrl-C arrête
        proprement le processus enfant.
    """
    debut = time.monotonic()
    processus = subprocess.Popen(argv)
    try:
        while True:
            try:
                code = processus.wait(timeout=battement_s)
                break
            except subprocess.TimeoutExpired:
                message = decrire_progression(time.monotonic() - debut, estimation_s)
                print(message, file=sys.stderr, flush=True)
    except KeyboardInterrupt:
        processus.terminate()
        code = processus.wait()
    return code, time.monotonic() - debut


# --------------------------------------------------------------------------
# Sous-commandes
# --------------------------------------------------------------------------


def cmd_verifier(args: argparse.Namespace) -> int:
    """Sous-commande ``verifier`` : applique les règles de sécurité.

    Args:
        args: arguments argparse, avec ``commande`` (liste d'arguments).

    Returns:
        0 si ok, 2 si refusée, 3 si une confirmation est requise.
    """
    commande = shlex.join(nettoyer_commande(args.commande))
    decision, raison = verifier_commande(commande)
    print(f"{decision}: {raison}" if raison else decision)
    return CODES_SORTIE[decision]


def cmd_estimer(args: argparse.Namespace) -> int:
    """Sous-commande ``estimer`` : affiche la durée attendue d'une commande.

    Args:
        args: arguments argparse, avec ``commande`` et ``historique``.

    Returns:
        Toujours 0. Affiche l'estimation et sa catégorie.
    """
    commande = shlex.join(nettoyer_commande(args.commande))
    estimation = estimer_duree(commande, lire_historique(args.historique))
    print(f"classe: {classer_duree(estimation)}")
    if estimation is None:
        print("estimation: inconnue (tester avec --limit 5 puis `extrapoler`)")
    else:
        print(f"estimation: {formater_duree(estimation)}")
    return 0


def cmd_extrapoler(args: argparse.Namespace) -> int:
    """Sous-commande ``extrapoler`` : durée d'un run complet d'après un test.

    Args:
        args: arguments argparse, avec ``duree``, ``n_test`` et ``n_total``.

    Returns:
        Toujours 0. Affiche l'estimation et sa catégorie.
    """
    estimation = extrapoler_duree(args.duree, args.n_test, args.n_total)
    print(f"classe: {classer_duree(estimation)}")
    print(f"estimation: {formater_duree(estimation)} (linéaire, ordre de grandeur)")
    return 0


def cmd_historique(args: argparse.Namespace) -> int:
    """Sous-commande ``historique`` : affiche les dernières durées mesurées.

    Args:
        args: arguments argparse, avec ``historique`` et ``derniers``.

    Returns:
        Toujours 0. Affiche « aucune mesure » si l'historique est vide.
    """
    mesures = lire_historique(args.historique)[-args.derniers :]
    if not mesures:
        print("aucune mesure")
        return 0
    for m in mesures:
        print(
            f"{m['date']}  {formater_duree(m['duree_s']):>12}  "
            f"code={m['code']}  {m['commande']}"
        )
    return 0


def cmd_lancer(args: argparse.Namespace) -> int:
    """Sous-commande ``lancer`` : vérifie, estime, exécute et mesure.

    Args:
        args: arguments argparse, avec ``commande``, ``historique``,
            ``confirme``, ``direct`` et ``battement``.

    Returns:
        Le code de retour de la commande, ou 2 (refusée), 3 (confirmation
        requise), 4 (durée longue : utiliser le lanceur détaché).
    """
    argv = nettoyer_commande(args.commande)
    commande = shlex.join(argv)

    decision, raison = verifier_commande(commande)
    if decision == REFUSER:
        print(f"refusé: {raison}")
        return CODES_SORTIE[REFUSER]
    if decision == CONFIRMER and not args.confirme:
        print(f"confirmation requise: {raison} (relancer avec --confirme)")
        return CODES_SORTIE[CONFIRMER]

    estimation = estimer_duree(commande, lire_historique(args.historique))
    print(f"[chrono] classe: {classer_duree(estimation)}", file=sys.stderr)
    if estimation is not None:
        print(f"[chrono] estimation: {formater_duree(estimation)}", file=sys.stderr)
    if classer_duree(estimation) == "longue" and not args.direct:
        print("durée longue: lancer via launchers/launch_eval.sh, puis --status")
        return CODE_DUREE_LONGUE

    code, duree = executer_avec_chrono(argv, estimation, args.battement)
    ajouter_mesure(args.historique, commande, duree, code)
    print(f"[chrono] terminé en {formater_duree(duree)} (code {code})", file=sys.stderr)
    return code


# --------------------------------------------------------------------------
# Point d'entrée
# --------------------------------------------------------------------------


def construire_parseur() -> argparse.ArgumentParser:
    """Construit l'interface en ligne de commande.

    Returns:
        Le parseur argparse, avec une sous-commande par action.
    """
    parseur = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sous = parseur.add_subparsers(dest="action", required=True)

    def ajouter(nom: str, fonction, avec_commande: bool = False):
        p = sous.add_parser(nom)
        p.set_defaults(fonction=fonction)
        p.add_argument("--historique", type=Path, default=HISTORIQUE_DEFAUT)
        if avec_commande:
            p.add_argument("commande", nargs=argparse.REMAINDER)
        return p

    ajouter("verifier", cmd_verifier, avec_commande=True)
    ajouter("estimer", cmd_estimer, avec_commande=True)

    lancer = ajouter("lancer", cmd_lancer)
    lancer.add_argument("--confirme", action="store_true", help="confirmation donnée")
    lancer.add_argument("--direct", action="store_true", help="ignorer le seuil 'long'")
    lancer.add_argument("--battement", type=float, default=BATTEMENT_S)
    lancer.add_argument("commande", nargs=argparse.REMAINDER)

    extra = ajouter("extrapoler", cmd_extrapoler)
    extra.add_argument("--duree", type=float, required=True, help="durée du test (s)")
    extra.add_argument("--n-test", type=int, required=True)
    extra.add_argument("--n-total", type=int, required=True)

    hist = ajouter("historique", cmd_historique)
    hist.add_argument("--derniers", type=int, default=5)
    return parseur


def main(argv: list[str] | None = None) -> int:
    """Point d'entrée du script.

    Args:
        argv: arguments de la ligne de commande (``sys.argv[1:]`` par défaut).

    Returns:
        Le code de sortie du processus.
    """
    args = construire_parseur().parse_args(argv)
    return args.fonction(args)


if __name__ == "__main__":
    sys.exit(main())
