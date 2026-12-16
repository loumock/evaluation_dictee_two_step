"""Modèles de vision servis (VLM) via une API compatible OpenAI (llm.lab).

Utilisés par les approches ``end2end`` et ``two_stage``. Le client n'utilise
que la bibliothèque standard (``urllib``) : aucune dépendance ``openai``
nécessaire.

Seuls les appels vont au service interne llm.lab ; les copies (écritures
d'élèves) ne quittent jamais le SSP Cloud.

Nécessite dans l'environnement :
    LLM_BASE_URL  — URL de base de l'API (ex. https://llm.lab.sspcloud.fr/api ;
                    le chemin /chat/completions y est ajouté)
    LLM_API_KEY   — clé d'API
"""

from __future__ import annotations

import base64
import io
import json
import os
import urllib.error
import urllib.request


class ServedModelError(RuntimeError):
    """Erreur d'appel au modèle servi (config manquante, HTTP, format)."""


class ServedVisionModel:
    """VLM multimodal servi via une API compatible OpenAI.

    Args:
        name: nom du modèle tel que servi par llm.lab (champ ``served`` du
            registre, ou un nom arbitraire passé en CLI).

    Raises:
        ServedModelError: si ``LLM_BASE_URL`` / ``LLM_API_KEY`` sont absents.
    """

    def __init__(self, name: str):
        self.name = name
        base = os.environ.get("LLM_BASE_URL", "").strip()
        key = os.environ.get("LLM_API_KEY", "").strip()
        if not base or not key:
            raise ServedModelError(
                "Modèle servi demandé mais LLM_BASE_URL / LLM_API_KEY absents. "
                "Configurez-les (Vault Onyxia ou .env) pour utiliser les approches "
                "end2end / two_stage."
            )
        self._url = base.rstrip("/") + "/chat/completions"
        self._headers = {"Authorization": f"Bearer {key}", "Content-Type": "application/json"}

    # ------------------------------------------------------------------
    def _chat(self, messages: list[dict], temperature: float = 0.0, max_tokens: int = 2048) -> str:
        """Appel ``chat/completions``. Returns: contenu du message.

        Args:
            messages: messages OpenAI (``role``/``content``), le contenu peut
                être une liste de parties (texte + image_url data-URI).
            temperature: température d'échantillonnage.
            max_tokens: nombre maximal de tokens générés.

        Notes:
            ``chat_template_kwargs.enable_thinking = False`` désactive la
            chaîne de raisonnement des modèles reasoning servis (Qwen3) :
            sinon le raisonnement consomme ``max_tokens`` et ``content``
            renvoie ``null`` (piège : les copies exigent une réponse directe,
            pas une réflexion). Les modèles non reasoning l'ignorent.
        """
        payload = {
            "model": self.name,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
            "chat_template_kwargs": {"enable_thinking": False},
        }
        req = urllib.request.Request(
            self._url, data=json.dumps(payload).encode(), headers=self._headers
        )
        try:
            with urllib.request.urlopen(req, timeout=600) as r:
                data = json.load(r)
        except urllib.error.HTTPError as e:
            body = e.read().decode(errors="replace")[:500]
            raise ServedModelError(f"HTTP {e.code} de llm.lab : {body}") from e
        content = data["choices"][0]["message"].get("content")
        if content is None:
            raise ServedModelError(
                f"le modèle servi {self.name!r} n'a pas renvoyé de contenu "
                "(content=null) : le budget max_tokens est probablement "
                "épuisé par le raisonnement avant la réponse."
            )
        return content

    # ------------------------------------------------------------------
    @staticmethod
    def _image_data_uri(im) -> str:
        buf = io.BytesIO()
        im.convert("RGB").save(buf, format="PNG")
        return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()

    def transcribe_page(self, im) -> str:
        """Transcrit une copie entière (two_stage).

        Args:
            im: image PIL de la page.

        Returns:
            La transcription (texte brut, fautes préservées).
        """
        prompt = (
            "Transcris ce manuscrit d'élève tel quel, ligne par ligne, dans "
            "l'ordre de lecture. Reproduis EXACTEMENT les mots écrits, y "
            "compris les fautes d'orthographe, les ratures et les omissions. "
            "N'ajoute rien, ne corrige rien. Réponds uniquement avec la "
            "transcription."
        )
        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "image_url", "image_url": {"url": self._image_data_uri(im)}},
                    {"type": "text", "text": prompt},
                ],
            }
        ]
        return self._chat(messages).strip()

    def code_page(self, im, grid: dict | None = None) -> str:
        """Lit la copie et code les items en une passe (end2end).

        Args:
            im: image PIL de la page.
            grid: grille de codage (dict JSON), ou None.

        Returns:
            Le code renvoyé par le VLM (chaîne brute, à parser par l'appelant).
        """
        if grid:
            grid_text = "Grille de codage : " + json.dumps(grid, ensure_ascii=False)
        else:
            grid_text = ""
        prompt = (
            "Cette copie contient une dictée. Pour chaque item, attribue le "
            "code d'évaluation correspondant en te basant sur la grille "
            'fournie. Réponds au format JSON : {"items": [{"id": .., '
            '"code": ..}, ...]}.\n' + grid_text
        )
        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "image_url", "image_url": {"url": self._image_data_uri(im)}},
                    {"type": "text", "text": prompt},
                ],
            }
        ]
        return self._chat(messages).strip()
