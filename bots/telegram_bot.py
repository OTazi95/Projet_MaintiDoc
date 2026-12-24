"""Client Bot Telegram léger connecté à l'API sécurisée FastAPI de MaintiDoc (Étape 7).

Utilisation (uniquement si TELEGRAM_BOT_TOKEN est défini dans .env) :
    python -m bots.telegram_bot

Respecte intégralement l'authentification JWT et la validation humaine explicite :
- Tout message texte interroge POST /ask.
- Si un brouillon de ticket est préparé, l'opérateur doit envoyer `/approuver <thread_id>` ou `/refuser <thread_id>`.
"""
from __future__ import annotations

import logging
import os
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import httpx
from dotenv import load_dotenv

load_dotenv(PROJECT_ROOT / ".env")
logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(message)s")
logger = logging.getLogger("maintidoc.telegram_bot")


def _get_api_jwt(api_url: str, username: str, password: str) -> str:
    """Obtient un jeton JWT auprès de l'API FastAPI MaintiDoc."""
    resp = httpx.post(
        f"{api_url}/auth/token",
        json={"username": username, "password": password},
        timeout=15.0,
    )
    resp.raise_for_status()
    return str(resp.json()["access_token"])


def run_telegram_polling() -> None:
    """Boucle long-polling Telegram légère relayant les demandes vers l'API FastAPI."""
    bot_token = os.getenv("TELEGRAM_BOT_TOKEN", "").strip()
    if not bot_token:
        print(
            "[INFO] TELEGRAM_BOT_TOKEN non défini dans .env. "
            "Ajoutez un jeton BotFather dans .env pour activer le client Telegram.",
            file=sys.stderr,
        )
        sys.exit(1)

    api_url = os.getenv("FASTAPI_URL", "http://127.0.0.1:8000").rstrip("/")
    bot_user = os.getenv("MAINTIDOC_USER_ID", "tech-san-01")
    bot_pass = os.getenv("DEMO_PASS_TECH", "maint-tech-2026")
    jwt_token = _get_api_jwt(api_url, bot_user, bot_pass)
    headers = {"Authorization": f"Bearer {jwt_token}"}

    tg_base = f"https://api.telegram.org/bot{bot_token}"
    offset = 0
    logger.info("Client Telegram MaintiDoc démarré (relié à %s en tant que %s).", api_url, bot_user)

    while True:
        try:
            upd = httpx.get(
                f"{tg_base}/getUpdates",
                params={"offset": offset, "timeout": 25},
                timeout=35.0,
            ).json()
            for item in upd.get("result", []):
                offset = int(item["update_id"]) + 1
                msg = item.get("message") or {}
                chat_id = (msg.get("chat") or {}).get("id")
                text = (msg.get("text") or "").strip()
                if not chat_id or not text:
                    continue

                if text.startswith("/approuver ") or text.startswith("/refuser "):
                    parts = text.split(maxsplit=1)
                    tid = parts[1].strip() if len(parts) > 1 else ""
                    approve = text.startswith("/approuver ")
                    r = httpx.post(
                        f"{api_url}/tickets/decide",
                        json={"thread_id": tid, "approved": approve},
                        headers=headers,
                        timeout=60.0,
                    )
                    reply_txt = (
                        r.json().get("response", {}).get("answer", str(r.json()))
                        if r.status_code == 200
                        else f"Erreur validation ({r.status_code}) : {r.text}"
                    )
                else:
                    r = httpx.post(
                        f"{api_url}/ask",
                        json={"question": text},
                        headers=headers,
                        timeout=120.0,
                    )
                    data = r.json()
                    ans = (data.get("response") or {}).get("answer", "")
                    cits = (data.get("response") or {}).get("citations") or []
                    cit_str = ", ".join(f"{c.get('element_id')} (p.{c.get('page')})" for c in cits)
                    reply_txt = f"{ans}\n\nSources : {cit_str or 'aucune'}"
                    if data.get("pending_approval"):
                        draft = data.get("ticket_draft") or {}
                        tid = data.get("thread_id")
                        reply_txt = (
                            f"⏸️ BROUILLON DE TICKET (validation humaine requise)\n"
                            f"- Équipement : {draft.get('equipment_id')}\n"
                            f"- Titre : {draft.get('title')}\n"
                            f"- Description : {draft.get('description')}\n\n"
                            f"Pour valider : /approuver {tid}\n"
                            f"Pour annuler : /refuser {tid}"
                        )

                httpx.post(
                    f"{tg_base}/sendMessage",
                    json={"chat_id": chat_id, "text": reply_txt[:4000]},
                    timeout=15.0,
                )
        except KeyboardInterrupt:
            logger.info("Arrêt du client Telegram.")
            break
        except Exception as exc:
            logger.warning("Erreur temporaire boucle Telegram : %s", exc)
            time.sleep(3)


if __name__ == "__main__":
    run_telegram_polling()
