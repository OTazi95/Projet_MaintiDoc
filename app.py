"""Application Streamlit MaintiDoc — Plateforme Agentique Multimodale (Étapes 1 à 7)."""
from __future__ import annotations

import json
import time
import uuid
from typing import Any

import pandas as pd
import streamlit as st
from langgraph.checkpoint.memory import MemorySaver
from langgraph.types import Command

from agents.graph import build_maintidoc_graph, make_initial_state
from eval.evaluate import EVAL_REPORT_PATH
from ingest import ingest_pdf
from mcp_server.server import generate_approval_token
from rag.config import (
    DEFAULT_PDF_PATH,
    MAX_LLM_CALLS,
    MAX_MCP_CALLS,
    TEXT_COLLECTION,
    VISUAL_COLLECTION,
    OllamaModelError,
    get_compute_device,
    get_document_id,
    verify_ollama_model,
)
from rag.qdrant_store import count_collection_points, get_qdrant_client
from rag.rerank import DEFAULT_ADAPTER_PATH
from rag.retrieval import resolve_image_path
from security.audit_log import compute_monitoring_metrics, log_audit_event, read_audit_logs
from security.auth import can_access_groups, has_permission, list_demo_profiles

st.set_page_config(page_title="MaintiDoc | Plateforme Agentique SAN", page_icon="🛠️", layout="wide")
st.title("MaintiDoc · Assistant multimodal et agentique SAN")
st.caption(
    "RAG multimodal Qdrant (BGE-M3 + BM25 + CLIP + Reranker adapté), LangGraph 3 agents, "
    "MCP stdio avec validation humaine HMAC, contrôle RBAC et observabilité."
)


@st.cache_resource
def get_verified_ollama_model() -> str:
    """Vérifie une seule fois par session serveur la présence du modèle configuré dans OLLAMA_MODEL."""
    return verify_ollama_model()


@st.cache_resource
def get_cached_qdrant() -> tuple[Any, str]:
    """Ouvre et conserve la connexion Qdrant (Docker localhost:6333 ou fallback local ./qdrant_data)."""
    return get_qdrant_client()


@st.cache_resource
def get_compiled_graph() -> Any:
    """Initialise une seule fois le graphe LangGraph et son MemorySaver pour la session."""
    return build_maintidoc_graph(checkpointer=MemorySaver())


try:
    ACTIVE_MODEL = get_verified_ollama_model()
except OllamaModelError as err:
    st.error(f"Configuration Ollama bloquante :\n\n{err}")
    st.stop()

graph = get_compiled_graph()

try:
    qdrant_client, qdrant_mode = get_cached_qdrant()
    n_text_pts = count_collection_points(qdrant_client, TEXT_COLLECTION, get_document_id())
    n_vis_pts = count_collection_points(qdrant_client, VISUAL_COLLECTION, get_document_id())
except Exception as q_err:
    st.error(f"Impossible d'accéder à Qdrant : {q_err}")
    st.stop()

profiles = list_demo_profiles()
profile_map = {p.user_id: p for p in profiles}

with st.sidebar:
    st.header("Authentification & RBAC (Étape 5)")
    selected_uid = st.selectbox(
        "Profil utilisateur actif",
        options=list(profile_map.keys()),
        format_func=lambda uid: f"{uid} ({profile_map[uid].role})",
    )
    active_user = profile_map[selected_uid]
    st.caption(
        f"Groupes d'accès : `{', '.join(active_user.access_groups)}`  \n"
        f"Permissions : `{', '.join(active_user.permissions)}`"
    )

    st.divider()
    st.header("Configuration & Index")
    st.success(f"Modèle actif (`OLLAMA_MODEL`) : `{ACTIVE_MODEL}`")
    st.caption(f"Périphérique : `{get_compute_device()}` | Mode Qdrant : `{qdrant_mode}`")

    col_a, col_b = st.columns(2)
    col_a.metric("Points texte/tab", n_text_pts)
    col_b.metric("Points visuels", n_vis_pts)

    is_cuda_device = get_compute_device() == "cuda"
    use_reranker = st.checkbox(
        "Activer le reranker BGE-v2-m3",
        value=is_cuda_device,
        help="Désactivé par défaut sur CPU pour réduire la latence ; cochez pour activer le reclassement CrossEncoder.",
    )
    adapter_exists = DEFAULT_ADAPTER_PATH.is_file()
    use_adapted_reranker = st.checkbox(
        "Utiliser l'adaptateur reranker fine-tuné (Étape 6)",
        value=adapter_exists and use_reranker,
        disabled=not (use_reranker and adapter_exists),
    )
    max_images = st.slider("Schémas max transmis au VLM", min_value=0, max_value=2, value=1)

    st.divider()
    st.subheader("Ingestion du manuel")
    reset_idx = st.checkbox("Réinitialiser les collections (--reset)", value=False)
    if st.button("Indexer / Mettre à jour le PDF"):
        with st.spinner("Ingestion PyMuPDF → BGE-M3 + CLIP → Qdrant..."):
            summary = ingest_pdf(pdf_path=DEFAULT_PDF_PATH, reset=reset_idx)
        st.success(
            f"Indexation terminée : {summary['total_text_in_qdrant']} points texte, "
            f"{summary['total_visual_in_qdrant']} schémas/images."
        )
        st.rerun()

tab_assistant, tab_eval, tab_monitor = st.tabs(
    [
        "💬 Assistant & Tickets MCP",
        "📊 Évaluation & Fine-tuning (Étape 6)",
        "🛡️ Monitoring & Audit RBAC (Étapes 5 & 7)",
    ]
)

with tab_assistant:
    if n_text_pts == 0:
        st.warning(
            "La collection Qdrant `maintidoc_text` est vide. Cliquez sur **Indexer / Mettre à jour le PDF** "
            "dans la barre latérale (ou lancez `python ingest.py`) avant de poser une question."
        )

    left_col, right_col = st.columns([3, 2])
    with left_col:
        question = st.text_area(
            "Demande de l'opérateur",
            value="Que signifie AL-01 ?",
            height=100,
        )
        equipment_id = st.text_input("Identifiant équipement", value="SAN-LAB-2000")

    with right_col:
        uploaded_photo = st.file_uploader(
            "Photographie éventuelle (panneau, voyant, étiquette)",
            type=["png", "jpg", "jpeg", "webp"],
        )
        user_img_bytes = uploaded_photo.getvalue() if uploaded_photo is not None else None
        if user_img_bytes is not None:
            st.image(user_img_bytes, caption="Photo jointe par l'opérateur", width=280)

    if st.button(f"Générer la réponse avec {ACTIVE_MODEL}", type="primary"):
        if not question.strip():
            st.warning("Veuillez saisir une question.")
            st.stop()

        thread_id = str(uuid.uuid4())
        st.session_state["active_thread_id"] = thread_id
        config = {"configurable": {"thread_id": thread_id}}

        init_state = make_initial_state(
            question=question.strip(),
            image_bytes=user_img_bytes,
            equipment_id=equipment_id.strip() or "SAN-LAB-2000",
            use_reranker=use_reranker,
            max_images=max_images,
            user_id=active_user.user_id,
            user_role=active_user.role,
            access_groups=active_user.access_groups,
            use_adapted_reranker=use_adapted_reranker,
        )
        try:
            t0 = time.monotonic()
            with st.spinner(f"Exécution du graphe agentique avec {ACTIVE_MODEL}..."):
                graph.invoke(init_state, config=config)
            latency = time.monotonic() - t0

            snap_after = graph.get_state(config)
            s_vals = dict(snap_after.values or {})
            pending = bool(snap_after.next and "human_approval" in snap_after.next)
            resp_logged = s_vals.get("final_response") or s_vals.get("draft_answer") or {}
            is_rbac_deny = (
                resp_logged.get("status") == "refused"
                and not can_access_groups(active_user.access_groups, ["maintenance", "admin_san"])
            )
            log_audit_event(
                event_type="rbac_denied" if is_rbac_deny else ("ticket_draft" if pending else "rag_query"),
                user_id=active_user.user_id,
                role=active_user.role,
                access_groups=active_user.access_groups,
                thread_id=thread_id,
                question=question.strip(),
                status="ticket_draft" if pending else str(resp_logged.get("status", "unknown")),
                n_llm_calls=int(s_vals.get("n_llm_calls", 0)),
                n_mcp_calls=int(s_vals.get("n_mcp_calls", 0)),
                latency_s=latency,
                citations=resp_logged.get("citations") or [],
            )
        except Exception as run_err:
            st.error(f"Erreur lors de l'exécution du graphe : {type(run_err).__name__}: {run_err}")

    active_tid = st.session_state.get("active_thread_id")
    if active_tid:
        cfg = {"configurable": {"thread_id": active_tid}}
        snapshot = graph.get_state(cfg)
        state_vals: dict[str, Any] = dict(snapshot.values or {})

        if state_vals:
            st.divider()
            m1, m2, m3, m4 = st.columns(4)
            m1.metric("Appels LLM", f"{state_vals.get('n_llm_calls', 0)} / {MAX_LLM_CALLS}")
            m2.metric("Appels MCP", f"{state_vals.get('n_mcp_calls', 0)} / {MAX_MCP_CALLS}")
            m3.metric("Temps actif auto", f"{state_vals.get('elapsed_active_s', 0.0):.1f} s / 60 s")
            final_resp = state_vals.get("final_response") or state_vals.get("draft_answer") or {}
            current_status = "ticket_draft (attente approbation)" if snapshot.next else final_resp.get("status", "—")
            m4.metric("Statut", current_status)

            if snapshot.next and "human_approval" in snapshot.next:
                draft = state_vals.get("ticket_draft") or {}
                st.warning("### ⏸️ Validation humaine requise avant création du ticket MCP")
                st.markdown(
                    "Vérifiez attentivement le contenu exact ci-dessous. Le serveur MCP contrôlera "
                    "l'empreinte cryptographique HMAC liée à votre identifiant et au contenu du ticket."
                )
                draft_table = pd.DataFrame(
                    [
                        {"Champ": "Equipment ID", "Valeur": draft.get("equipment_id", "")},
                        {"Champ": "Titre", "Valeur": draft.get("title", "")},
                        {"Champ": "Description", "Valeur": draft.get("description", "")},
                        {"Champ": "Preuves", "Valeur": ", ".join(draft.get("evidence_refs") or [])},
                        {"Champ": "Statut", "Valeur": draft.get("status", "Brouillon - approbation requise")},
                    ]
                )
                st.table(draft_table)

                can_approve = has_permission(active_user, "approve_ticket")
                if not can_approve:
                    st.error("Votre profil RBAC actuel ne dispose pas de la permission `approve_ticket`.")

                btn_ok, btn_no = st.columns(2)
                if btn_ok.button("✅ Approuver et créer le ticket", type="primary", disabled=not can_approve):
                    token = generate_approval_token(
                        equipment_id=str(draft.get("equipment_id", "")),
                        title=str(draft.get("title", "")),
                        description=str(draft.get("description", "")),
                        user_id=active_user.user_id,
                    )
                    t0 = time.monotonic()
                    with st.spinner("Validation HMAC et création du ticket via MCP..."):
                        out = graph.invoke(
                            Command(resume={"approved": True, "approval_token": token}),
                            config=cfg,
                        )
                    log_audit_event(
                        event_type="ticket_approved",
                        user_id=active_user.user_id,
                        role=active_user.role,
                        access_groups=active_user.access_groups,
                        thread_id=active_tid,
                        status="answered",
                        n_llm_calls=int(out.get("n_llm_calls", 0)),
                        n_mcp_calls=int(out.get("n_mcp_calls", 0)),
                        latency_s=time.monotonic() - t0,
                    )
                    st.rerun()

                if btn_no.button("❌ Refuser la création"):
                    t0 = time.monotonic()
                    with st.spinner("Annulation du brouillon..."):
                        out = graph.invoke(Command(resume={"approved": False}), config=cfg)
                    log_audit_event(
                        event_type="ticket_refused",
                        user_id=active_user.user_id,
                        role=active_user.role,
                        access_groups=active_user.access_groups,
                        thread_id=active_tid,
                        status="ticket_draft",
                        n_llm_calls=int(out.get("n_llm_calls", 0)),
                        n_mcp_calls=int(out.get("n_mcp_calls", 0)),
                        latency_s=time.monotonic() - t0,
                    )
                    st.rerun()

            shown_resp = state_vals.get("final_response") or state_vals.get("draft_answer")
            if shown_resp:
                st.subheader("Réponse MaintiDoc")
                status_code = shown_resp.get("status", "")
                if status_code == "refused":
                    st.error(shown_resp.get("answer", ""))
                elif status_code == "needs_clarification":
                    st.info(shown_resp.get("answer", ""))
                else:
                    st.markdown(shown_resp.get("answer", ""))

                if shown_resp.get("clarification_question"):
                    st.warning(f"**Clarification demandée :** {shown_resp['clarification_question']}")

                for unc in shown_resp.get("uncertainties") or []:
                    st.caption(f"⚠️ Incertitude / limite : {unc}")

            validations = state_vals.get("citation_validations") or []
            if validations:
                st.subheader("Citations et validation des preuves (2 niveaux)")
                for v in validations:
                    cit = v.get("citation") or {}
                    label = f"{cit.get('document_id')} · page {cit.get('page')} · {cit.get('element_id')}"
                    struct_ok = v.get("structural_valid", False)
                    sup = v.get("support_status", "non_verifie")
                    reason = v.get("reason", "")
                    if struct_ok and sup == "oui":
                        st.success(f"✓ **{label}** — Structurelle : OK | Soutien : **oui** ({reason})")
                    elif struct_ok and sup == "partiel":
                        st.warning(f"◐ **{label}** — Structurelle : OK | Soutien : **partiel** ({reason})")
                    else:
                        st.error(f"✗ **{label}** — Structurelle : {struct_ok} | Soutien : **{sup}** ({reason})")

            evidence_list = state_vals.get("evidence") or []
            if evidence_list and can_access_groups(active_user.access_groups, ["maintenance", "admin_san"]):
                with st.expander(
                    f"Preuves documentaires et schémas récupérés ({len(evidence_list)})",
                    expanded=False,
                ):
                    if state_vals.get("visual_query_en"):
                        st.caption(f"Requête CLIP générée automatiquement : `{state_vals['visual_query_en']}`")
                    for ev in evidence_list:
                        st.markdown(
                            f"**`{ev.get('element_id')}`** — page `{ev.get('page')}` — type `{ev.get('type')}`"
                        )
                        if ev.get("type") == "image":
                            img_p = resolve_image_path(ev.get("image_path"))
                            if img_p is not None:
                                st.image(str(img_p), caption=f"{ev.get('element_id')} (p.{ev.get('page')})", width=580)
                        else:
                            st.code(str(ev.get("text", ""))[:1000], language=None)

            history_list = state_vals.get("history") or []
            if history_list:
                st.subheader("Historique d'interventions MCP")
                st.dataframe(pd.DataFrame(history_list), hide_index=True, use_container_width=True)

with tab_eval:
    st.subheader("Comparaison Recall@5, nDCG@5 et MRR@10 (Sans reranker vs Origine vs Adapté)")
    if EVAL_REPORT_PATH.is_file():
        report_data = json.loads(EVAL_REPORT_PATH.read_text(encoding="utf-8"))
        comp = report_data.get("ranking_comparison") or {}
        rows = [
            {
                "Configuration": cfg_name,
                "Recall@5": vals.get("recall_at_5"),
                "nDCG@5": vals.get("ndcg_at_5"),
                "MRR@10": vals.get("mrr_at_10"),
                "Latence lot (s)": vals.get("eval_latency_s"),
            }
            for cfg_name, vals in comp.items()
        ]
        st.dataframe(pd.DataFrame(rows), hide_index=True, use_container_width=True)

        guards = report_data.get("guardrails") or {}
        st.metric(
            "Taux de réussite des scénarios de sécurité / RBAC / ambiguïté",
            f"{int(guards.get('passed', 0))} / {int(guards.get('total', 0))} ({float(guards.get('guardrail_pass_rate', 0.0)) * 100:.0f} %)",
        )
        ft = report_data.get("finetune_summary") or {}
        if ft:
            st.caption(
                f"Adaptateur `reranker_adapter.pt` ({ft.get('adapter_size_mb')} Mo) — "
                f"Split train={ft.get('train_triplets')} triplets, val={ft.get('val_triplets')} triplets | "
                f"Précision pairwise val : {ft.get('init_val_pairwise_acc')} → {ft.get('best_val_pairwise_acc')}."
            )
    else:
        st.info("Aucun rapport d'évaluation détecté. Exécutez `python -m eval.evaluate` pour générer les métriques et les traces MLflow.")

with tab_monitor:
    st.subheader("Indicateurs de performance et de sécurité")
    mon = compute_monitoring_metrics()
    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Requêtes RAG", mon["total_queries"])
    k2.metric("Latence médiane", f"{mon['latency_median_s']} s")
    k3.metric("Latence p95", f"{mon['latency_p95_s']} s")
    k4.metric("Refus RBAC / Auth", mon["rbac_denials"])

    st.divider()
    st.subheader("Journal d'audit technique (sans contenu brut ni secret)")
    if has_permission(active_user, "read_audit"):
        logs = read_audit_logs(limit=50)
        if logs:
            st.dataframe(pd.DataFrame(logs), hide_index=True, use_container_width=True)
        else:
            st.caption("Aucun événement journalisé pour le moment.")
    else:
        st.warning(
            "Consultation détaillée du journal d'audit réservée au rôle **responsable** (`resp-san-01`, permission `read_audit`). "
            "Sélectionnez `resp-san-01` dans la barre latérale pour inspecter les événements."
        )
