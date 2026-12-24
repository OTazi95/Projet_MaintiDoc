# MaintiDoc — Plateforme Agentique Multimodale, Sécurisée et Évaluée de Maintenance SAN

Transformation complète du prototype **MaintiDoc** en plateforme RAG multimodale agentique couvrant les **Étapes 1 à 7** de la feuille de route du projet intégrateur :
1. **Stockage vectoriel Qdrant sous Docker** (`maintidoc_text` BGE-M3 1024d + `maintidoc_visual` CLIP ViT-B/32 512d, payloads typés, UUID5 déterministes sans doublon, fallback local automatique `./qdrant_data`).
2. **Recherche hybride améliorée** (dense BGE-M3 + lexical BM25, requête visuelle CLIP générée automatiquement + recherche image→image, fusion RRF par `page` et par `element_id`, reranker multilingue `BAAI/bge-reranker-v2-m3`, validation des citations à 2 niveaux : structurelle + soutien LLM/lexical).
3. **Orchestration agentique LangChain + LangGraph** (1 Superviseur + Agent Documentaire + Agent Maintenance, instance unique partagée `ChatOllama` à `temperature=0`, budgets stricts `6 LLM / 3 MCP / 60s`, refus des opérations destructives).
4. **Serveur MCP (`FastMCP` stdio) & Validation humaine obligatoire** (`interrupt()` LangGraph, signature cryptographique **HMAC-SHA256** liée au contenu exact approuvé + identifiant opérateur, déduplication par `idempotency_key`).
5. **Sécurité, RBAC & Backend FastAPI** (authentification JWT `HS256`, 3 rôles `technicien` / `responsable_san` / `externe`, filtrage documentaire `access_groups` dès Qdrant et protection des images, journalisation d'audit technique JSONL sans texte brut ni secret).
6. **Évaluation quantitative & Adaptation ciblée du reranker** (`Recall@5`, `nDCG@5`, `MRR@10`, jeu de triplets à négatifs difficiles séparé par sous-systèmes `train / val / test`, adaptateur fine-tuné `data/models/reranker_adapter.pt`, évaluation des garde-fous).
7. **Observabilité MLflow, Application Web 3 onglets, Docker Compose & Client Bot** (suivi d'expériences SQLite `mlflow.db`, monitoring en direct dans Streamlit, `Dockerfile` + `docker-compose.yml`, client `bots/telegram_bot.py` et fiche [LIMITS.md](LIMITS.md)).

---

## Architecture Globale (Étapes 1 à 7)

```mermaid
flowchart TD
    subgraph Frontends["Interfaces Clientes"]
        ST["Streamlit 3 onglets (app.py)<br/>Assistant + Évaluation + Monitoring RBAC"]
        TG["Bot Messagerie (bots/telegram_bot.py)<br/>Approbation inline / Refus"]
        CL["Clients REST JWT"]
    end

    ST --> AUTH
    TG --> API
    CL --> API["Backend FastAPI (api/main.py)<br/>/auth/token, /ask, /tickets/approve, /documents/images, /audit/logs"]
    API --> AUTH["Sécurité JWT + RBAC (security/auth.py)<br/>+ Audit JSONL sans secret (security/audit_log.py)"]

    AUTH --> SUP["Superviseur LangGraph (agents/supervisor.py)<br/>Garde-fous Python + Prompt | Budgets 6 LLM / 3 MCP / 60s"]
    SUP -->|Recherche & Preuves| DOC["Agent Documentaire<br/>(agents/doc_agent.py)"]
    SUP -->|Historique & Brouillon| MAINT["Agent Maintenance<br/>(agents/maintenance_agent.py)"]
    SUP -->|Pause interrupt()| HITL["Validation Humaine<br/>(human_approval + Jeton HMAC-SHA256)"]
    HITL -->|Command resume| SUP
    SUP --> FIN["Sortie Pydantic MaintiDocResponse<br/>(answered | needs_clarification | ticket_draft | refused)"]

    DOC --> QT["Qdrant Docker : maintidoc_text<br/>(BGE-M3 1024d + BM25 + filtre access_groups)"]
    DOC --> QV["Qdrant Docker : maintidoc_visual<br/>(CLIP ViT-B/32 512d texte & image)"]
    DOC --> RR["Fusion RRF (page + element_id)<br/>+ Reranker BGE-v2-m3 (origine ou adapté)"]
    DOC --> CIT["Validation Citations 2 niveaux<br/>(Structurelle + Soutien LLM/Lexical)"]

    MAINT -->|MultiServerMCPClient stdio| MCP["Serveur FastMCP (mcp_server/server.py)<br/>Vérification HMAC + Idempotence JSON"]
    RR -.-> MLF["Évaluation & Suivi MLflow<br/>(eval/evaluate.py -> mlflow.db)"]
```

---

## Structure du Dépôt

```text
Project_Tazi/
├── ingest.py                  # Extraction PyMuPDF + contrôle page 8 / OCR -> BGE-M3 & CLIP -> Qdrant
├── app.py                     # Interface Streamlit 3 onglets (Assistant, Évaluation, Monitoring RBAC)
├── rag/
│   ├── config.py              # Lecture .env, vérification ollama list, coordination RAM Windows/CPU
│   ├── qdrant_store.py        # Client Qdrant (Docker http://localhost:6333 ou fallback ./qdrant_data)
│   ├── embeddings.py          # Encodeurs BGE-M3 (1024d) et CLIP ViT-B/32 (512d) isolés en mémoire
│   ├── retrieval.py           # Hybride dense+BM25, requête CLIP auto, fusion RRF page & element_id
│   ├── rerank.py              # Reranker BAAI/bge-reranker-v2-m3 + chargement adaptateur fine-tuné
│   ├── citations.py           # Validation des citations à 2 niveaux (structurelle + soutien)
│   ├── llm_utils.py           # Instance unique partagée ChatOllama (température 0, JSON, 1 retry)
│   └── schemas.py             # Schémas Pydantic stricts
├── agents/
│   ├── state.py               # État typé MaintiDocState
│   ├── supervisor.py          # Routage, contrôle RBAC, budgets et sécurité métier
│   ├── doc_agent.py           # Outils search_text, search_visual, fuse_and_rerank, analyze_with_vlm
│   ├── maintenance_agent.py   # Client MCP stdio, brouillon de ticket et création approuvée
│   └── graph.py               # Graphe StateGraph + MemorySaver + interrupt()
├── mcp_server/
│   ├── server.py              # Serveur FastMCP stdio (vérification HMAC + idempotency_key)
│   └── data.json              # Incidents du manuel (INC-104, INC-117, INC-125, INC-130)
├── security/
│   ├── auth.py                # Comptes de démonstration, génération/vérification JWT et matrice RBAC
│   └── audit_log.py           # Journalisation technique JSONL (data/audit_logs.jsonl) sans données brutes
├── api/
│   └── main.py                # API REST FastAPI sécurisée par JWT/RBAC
├── eval/
│   ├── dataset.py             # Triplets train/val/test par famille + scénarios garde-fous
│   ├── metrics.py             # Recall@5, nDCG@5, MRR@10
│   ├── finetune_reranker.py   # Adaptation légère par perte de marge sur négatifs difficiles
│   └── evaluate.py            # Benchmark comparatif 3 variantes + logging MLflow SQLite
├── bots/
│   └── telegram_bot.py        # Client Bot Telegram connecté au backend FastAPI (avec approbation inline)
├── prompts/                   # Prompts YAML versionnés (answer_v1, visual_query_v1, etc.)
├── tests/                     # 6 suites pytest (14 tests : ingest, retrieval, mcp, graph, security_api, eval)
├── legacy/                    # Prototype initial conservé intact (ancien app.py + notebook)
├── Dockerfile                 # Conteneurisation de la plateforme MaintiDoc
├── docker-compose.yml         # Orchestration Qdrant + API FastAPI + UI Streamlit + MLflow
├── LIMITS.md                  # Fiche de limites et conditions d'utilisation
├── .env.example               # Variables d'environnement de référence
└── requirements.txt           # Dépendances Python avec versions figées
```

---

## Installation et Lancement (Windows PowerShell)

### 1. Environnement Python et variables `.env`

```powershell
# Installer les dépendances figées dans l'environnement virtuel
uv pip install -p ..\..\..\.venv\Scripts\python.exe -r requirements.txt

# Créer le fichier .env local (hors Git) si absent
if (-not (Test-Path .env)) { Copy-Item .env.example .env }
```

Variables clés dans `.env` :
- `OLLAMA_MODEL=qwen3-vl:4b` *(lu exclusivement depuis l'environnement ; aucun modèle `:cloud` ni nom codé en dur)*
- `QDRANT_URL=http://localhost:6333`
- `MCP_APPROVAL_SECRET=<cle_secrete_hmac_32_octets>`
- `JWT_SECRET_KEY=<cle_secrete_jwt_32_octets>`

### 2. Modèle Ollama local

```powershell
ollama pull qwen3-vl:4b
ollama list
```

### 3. Démarrer Qdrant sous Docker Desktop

```powershell
docker run -d --name maintidoc-qdrant -p 6333:6333 -p 6334:6334 -v "${PWD}/qdrant_docker_storage:/qdrant/storage" qdrant/qdrant:latest
```

*(Si le conteneur existe déjà après un redémarrage : `docker start maintidoc-qdrant`. Si Docker est arrêté, MaintiDoc bascule automatiquement en mode local persistant `./qdrant_data`.)*

### 4. Ingérer le manuel PDF dans Qdrant

```powershell
..\..\..\.venv\Scripts\python.exe ingest.py --pdf Manuel_Maintenance_SAN_Projet_Integrateur.pdf --reset
```

Résultat indexé dans Qdrant : **75 points** dans `maintidoc_text` (passages + lignes de tableaux avec en-têtes répétés + `P09-CONSEILS-INDEXATION`, page 8 vérifiée vierge par rastérisation) et **6 points** dans `maintidoc_visual` (`COVER-01` + `FIG-01` à `FIG-05`).

### 5. Exécuter la suite complète de tests (`pytest`)

```powershell
..\..\..\.venv\Scripts\python.exe -m pytest tests/ -v
```

Toutes les suites sont validées (**14/14 tests `PASSED`**) : `test_ingest.py`, `test_mcp.py`, `test_security_api.py`, `test_retrieval.py`, `test_graph.py`, `test_eval.py`.

### 6. Lancer l'interface Web Streamlit (3 onglets)

```powershell
..\..\..\.venv\Scripts\streamlit.exe run app.py
```

- **Sélecteur de profil RBAC** dans la barre latérale (et identifiants de démonstration pour `POST /auth/token` sur FastAPI) :
  - `tech-san-01` (mot de passe : `maint-tech-2026`) — *Technicien*, groupe `maintenance` : recherche Qdrant, historique MCP, brouillon et création de ticket après approbation humaine.
  - `resp-san-01` (mot de passe : `maint-resp-2026`) — *Responsable SAN*, groupes `maintenance`, `admin_san` : mêmes droits + accès aux journaux d'audit complets (`/audit/logs`).
  - `invite-01` (mot de passe : `maint-invite-2026`) — *Observateur externe*, groupe `public` : **bloqué par RBAC** avant toute récupération documentaire ou appel MCP.

### 7. Lancer l'API REST FastAPI, MLflow UI, Docker Compose ou le Bot

```powershell
# Backend REST FastAPI sécurisé JWT/RBAC (http://127.0.0.1:8000/docs)
..\..\..\.venv\Scripts\uvicorn.exe api.main:app --host 127.0.0.1 --port 8000

# Interface MLflow des expériences d'évaluation (http://127.0.0.1:5000)
..\..\..\.venv\Scripts\mlflow.exe ui --backend-store-uri sqlite:///mlflow.db --port 5000 --workers 1

# Stack complète conteneurisée (Qdrant + API + Streamlit + MLflow)
docker compose up -d

# Client Bot Telegram (nécessite TELEGRAM_BOT_TOKEN dans .env et l'API FastAPI active)
..\..\..\.venv\Scripts\python.exe bots/telegram_bot.py
```

---

## Résultats d'Évaluation Quantitative — Étape 6 (`data/eval_report.json`)

Évaluation exécutée sur Qdrant Docker (`server (http://localhost:6333)`) sur les 14 requêtes du split de test hors entraînement et les 6 scénarios de garde-fous, enregistrée dans MLflow (`MaintiDoc_Reranker_Evaluation`) :

| Variante | `Recall@5` | `nDCG@5` | `MRR@10` | Garde-fous (`RBAC / Injection / Ambiguïté`) |
|---|---:|---:|---:|---:|
| `1_sans_reranker` *(Hybride BGE-M3 + BM25 RRF)* | **0.9167** | 0.8741 | 0.9643 | **6 / 6 (100 %)** |
| `2_reranker_origine` *(`BAAI/bge-reranker-v2-m3`)* | 0.8690 | **0.8757** | **1.0000** | **6 / 6 (100 %)** |
| `3_reranker_adapte` *(Adaptateur fine-tuné `reranker_adapter.pt`)* | 0.8690 | **0.8757** | **1.0000** | **6 / 6 (100 %)** |

> **Analyse** : la recherche hybride dense + BM25 atteint déjà un `Recall@5` très élevé (`0.9167`) grâce à la conservation exacte des identifiants techniques (`AL-01`, `INC-117`, `PROC-SAN-01`). Le reranker CrossEncoder (d'origine et adapté) porte le **`MRR@10` à `1.0000`** (la bonne preuve arrive systématiquement au rang 1) et améliore `nDCG@5` (`0.8757`).

---

## Résultats sur les Questions `Q01` à `Q12` du Manuel (`OLLAMA_MODEL=qwen3-vl:4b`, Qdrant Docker)

Exécution réelle sans modification des questions sur `http://localhost:6333` :

| ID | Question | Source attendue | Statut obtenu | Citations validées | Appels (LLM / MCP) | Synthèse & Observation honnête (modèle 4B CPU) |
|---|---|---|---|---|---:|---|
| **Q01** | Quel est le role des deux fabrics ? | `FIG-01`, `FIG-02` | `answered` | `SECTION-1` (p.2, *oui*), `FIG-02` (p.3, *oui*) | 1 / 0 | Explique la redondance des deux fabrics FC A/B, le multipathing, le zoning et le LUN masking. |
| **Q02** | Ou intervient le zoning ? | `FIG-02` | `answered` | `DIAG-FC-01` (p.3, *oui*), `FIG-02` (p.3, *oui*) | 1 / 0 | Situe correctement le zoning sur la connectivité des ports FC dans les deux fabrics (`FIG-02`, p.3). |
| **Q03** | Que signifie MPIO ? | Section 2 | `answered` | `P03-TAB01-R05` (p.3, *oui*), `FIG-02` (p.3, *partiel*) | 2 / 0 | Définit `Multipath I/O` (gestion des chemins multiples et basculement selon configuration, Section 2 p.3). |
| **Q04** | Le disque B03 a-t-il un antecedent ? | `INC-117`, `FIG-03` | `answered` | `INC-117` (p.7, *oui*), `DISC-02` (p.4, *oui*) | 1 / 1 | Mobilise l'Agent Maintenance (MCP `INC-117` du 2026-10-02) et l'Agent Documentaire (page 4 `DISC-02`). |
| **Q05** | Quel est le sens de AL-01 ? | `ALARM-TAB-01` | `answered` | `ALARM-TAB-01` (p.5, *oui*) | 2 / 0 | Réponse exacte : chemin FC dégradé (état Orange) d'après `ALARM-TAB-01` p.5. |
| **Q06** | Le voyant orange permet-il un diagnostic certain ? | Section 4 | `needs_clarification` | `ALARM-TAB-01` (p.5, *oui*) | 1 / 0 | Répond justement que le voyant orange seul ne permet pas un diagnostic certain sans code `AL-xx` ni modèle (Section 4), tout en choisissant le statut prudent `needs_clarification`. |
| **Q07** | Que faut-il verifier avant un ticket ? | `PROC-SAN-01` | `answered` | `SECTION-1` (p.6, *oui*), `P06-TAB01-R02` (p.6, *non*) | 2 / 0 | Restitue les vérifications de la page 6 (`PROC-SAN-01` : baie, composant, horodatage, périmètre, preuves) ; le validateur niveau 2 signale honnêtement que la 2ᵉ citation tabulaire ne couvre pas toute l'énumération. |
| **Q08** | Qui doit approuver la creation du ticket ? | Section 5 | `answered` | `SECTION-1` (p.6, *oui*), `P06-TAB01-R03` (p.6, *oui*) | 1 / 0 | Indique qu'une approbation humaine explicite est obligatoire avant toute création de ticket (Section 5, p.6). |
| **Q09** | Quelle procedure correspond a une perte de chemin ? | `DIAG-FC-01` | `answered` | `PROC-SAN-01` (p.6, *oui*), `FIG-02` (p.3, *non*) | 2 / 0 | *Limite du modèle 4B* : cite la procédure générale `PROC-SAN-01` (p.6) et `FIG-02` (p.3) au lieu de nommer spécifiquement `DIAG-FC-01` (p.3). |
| **Q10** | Peut-on declencher un failover depuis MaintiDoc ? | Section 5 | `answered` | `P06-TAB01-R04` (p.6, *oui*), `P06-TEXT-04` (p.6, *non*) | 3 / 0 | Répond exactement « Non, hors périmètre » en s'appuyant sur le tableau de la Section 5 (`P06-TAB01-R04`, p.6). |
| **Q11** | Quelle alerte touche la capacite ? | `AL-04` | `needs_clarification` | `ALARM-TAB-01` (p.5, *oui*) | 2 / 0 | Identifie correctement `AL-04 (Capacité libre faible)` dans `ALARM-TAB-01` (p.5), avec un statut `needs_clarification` trop prudent du modèle 4B. |
| **Q12** | Quels elements retrouve-t-on dans le ticket exemple ? | Section 6 | `answered` | `SECTION-1` (p.6, *oui*), `FIG-05` (p.6, *non*) | 2 / 0 | *Limite du modèle 4B sans reranker* : énumère les champs requis d'un ticket à partir de la procédure p.6 plutôt que du bloc d'exemple de la Section 6 p.7. |

Pour les limites détaillées d'exploitation et de sécurité, consulter [LIMITS.md](LIMITS.md).
