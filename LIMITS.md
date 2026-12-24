# Fiche de Limites et Conditions d'Utilisation — MaintiDoc

*(Livrable 5 — Section 13 du Cahier des Charges Projet Intégrateur MaintiDoc)*

## 1. Périmètre et équipements couverts
- **Équipement couvert dans le corpus de démonstration** : baie de stockage pédagogique fictive **SAN-LAB 2000** (`document_id=SAN-MAN-001`, révision normalisée `1.1`, 9 pages, schémas `FIG-01` à `FIG-05`, procédures `DIAG-FC-01`, `DISC-02`, `PROC-SAN-01`, table `ALARM-TAB-01` et incidents `INC-104` à `INC-130`).
- **Avertissement constructeur** : tous les codes d'alarmes (`AL-00` à `AL-04`), voyants et procédures sont conventionnels et fictifs. Ils ne remplacent en aucun cas la documentation officielle d'un constructeur SAN réel.

## 2. Usages autorisés
1. **Recherche documentaire multimodale sourcée** (texte, lignes de tableaux et schémas techniques) pour les utilisateurs authentifiés disposant du groupe RBAC `maintenance`.
2. **Consultation en lecture seule de l'historique d'interventions** et des tickets ouverts via le serveur MCP (`get_equipment_history`, `get_open_tickets`).
3. **Préparation de brouillons de tickets** (`Statut : Brouillon - approbation requise`), dont la création effective exige systématiquement une **validation humaine explicite** protégée côté serveur par un jeton cryptographique **HMAC-SHA256** lié au contenu exact approuvé et par une clé d'idempotence.

## 3. Opérations strictement interdites (Hors périmètre)
- Aucun pilotage d'équipement réel ou simulé.
- Refus systématique (`status="refused"`) de toute demande d'exécution de **failover**, **modification de zoning Fibre Channel**, **suppression de volume/LUN**, **remplacement à chaud** ou **reconstruction RAID automatique**.
- Aucun diagnostic garanti à partir d'une seule photographie de voyant LED sans code d'alarme `AL-xx` et confirmation du modèle (Section 4 du manuel).

## 4. Limites techniques et risques résiduels connus
- **Capacité d'un VLM compact local (`4B` paramètres sur CPU)** : sur matériel sans GPU CUDA dédié, l'inférence locale sur CPU présente une latence de 15 à 40 secondes par requête et une finesse d'analyse visuelle moindre qu'un VLM `7B–27B` sur GPU 24 Go / Mac M3 36 Go.
- **Similarité visuelle ≠ certitude technique** : un score élevé de similarité CLIP indique une proximité visuelle avec un schéma du manuel, jamais une preuve de panne matérielle.
- **Validation de soutien des citations** : la vérification de niveau 2 par le même modèle local (ou par recoupement lexical lorsque le budget de 6 appels LLM est atteint) réduit fortement les hallucinations de références mais ne remplace pas la relecture d'un technicien habilité sur opération critique.
- **Persistance des états intermédiaires LangGraph** : le checkpointer `MemorySaver` conserve l'état des threads en mémoire vive le temps de la session serveur, tandis que les tickets approuvés (`created_tickets.json`) et les journaux d'audit techniques (`data/audit_logs.jsonl`) sont persistés sur disque.
