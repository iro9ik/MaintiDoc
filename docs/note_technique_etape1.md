# MaintiDoc — Note Technique Étape 1 (PoC RAG Multimodal Agentique)

## 1. Contexte et Objectifs

**MaintiDoc** est un assistant documentaire technique en lecture seule destiné aux techniciens de maintenance industrielle. L'Étape 1 vise à démontrer la faisabilité technique d'une chaîne complète de **RAG multimodal agentique** 100 % locale :
- extraction séparée du texte, des tableaux structurés et des figures/schémas depuis des manuels PDF ;
- indexation vectorielle unifiée dans **PostgreSQL + PGVector** (embeddings textuels 768-dim et embeddings visuels CLIP 512-dim) ;
- orchestration par un **agent LangChain** connecté à un LLM local via **Ollama** (`temperature=0`), imposant le sourçage vérifiable, le refus explicite hors contexte et un avertissement de sécurité ;
- interface utilisateur **Streamlit** permettant l'ingestion de PDF, la recherche textuelle et la correspondance visuelle par photo/schéma téléversé.

---

## 2. Architecture du Système

```text
+-------------------------------------------------------------------+
|                     Interface Streamlit (src/app.py)               |
|  - Téléversement PDF -> data/raw_pdfs/ -> ingest_pdf()            |
|  - Liste des documents indexés (text_chunks / table_chunks / img) |
|  - Q&A + photo optionnelle -> ask_maintidoc(question, image_path) |
+---------------------------------+---------------------------------+
                                  |
                                  v
+-------------------------------------------------------------------+
|                 Agent LangChain (src/agent/rag_agent.py)          |
|  ChatOllama(maternion/mimo-v2.6:9b-instruct, temp=0, ctx=16384)   |
|  - Prompt système strict (grounding, citations, refus, sécurité)  |
|  - Boucle tool-calling bornée + ContextVar RetrievalTrace         |
|  - Garde-fou déterministe _ensure_safety_notice()                 |
+---------+-----------------------+-----------------------+---------+
          |                       |                       |
          v                       v                       v
+-------------------+   +-------------------+   +-------------------+
| search_text_and_  |   | search_images_    |   | match_uploaded_   |
| tables(query)     |   | and_diagrams(q)   |   | photo(image_path) |
+---------+---------+   +---------+---------+   +---------+---------+
          |                       |                       |
          +-----------------------+-----------------------+
                                  |
                                  v
+-------------------------------------------------------------------+
|          MaintiDocVectorStore (src/ingestion/vector_store.py)     |
|  PostgreSQL 16 + pgvector 0.8.7 (Docker, port hôte 5433 -> 5432)  |
|  - text_chunks : embedding vector(768) + index HNSW cosine        |
|  - image_items : text_embedding vector(768) + clip_embedding(512) |
+-------------------------------------------------------------------+
          ^                                               ^
          |                                               |
+---------+-----------------+             +---------------+---------+
| pdf_parser.py             |             | image_processor.py      |
| - PyMuPDF find_tables()   |             | - OpenCLIP ViT-B-32     |
| - LlamaIndex SentenceSplit|             |   (512-dim L2-norm)     |
|   (512 tokens, overlap 64)|             | - Description + VLM opt.|
+---------------------------+             +-------------------------+
```

### Séparation des modules (`projet/src/`)
- **`src/config.py`** : configuration centralisée via `.env` (chemins `DATA_DIR`, `RAW_PDFS_DIR`, `EXTRACTED_IMAGES_DIR`, paramètres PostgreSQL `localhost:5433/maintidoc`, URL Ollama `http://localhost:11434`, modèles et dimensions).
- **`src/ingestion/pdf_parser.py`** : `parse_pdf()` sépare sur chaque page les tableaux détectés (`page.find_tables()`) convertis en Markdown (`_rows_to_markdown()`), le texte hors zones de tableaux découpé par `LlamaIndex` (`SentenceSplitter(chunk_size=512, chunk_overlap=64)`), et les images extraites en PNG (`data/extracted_images/<doc_stem>/page_<p>_img_<i>.png`).
- **`src/ingestion/image_processor.py`** : `embed_image()` et `embed_text_clip()` calculent des vecteurs CLIP `ViT-B-32` (`laion2b_s34b_b79k`) de dimension 512 normalisés L2 ; `describe_image()` génère une description combinant métadonnées, légendes détectées par regex et contexte textuel de page (plus VLM Ollama optionnel si `OLLAMA_VLM_MODEL` est défini).
- **`src/ingestion/vector_store.py`** : `MaintiDocVectorStore` gère le schéma PGVector (`init_schema()`), l'ingestion atomique avec remplacement optionnel (`ingest_pdf()`), la recherche sémantique texte/tableaux (`search_text_and_tables`), la recherche hybride d'images (`0.5 * text_score + 0.5 * clip_score` dans `search_images_by_text`), la recherche photo-à-image (`search_images_by_photo`) et l'inventaire (`list_indexed_documents()`).
- **`src/agent/tools.py` & `src/agent/rag_agent.py`** : exposition des trois `@tool` LangChain, traçage isolé par `ContextVar` (`RetrievalTrace`) pour collecter `sources` et `retrieved_images` réels, et point d'entrée `ask_maintidoc(question, uploaded_image_path=None)`.

---

## 3. Choix Technologiques

| Composant | Technologie retenue | Justification |
| :--- | :--- | :--- |
| Parsing PDF & tableaux | **PyMuPDF (`fitz`) + LlamaIndex (`PyMuPDFReader` / `SentenceSplitter`)** | Extraction rapide locale, séparation géométrique par bounding box entre texte courant et tableaux convertis en Markdown, intégration native des objets `Document`/`Node` LlamaIndex. |
| Embeddings texte | **Ollama `nomic-embed-text:latest` (768-dim)** | Exécution 100 % locale sur GPU, bon compromis latence/qualité pour des passages techniques et descriptions de schémas. |
| Embeddings visuels | **OpenCLIP `ViT-B-32` (`laion2b_s34b_b79k`, 512-dim)** | Espace latent partagé texte-image permettant à la fois la recherche texte-vers-schéma et la correspondance photo-vers-schéma sans appel cloud. |
| Base vectorielle | **PostgreSQL 16 + `pgvector` 0.8.7 (`psycopg` v3)** | Stockage unifié des métadonnées `JSONB`, vecteurs 768-dim et vecteurs CLIP 512-dim dans une même base relationnelle avec index HNSW (`vector_cosine_ops`). |
| Orchestration agentique | **LangChain (`langchain-core`, `langchain-ollama`)** | Liaison native des outils (`bind_tools`), boucle multi-tours déterministe (`temperature=0`, `num_ctx=16384`) et traçage exact des appels d'outils. |
| Modèle de langage | **Ollama `maternion/mimo-v2.6:9b-instruct`** | Modèle local 9B supportant nativement le *tool calling* structuré sous Ollama avec contexte 16K. |
| Interface & Tests | **Streamlit + Pytest** | Prototypage rapide d'une IHM métier sans surcharge, couplé à des tests unitaires mockés et des tests d'intégration réels. |

---

## 4. Résultats Observés sur `Attention_is_all_you_need.pdf`

Les mesures ci-dessous proviennent de l'exécution réelle du notebook [`notebooks/01_multimodal_rag_poc.ipynb`](../notebooks/01_multimodal_rag_poc.ipynb) et des suites `pytest` dans `projet\.venv`.

### 4.1 Métriques d'ingestion et de recherche vectorielle
- **Ingestion** : `31` chunks texte, `4` tableaux Markdown (pages 6, 8, 9), `3` images PNG extraites :
  - `page_3_img_1.png` (page 3, `1520x2239`, *Figure 1: The Transformer - model architecture*)
  - `page_4_img_1.png` (page 4, `445x884`, *Figure 2 (left)*)
  - `page_4_img_2.png` (page 4, `835x1282`, *Figure 2 (right)*)
- **CLIP 512-dim (`page_3_img_1.png`)** : norme L2 = `1.0000` ; similarité avec `"Transformer encoder decoder architecture diagram"` = `0.2259` contre `0.1100` pour une requête hors sujet (`"centrifugal water pump maintenance valve"`).
- **Recherche PGVector** :
  - `search_text_and_tables("Transformer big BLEU score WMT 2014")` → top 1 : page 8 (`text`, score `0.6047`), top 2 : page 8 (`table`, score `0.5699`).
  - `search_images_by_text("Transformer model architecture diagram")` → top 1 : `page_3_img_1.png` (page 3, score hybride `0.4596` avec `text=0.6678`, `clip=0.2513`).
  - `search_images_by_photo(page_3_img_1.png)` → top 1 : `page_3_img_1.png` (score `1.0000`), suivi de `page_4_img_1.png` (`0.6318`).

### 4.2 Exemples réels de requêtes via `ask_maintidoc`

#### Requête 1 : Factualité texte + tableau (`temperature=0`)
- **Question** : *"What BLEU score did the Transformer (big) model achieve on WMT 2014 English-to-German, and how many layers does the encoder have?"*
- **Outils appelés** : `['search_text_and_tables', 'search_images_and_diagrams', 'search_text_and_tables', 'search_text_and_tables']`
- **Citations collectées** : 12 sources distinctes (pages 1, 3, 4, 8, 9, 10 — texte, tableaux et images).
- **Réponse obtenue (extrait fidèle)** :
  - **BLEU score : 28.4** sur `newstest2014` (EN-DE) cité depuis `[Attention_is_all_you_need.pdf, p. 8, table + text]` et `[p. 1, text]`.
  - **Encoder layers : N = 6** couches identiques cité depuis `[p. 3, text, §3.1 Encoder and Decoder Stacks]`.
  - Paramètres complémentaires issus de la Table 3 `[p. 9, table]` (`d_model = 1024`, `d_ff = 4096`, 16 têtes, `P_drop = 0.3`).
  - Notice de sécurité présente en fin de réponse (*read-only documentary assistance, technician verification required*).

#### Requête 2 : Correspondance visuelle par photo + explication documentée
- **Question** : *"Identify this diagram from the indexed documentation and explain what it shows."* avec `uploaded_image_path = page_3_img_1.png`
- **Outils appelés** : `['match_uploaded_photo', 'search_text_and_tables']`
- **Images récupérées** : `[('page_3_img_1.png', 3, 1.0), ('page_4_img_1.png', 4, 0.6318), ('page_4_img_2.png', 4, 0.4764)]`
- **Réponse obtenue (résumé)** : identifie correctement `Figure 1: The Transformer – model architecture` (`Attention_is_all_you_need.pdf`, page 3, `page_3_img_1.png`), décrit les piles encodeur/décodeur (`N = 6`), les connexions résiduelles `LayerNorm(x + Sublayer(x))`, `d_model = 512`, `d_ff = 2048`, `h = 8` têtes (`d_k = d_v = 64`) avec citations pages 3 et 5 et notice de sécurité.

#### Requête 3 : Refus hors contexte (sécurité anti-hallucination)
- **Question** : *"Quelle est la pression hydraulique nominale recommandee pour une pompe Bosch Rexroth A10VSO ?"*
- **Outils appelés** : `['search_text_and_tables', 'search_text_and_tables', 'search_text_and_tables', 'search_images_and_diagrams', 'search_text_and_tables', 'match_uploaded_photo']`
- **Réponse obtenue** : déclare explicitement en français que la pression nominale demandée **n'est pas présente dans la documentation indexée**, précise que seul `Attention_is_all_you_need.pdf` (article Transformer) est disponible dans les résultats retournés, ne fabrique aucune valeur de pression en bar, et inclut l'avertissement de sécurité pour intervention sur circuit hydraulique sous pression.

---

## 5. Limitations Observées à l'Étape 1

1. **Descriptions d'images sans VLM actif par défaut** : `OLLAMA_VLM_MODEL` étant vide dans la configuration par défaut, la description textuelle des schémas repose sur les légendes et le texte environnant de la page. Un schéma technique sans légende explicite ou contenant des repères numériques internes (ex. code composant sur plan éclaté) reste difficile à retrouver uniquement par requête textuelle.
2. **Comportement du modèle 9B sur les appels d'outils et les refus** :
   - Lors de la requête hors contexte (Requête 3), le modèle a enchaîné 5 recherches infructueuses puis appelé inutilement `match_uploaded_photo` sans chemin valide avant de formuler son refus ; dans sa suggestion de consultation du manuel constructeur, il a également mentionné une référence illustrative (`A10VSO 45DFX L02`) issue de ses connaissances préalables.
   - Lors des premiers essais sur requête factuelle courte, le modèle omettait parfois la notice de sécurité ; un garde-fou déterministe (`_ensure_safety_notice`) a donc été ajouté dans `rag_agent.py`.
3. **Recherche purement dense (sans BM25 / lexical)** : le découpage fixe `SentenceSplitter(512, 64)` et la similarité cosinus seule sont sensibles aux références exactes de pièces ou codes alphanumériques industriels (ex. `DFR1`, `DIN 24340`).
4. **Latence d'inférence locale** : avec `maternion/mimo-v2.6:9b-instruct` (6,7 Go, répartition observée `16%/84% CPU/GPU` sous Ollama pour `num_ctx=16384`), les requêtes nécessitant 3 à 6 tours d'appels d'outils prennent plusieurs dizaines de secondes.
5. **Contraintes d'environnement rencontrées** : sous Windows, un service natif `postgresql-x64-18` occupait déjà le port `5432`, imposant le mapping du conteneur Docker PGVector sur le port `5433`. De plus, l'import `fitz` (PyMuPDF) émet un `FutureWarning` invitant à migrer vers `import pymupdf`.
6. **Absence de filtrage documentaire exposé à l'agent et de mémoire multi-tours** : `MaintiDocVectorStore` accepte `doc_name`, mais les `@tool` LangChain de l'Étape 1 recherchent sur tout le corpus sans filtre ni historique conversationnel persistant.

---

## 6. Améliorations Planifiées pour l'Étape 2

1. **Recherche hybride + Reranking** : combiner la recherche vectorielle PGVector avec une recherche lexicale PostgreSQL (`tsvector` / BM25) via *Reciprocal Rank Fusion (RRF)* et un reranker cross-encoder afin de fiabiliser les requêtes sur références exactes de pièces et codes d'erreur.
2. **Enrichissement VLM systématique à l'ingestion** : activer un modèle vision local (`OLLAMA_VLM_MODEL`, ex. `qwen2.5vl` ou `llama3.2-vision`) et/ou OCR ciblé sur les figures extraites pour indexer les labels internes des schémas hydrauliques, électriques et mécaniques.
3. **Orchestration LangGraph avec nœud vérificateur** : remplacer la boucle simple par un graphe **LangGraph** explicite intégrant un routeur de requête, un filtre par équipement/document (`doc_name`), une détection précoce d'absence de pertinence (seuil de score cosinus évitant les boucles d'outils inutiles) et un nœud de vérification anti-hallucination avant génération finale.
4. **Évaluation automatisée sur corpus industriel réel** : constituer un jeu de test sur de véritables notices techniques de maintenance (pompes, variateurs, automates) et mesurer la fidélité (*faithfulness*), la précision des citations et le taux de refus hors contexte (ex. via RAGAS).
5. **Expérience utilisateur Streamlit avancée** : streaming des réponses LLM, gestion d'historique multi-tours, filtrage par manuel dans l'interface et prévisualisation des pages PDF annotées.
