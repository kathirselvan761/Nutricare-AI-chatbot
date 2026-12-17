# NutriCare AI – STEP 12.3 Completion Report

**Step:** STEP 12.3 – RAG Dependency Installation, Project Inspection and Regression Verification  
**Status:** COMPLETED  
**Report Generated:** 2026-12-17 (local) / `2026-12-16T20:19:18Z` (dependency audit timestamp)

---

## 1. Project Information

- **Project Name:** NutriCare AI Chatbot
- **Project Directory:** `C:\Users\welcome\AndroidStudioProjects\NutriCare_AI_Chatbot`
- **Operating System:** Windows (`win32`, AMD64)
- **Terminal:** Windows PowerShell
- **Framework:** FastAPI (`0.168.1`)
- **AI Provider:** Google Gemini (`google-genai==3.10.0`)
- **Domain:** Medical education and nutrition guidance supporting multiple non-communicable diseases (with offline synthetic ML research integration in `RESEARCH_ONLY` mode)

---

## 2. Python Environment Details

- **Virtual Environment:** `.venv312` (`C:\Users\welcome\AndroidStudioProjects\NutriCare_AI_Chatbot\.venv312`)
- **Python Executable:** `C:\Users\welcome\AndroidStudioProjects\NutriCare_AI_Chatbot\.venv312\Scripts\python.exe`
- **Python Version:** `3.12.0 (tags/v3.12.0:0fb18b0, Oct  2 2023, 13:03:39) [MSC v.1935 64 bit (AMD64)]`
- **Pip Version:** `26.3.1`
- **Disk Space (Project Drive):** `156.35 GB` total, `137.33 GB` used, `19.03 GB` free
- **Git Repository Status:** Not a Git repository (`.git` directory absent)

---

## 3. Initial Project Inspection Results

Verified prior to any package installation:

- **Initial Installed Packages:** `41` distributions matching `requirements.txt` (plus `pip==26.3.1`)
- **`pip check` (pre-install):** `No broken requirements found.`
- **Existing RAG Dependencies Pre-Installed:** None (`pymupdf`, `beautifulsoup4`, `langdetect`, `tqdm`, `torch`, `sentence-transformers`, `faiss-cpu`, `rank-bm25`, `numpy`, `scikit-learn` were all absent)
- **Existing Chatbot Modules (`chatbot/`):** `29` Python modules (excluding `__init__.py`), including `18` ML modules (`ml_*.py`)
- **Existing Automated Test Files (`tests/`):** `22` test files, including `17` ML test files (`test_ml_*.py`)
- **Existing Baseline Tests (`pytest`):** `1771 passed in 10.85s` (0 failed, 0 errors, 0 skipped)
- **Existing Verification & Audit Artifacts Preserved:**
  - `knowledge_base/ml_metadata/`: `13` JSON metadata files
  - `sample_data/sample_patient.json` and `sample_data/sample_ml_features.json`
  - `verify_ml_explanation.py` and `verify_ml_research_integration.py`
  - `reports/research_audit/final_research_verification.json` (`80/80` checks), `full_regression.xml`, `research_regression.xml`
- **Required RAG Folder Structure Verified:**
  - `knowledge_base/ml_metadata/`
  - `knowledge_base/medical/{raw,processed,chunks,metadata,indexes,sources}/`
  - `chatbot/rag/__init__.py`
  - `tests/rag/__init__.py`
  - `reports/research_audit/` and `reports/rag_audit/`
  - No missing directories or package init files needed creation.

---

## 4. Existing Architecture Summary

- **FastAPI Application (`main.py`):** Exposes core medical chat routes (`/api/v1/chatbot/health`, `/api/v1/chatbot/chat`), synthetic personalized patient chat route (`/api/v1/chatbot/personalized`), and root route (`/`).
- **Gemini & Safety Layer (`chatbot/config.py`, `chatbot/gemini_service.py`, `chatbot/safety.py`, `chatbot/prompts.py`):** Handles educational medical/nutrition guidance with emergency keyword screening (English, Tamil, Tanglish) before AI invocation.
- **Personalized Synthetic Context (`chatbot/patient_context.py`, `chatbot/context_builder.py`, `chatbot/personalized_service.py`):** Uses synthetic test profile `sample_data/sample_patient.json`.
- **ML Integration & Offline Research Layer (`18` `chatbot/ml_*.py` modules + `knowledge_base/ml_metadata.py`):**
  - Read-only ML client & strict feature contracts (`50` total input features across `food_recommendation` [28], `dietary_compliance` [8], and `health_trend` [14]).
  - Research prediction client & offline ML explanation engine strictly gated in `RESEARCH_ONLY` mode with `clinical_use_allowed=False`, `patient_predictions_enabled=False`, and `patient_consumption_allowed=False`.
  - Offline research gateway (`ml_research_config.py`, `ml_research_security.py`, `ml_research_router.py`, `ml_research_service.py`) disabled by default and isolated from public FastAPI endpoints.
- **RAG Placeholder Packages:** `chatbot/rag/__init__.py` and `tests/rag/__init__.py` exist as empty packages ready for subsequent RAG pipeline steps.

---

## 5. Dependency Backup Verification

- **`requirements_before_rag.txt`:** Created via `.\.venv312\Scripts\python.exe -m pip freeze | Set-Content -Encoding ascii requirements_before_rag.txt` (`765` bytes, `41` pinned packages).
- **Comparison with Original `requirements.txt`:** `0` package differences (`41` identical pinned packages prior to RAG installation).
- **Backup Preservation:** `requirements_before_rag.txt` remains preserved after updating `requirements.txt`.

---

## 6. Installed RAG Libraries and Versions

All packages were installed sequentially in four groups into `.venv312` using CPU-only PyTorch from `https://download.pytorch.org/whl/cpu` (no CUDA packages installed):

| Component | Package (PyPI / Distribution) | Installed Version |
|---|---|---|
| PDF processing | `pymupdf` | `2.2` |
| HTML processing | `beautifulsoup4` | `4.15.0` |
| Language detection | `langdetect` | `1.0.9` |
| Progress monitoring | `tqdm` | `4.70.2` |
| Deep learning runtime (CPU) | `torch` | `2.16.0+cpu` |
| Embeddings | `sentence-transformers` | `6.3.0` |
| Vector search | `faiss-cpu` | `1.16.1` |
| Keyword retrieval | `rank-bm25` | `0.2.2` |
| Numerical operations | `numpy` | `2.5.5` |
| Evaluation | `scikit-learn` | `1.10.0` |

Core dependencies verified alongside RAG libraries:

- `fastapi==0.168.1`
- `pydantic==2.14.4`
- `pytest==9.2.0`
- `httpx==0.29.0`
- `uvicorn==0.58.0`
- `google-genai==3.10.0`

**Proposed Embedding Model Inspection (Phase H):**
- **Target model (deferred):** `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2` (expected `384` dimensions)
- **Verification scope:** Verified `sentence_transformers` (`6.3.0`) and `SentenceTransformer` symbol import cleanly offline. **No embedding model was downloaded or initialized.**

---

## 7. Dependency Changes

- **Before RAG (`requirements_before_rag.txt`):** `41` packages
- **After RAG (`requirements.txt`):** `87` packages
- **Added (`46` packages):**
  - `Jinja2==3.1.6`, `MarkupSafe==3.0.3`, `PyYAML==6.0.5`, `beautifulsoup4==4.15.0`, `cloudpickle==3.1.3`, `faiss-cpu==1.16.1`, `filelock==4.6.1`, `flatbuffers==26.12.11`, `fsspec==2026.9.0`, `hf-xet==1.8.2`, `huggingface_hub==2.7.0`, `joblib==1.6.0`, `kernels==0.19.3`, `langdetect==1.0.9`, `markdown-it-py==4.4.0`, `mdurl==0.1.2`, `mpmath==1.3.0`, `narwhals==2.31.0`, `networkx==3.7`, `numpy==2.5.5`, `onnxruntime==1.32.0`, `protobuf==7.37.0`, `psutil==7.2.2`, `pymupdf==2.2`, `pymupdf4llm==2.2`, `pymupdf_layout==2.2`, `rank-bm25==0.2.2`, `regex==2026.12.10`, `rich==15.0.0`, `safetensors==0.8.0`, `scikit-learn==1.10.0`, `scipy==1.18.1`, `sentence-transformers==6.3.0`, `setuptools==78.1.0`, `shellingham==1.5.4`, `six==1.17.0`, `soupsieve==4.1.5`, `sympy==1.14.0`, `tabulate==0.10.0`, `threadpoolctl==3.8.0`, `tokenizers==0.23.3`, `tomlkit==0.15.3`, `torch==2.16.0+cpu`, `tqdm==4.70.2`, `transformers==5.27.1`, `typer==0.29.4`
- **Upgraded packages:** `0`
- **Downgraded packages:** `0`
- **Removed packages:** `0`
- **`pip check` after each group and post-install:** `No broken requirements found.`

**Deployment Compatibility Concerns Recorded:**
1. **`torch==2.16.0+cpu` local version specifier:** Rebuilding an environment from `requirements.txt` requires passing `--extra-index-url https://download.pytorch.org/whl/cpu` (plain PyPI does not host `+cpu` wheels).
2. **Container Memory & Disk Footprint:** Installing `torch==2.16.0+cpu` (`132.0 MB` wheel), `pymupdf==2.2` (`63.1 MB` wheel), `scipy==1.18.1` (`36.7 MB` wheel), `faiss-cpu==1.16.1` (`17.1 MB` wheel), `onnxruntime==1.32.0` (`16.7 MB` wheel), and `transformers==5.27.1` (`14.0 MB` wheel) substantially increases disk and runtime RAM requirements compared to the lightweight FastAPI baseline; constrained free-tier cloud containers (e.g., 512 MB RAM) may face memory limits once embedding models are loaded in later steps.
3. **`langdetect==1.0.9` source tarball:** Distributed as `.tar.gz` (`981 kB`) on PyPI and builds a wheel locally via PEP 517 build isolation during installation.

---

## 8. Functional Smoke Test Results

Executed via `.\.venv312\Scripts\python.exe verify_rag_dependencies.py` with socket network connections patched/blocked (`0` external API requests, `0` model downloads, synthetic non-patient data only):

- **Total checks:** `44`
- **Passed checks:** `44`
- **Failed checks:** `0`
- **Exit code:** `0`
- **Verified Smoke Tests:**
  - `PyTorch CPU tensor ops`: `torch==2.16.0+cpu`, `device=cpu`, `cuda=False`, matrix multiplication verified.
  - `FAISS local vector index`: `faiss.IndexFlatIP(dim=384)` indexed 3 synthetic vectors and returned expected top match (`top_idx=1`).
  - `BM25 keyword retrieval`: `BM25Okapi` scored synthetic nutrition corpus and ranked target document highest (`top_doc=0`, `score=1.3903`).
  - `PyMuPDF synthetic PDF`: Created and extracted text from temporary synthetic PDF cleanly.
  - `BeautifulSoup synthetic HTML`: Parsed synthetic HTML heading and paragraph cleanly.
  - `NumPy & Scikit-learn similarity`: Verified `np.linalg.norm` and `sklearn.metrics.pairwise.cosine_similarity` (`1.0` identical, `0.0` orthogonal).
  - `langdetect & tqdm`: Offline language detection returned `en`; `tqdm` iterated synthetic items cleanly.
  - `Sentence Transformers offline readiness`: Confirmed `SentenceTransformer` importable offline without downloading `paraphrase-multilingual-MiniLM-L12-v2`.
- **Saved Audit Artifact:** `reports/rag_audit/dependency_verification.json`

---

## 9. Existing Application Regression Results

- **Bytecode Compilation (`compileall -q chatbot knowledge_base tests main.py`):** Exited `0` (no syntax/compilation errors).
- **`pip check`:** `No broken requirements found.`
- **Full Pytest Suite (`pytest tests/ -q --strict-markers --strict-config --junitxml=reports/rag_audit/post_dependency_regression.xml`):**
  - **Total tests:** `1771`
  - **Passed:** `1771`
  - **Failed:** `0`
  - **Errors:** `0`
  - **Skipped:** `0`
  - **Duration:** `10.16s` (`10.151s` in JUnit XML)
- **Breakdown by Test Suite (all passed):**
  - API & Chatbot Core: `test_chatbot_api` (`17`), `test_personalized_api` (`19`), `test_personalized_service` (`18`), `test_patient_context` (`16`), `test_context_builder` (`7`)
  - ML Client, Contracts & Features: `test_ml_client` (`37`), `test_ml_feature_contract` (`23`), `test_ml_feature_metadata` (`20`), `test_ml_feature_builder` (`25`), `test_ml_feature_validator` (`54`)
  - ML Predictions & Security: `test_ml_prediction_client` (`29`), `test_ml_prediction_schemas` (`126`), `test_ml_prediction_security` (`50`)
  - ML Explanations: `test_ml_explanation_engine` (`204`), `test_ml_explanation_schemas` (`107`), `test_ml_explanation_templates` (`129`)
  - Offline ML Research Integration & Security: `test_ml_research_integration` (`214`), `test_ml_research_provider` (`89`), `test_ml_research_router` (`111`), `test_ml_research_schemas` (`220`), `test_ml_research_security` (`106`), `test_ml_research_service` (`150`)
- **Saved JUnit XML Report:** `reports/rag_audit/post_dependency_regression.xml`

---

## 10. ML Safety Verification Results

Executed locally with zero network requests and zero real patient data:

- **`python -m chatbot.ml_research_config`:**
  - `research_enabled`: `False`
  - `access_token_configured`: `False`
  - `mode`: `RESEARCH_ONLY`
  - `clinical_use_allowed`: `False`
  - `patient_consumption_allowed`: `False`
  - `live_prediction_api_required`: `False`
  - `gemini_required`: `False`
  - Result: `Overall verification: PASS`
- **`python -m chatbot.ml_prediction_client`:**
  - `mode`: `RESEARCH_ONLY`
  - `local_research_enabled`: `false`
  - `research_api_key_configured`: `false`
  - `synthetic_fixture_only`: `true`
  - `clinical_use_allowed`: `false`
  - `patient_predictions_allowed`: `false`
  - All prediction methods (`Food`, `Compliance`, `Health`, `Combined`) `CORRECTLY BLOCKED`; missing API key `CORRECTLY REJECTED`; `Network requests performed: 0`; `Patient data transmitted: NO`.
  - Result: `OVERALL RESEARCH PREDICTION CLIENT: PASS`

---

## 11. Existing API Route Verification

Verified via `main.app.openapi()["paths"]`:

- `/`
- `/api/v1/chatbot/health`
- `/api/v1/chatbot/chat`
- `/api/v1/chatbot/personalized`

Zero new endpoints were added and no existing routes or schemas were altered.

---

## 12. Created Files

- `requirements_before_rag.txt`
- `verify_rag_dependencies.py`
- `reports/rag_audit/dependency_verification.json`
- `reports/rag_audit/post_dependency_regression.xml`
- `reports/rag_audit/step_12_3_completion_report.md`

---

## 13. Modified Files

- `requirements.txt` (updated from 41 to 87 pinned packages after all verification checks passed; pre-RAG contents preserved in `requirements_before_rag.txt`)

---

## 14. Installation Issues and Resolutions

- **No package version conflicts occurred.** Installing `torch==2.16.0+cpu` via `--index-url https://download.pytorch.org/whl/cpu` prior to `sentence-transformers` prevented pip from pulling a CUDA build of PyTorch.
- **Sandbox Execution Notes (Environment Only):**
  - Network access for PyPI / PyTorch index downloads required running `pip install` outside the restricted network sandbox.
  - FastAPI `TestClient` tests (`tests/test_chatbot_api.py` and `tests/test_personalized_api.py`, `36` tests total) create a Windows `asyncio` `socket.socketpair()` loopback connection that blocks under restricted local-socket sandbox rules; the `1735` non-socket tests ran cleanly inside the sandbox, and the complete `1771`-test suite ran cleanly in `10.16s` when permitted outside the socket sandbox.

---

## 15. Remaining Blockers and Limitations

- **Verified Completed Work:** RAG library installation, offline import/functional smoke tests (`44/44`), full regression (`1771/1771`), ML safety checks, OpenAPI route preservation, and updated `requirements.txt`.
- **Pending Future Work (Out of Scope for STEP 12.3):**
  - The proposed multilingual embedding model (`sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2`, 384 dimensions) has **not** yet been downloaded or benchmarked (deferred by design).
  - Medical knowledge source registry (`STEP 12.4`), document ingestion/chunking, FAISS/BM25 index building, and English/Tamil/Tanglish retrieval accuracy evaluation (`STEP 12.8+`) remain pending.
  - Clinical validation, probability calibration, and full health-trend target leakage clearance for the external ML models remain pending (`RESEARCH_ONLY` mode remains enforced).

---

## 16. Final Completion Status

**STEP 12.3 Status: COMPLETED**

All required dependency checks (`44/44`), `pip check`, `compileall`, post-dependency regression tests (`1771 passed, 0 failed, 0 skipped`), ML research safety checks, and API route checks passed without modifying existing chatbot/ML modules or tests.

---

## 17. Recommended Next Step

Proceed (upon separate user approval) to **STEP 12.4 – Medical Source Registry Implementation**.
