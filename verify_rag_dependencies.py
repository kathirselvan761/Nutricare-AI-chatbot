"""
NutriCare AI - RAG Dependency and Environment Verification.

Verifies Python 3.12, the .venv312 virtual environment, installed RAG
and core dependencies, offline CPU smoke tests, required RAG directories,
and existing ML metadata preservation.

Offline verification only:
- No external API requests.
- No embedding model downloads or initialization.
- No real patient information.
- No secret disclosure.
"""

from __future__ import annotations

import importlib
import importlib.metadata
import json
import socket
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from unittest.mock import patch


BASE_DIR = Path(__file__).resolve().parent
REPORT_DIR = BASE_DIR / "reports" / "rag_audit"
REPORT_PATH = REPORT_DIR / "dependency_verification.json"

PROPOSED_EMBEDDING_MODEL = (
    "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
)
EXPECTED_EMBEDDING_DIMENSIONS = 384
EXPECTED_ML_METADATA_COUNT = 13

RAG_PACKAGES = (
    ("pymupdf", "pymupdf"),
    ("bs4", "beautifulsoup4"),
    ("langdetect", "langdetect"),
    ("tqdm", "tqdm"),
    ("torch", "torch"),
    ("sentence_transformers", "sentence-transformers"),
    ("faiss", "faiss-cpu"),
    ("rank_bm25", "rank-bm25"),
    ("numpy", "numpy"),
    ("sklearn", "scikit-learn"),
)

CORE_PACKAGES = (
    ("fastapi", "fastapi"),
    ("pydantic", "pydantic"),
    ("pytest", "pytest"),
    ("httpx", "httpx"),
    ("uvicorn", "uvicorn"),
    ("google.genai", "google-genai"),
)

REQUIRED_DIRECTORIES = (
    "knowledge_base/ml_metadata",
    "knowledge_base/medical/raw",
    "knowledge_base/medical/processed",
    "knowledge_base/medical/chunks",
    "knowledge_base/medical/metadata",
    "knowledge_base/medical/indexes",
    "knowledge_base/medical/sources",
    "chatbot/rag",
    "tests/rag",
    "reports/research_audit",
    "reports/rag_audit",
)

REQUIRED_FILES = (
    "chatbot/rag/__init__.py",
    "tests/rag/__init__.py",
    "sample_data/sample_patient.json",
    "sample_data/sample_ml_features.json",
    "verify_ml_explanation.py",
    "verify_ml_research_integration.py",
)


def _block_network(*args, **kwargs):
    """Prevent accidental network access during offline verification."""
    raise RuntimeError("External network access is disabled during verification")


def _record_check(
    results: list[dict[str, object]],
    name: str,
    passed: bool,
    detail: str = "",
) -> None:
    """Append a structured check result and print its terminal status."""
    status = "PASS" if passed else "FAIL"
    entry: dict[str, object] = {
        "name": name,
        "status": status,
        "passed": passed,
    }
    if detail:
        entry["detail"] = detail
    results.append(entry)
    suffix = f" ({detail})" if detail else ""
    print(f"[{status}] {name}{suffix}")


def _run_check(
    results: list[dict[str, object]],
    name: str,
    func,
) -> None:
    """Execute one verification check with uniform exception handling."""
    try:
        detail = func()
        _record_check(results, name, True, str(detail or ""))
    except Exception as error:
        _record_check(
            results,
            name,
            False,
            f"{type(error).__name__}: {error}",
        )


def _check_python_version() -> str:
    """Verify the interpreter is Python 3.12."""
    major, minor, micro = sys.version_info[:3]
    if (major, minor) != (3, 12):
        raise RuntimeError(
            f"Expected Python 3.12, found {major}.{minor}.{micro}"
        )
    return f"Python {major}.{minor}.{micro}"


def _check_virtual_env() -> str:
    """Verify execution inside the project .venv312 environment."""
    expected_venv = (BASE_DIR / ".venv312").resolve()
    actual_prefix = Path(sys.prefix).resolve()
    actual_exe = Path(sys.executable).resolve()
    if actual_prefix != expected_venv:
        raise RuntimeError(
            f"Expected venv {expected_venv}, got {actual_prefix}"
        )
    if expected_venv not in actual_exe.parents:
        raise RuntimeError(
            f"Executable {actual_exe} is outside {expected_venv}"
        )
    return str(actual_prefix)


def _verify_package_group(
    results: list[dict[str, object]],
    group_label: str,
    packages: tuple[tuple[str, str], ...],
    versions: dict[str, str],
) -> None:
    """Import each package in a group and record its distribution version."""
    for import_name, dist_name in packages:

        def _check(mod=import_name, dist=dist_name) -> str:
            importlib.import_module(mod)
            version = importlib.metadata.version(dist)
            versions[dist] = version
            return f"{dist}=={version}"

        _run_check(results, f"{group_label} import: {dist_name}", _check)


def _smoke_test_torch_cpu() -> str:
    """Verify PyTorch runs tensor operations strictly on CPU."""
    import torch

    if torch.cuda.is_available():
        raise RuntimeError("Unexpected CUDA runtime detected; CPU build expected")

    a = torch.tensor([[1.0, 2.0], [3.0, 4.0]], dtype=torch.float32)
    b = torch.tensor([[2.0, 0.0], [1.0, 2.0]], dtype=torch.float32)
    product = torch.matmul(a, b)
    expected = [[4.0, 4.0], [10.0, 8.0]]
    if product.device.type != "cpu" or product.tolist() != expected:
        raise RuntimeError("Unexpected PyTorch CPU tensor result")
    return f"torch=={torch.__version__}, device=cpu"


def _smoke_test_faiss() -> str:
    """Verify FAISS can build a 384-dim vector index and retrieve matches."""
    import faiss
    import numpy as np

    dim = EXPECTED_EMBEDDING_DIMENSIONS
    vectors = np.zeros((3, dim), dtype=np.float32)
    vectors[0, 0] = 1.0
    vectors[1, 1] = 1.0
    vectors[2, 2] = 1.0

    index = faiss.IndexFlatIP(dim)
    index.add(vectors)
    if index.ntotal != 3:
        raise RuntimeError(f"Expected 3 indexed vectors, got {index.ntotal}")

    query = np.zeros((1, dim), dtype=np.float32)
    query[0, 1] = 1.0
    scores, indices = index.search(query, 2)
    if int(indices[0][0]) != 1 or not np.isclose(scores[0][0], 1.0):
        raise RuntimeError("FAISS top match did not return expected vector")
    return f"IndexFlatIP(dim={dim}), top_idx={int(indices[0][0])}"


def _smoke_test_bm25() -> str:
    """Verify BM25Okapi ranks a relevant synthetic nutrition document highest."""
    from rank_bm25 import BM25Okapi

    corpus = [
        "Whole grain oats provide soluble fiber for glycemic control.",
        "Daily hydration supports normal electrolyte balance.",
        "Strength training preserves lean skeletal muscle mass.",
    ]
    tokenized = [doc.lower().split() for doc in corpus]
    bm25 = BM25Okapi(tokenized)
    scores = bm25.get_scores(["soluble", "fiber", "glycemic"])
    top_idx = max(range(len(scores)), key=lambda i: float(scores[i]))
    if top_idx != 0 or float(scores[0]) <= 0.0:
        raise RuntimeError("BM25 failed to rank expected synthetic document first")
    return f"BM25Okapi top_doc={top_idx}, score={float(scores[top_idx]):.4f}"


def _smoke_test_pymupdf() -> str:
    """Verify PyMuPDF creates and extracts text from a temporary synthetic PDF."""
    import pymupdf

    expected_text = "NutriCare AI synthetic nutrition guideline verification."
    with tempfile.TemporaryDirectory() as tmp_dir:
        pdf_path = Path(tmp_dir) / "synthetic_test.pdf"
        with pymupdf.open() as doc:
            page = doc.new_page()
            page.insert_text((72, 72), expected_text)
            doc.save(pdf_path)

        with pymupdf.open(pdf_path) as read_doc:
            extracted = "".join(p.get_text() for p in read_doc).strip()

    if expected_text not in extracted:
        raise RuntimeError("Extracted PDF text did not match synthetic source")
    return "Synthetic PDF created and extracted cleanly"


def _smoke_test_beautifulsoup() -> str:
    """Verify BeautifulSoup parses synthetic HTML and extracts text."""
    from bs4 import BeautifulSoup

    html = (
        "<html><body><h1>Nutrition Guide</h1>"
        "<p>Balanced meals include vegetables and legumes.</p></body></html>"
    )
    soup = BeautifulSoup(html, "html.parser")
    heading = soup.find("h1").get_text(strip=True)
    paragraph = soup.find("p").get_text(strip=True)
    if heading != "Nutrition Guide" or "vegetables and legumes" not in paragraph:
        raise RuntimeError("BeautifulSoup HTML extraction mismatch")
    return "Synthetic HTML parsed cleanly"


def _smoke_test_numpy_sklearn() -> str:
    """Verify NumPy operations and Scikit-learn cosine similarity."""
    import numpy as np
    from sklearn.metrics.pairwise import cosine_similarity

    vectors = np.array(
        [[1.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
        dtype=np.float64,
    )
    norms = np.linalg.norm(vectors, axis=1)
    if not np.allclose(norms, [1.0, 1.0, 1.0]):
        raise RuntimeError("Unexpected NumPy vector norms")

    sim = cosine_similarity(vectors[:1], vectors[1:])
    if not (np.isclose(sim[0, 0], 1.0) and np.isclose(sim[0, 1], 0.0)):
        raise RuntimeError("Unexpected Scikit-learn cosine similarity values")
    return "NumPy norm + sklearn cosine_similarity verified"


def _smoke_test_langdetect_and_tqdm() -> str:
    """Verify offline langdetect classification and tqdm iteration."""
    import langdetect
    from tqdm import tqdm

    lang = langdetect.detect(
        "Balanced dietary fiber supports healthy glycemic management."
    )
    items = list(tqdm(["doc1", "doc2", "doc3"], disable=True))
    if lang != "en" or len(items) != 3:
        raise RuntimeError(
            f"Unexpected langdetect/tqdm output: lang={lang}, items={len(items)}"
        )
    return f"langdetect={lang}, tqdm_items={len(items)}"


def _check_sentence_transformers_ready() -> str:
    """Verify SentenceTransformer symbol availability without downloading models."""
    import sentence_transformers

    if not hasattr(sentence_transformers, "SentenceTransformer"):
        raise RuntimeError("SentenceTransformer class missing")
    return (
        f"Available offline; deferred model={PROPOSED_EMBEDDING_MODEL} "
        f"(dim={EXPECTED_EMBEDDING_DIMENSIONS}, downloaded=False)"
    )


def _check_directory_exists(rel_dir: str) -> str:
    """Verify a required directory exists under the project root."""
    path = BASE_DIR / rel_dir
    if not path.is_dir():
        raise FileNotFoundError(f"Missing directory: {rel_dir}")
    return rel_dir


def _check_file_exists(rel_file: str) -> str:
    """Verify a required file exists under the project root."""
    path = BASE_DIR / rel_file
    if not path.is_file():
        raise FileNotFoundError(f"Missing file: {rel_file}")
    return rel_file


def _verify_filesystem_layout(results: list[dict[str, object]]) -> None:
    """Verify required RAG directories, existing files, and ML metadata JSON count."""
    for rel_dir in REQUIRED_DIRECTORIES:
        _run_check(
            results,
            f"Directory exists: {rel_dir}",
            lambda target=rel_dir: _check_directory_exists(target),
        )

    for rel_file in REQUIRED_FILES:
        _run_check(
            results,
            f"File exists: {rel_file}",
            lambda target=rel_file: _check_file_exists(target),
        )

    def _check_ml_metadata() -> str:
        meta_dir = BASE_DIR / "knowledge_base" / "ml_metadata"
        json_files = sorted(meta_dir.glob("*.json"))
        if len(json_files) != EXPECTED_ML_METADATA_COUNT:
            raise RuntimeError(
                f"Expected {EXPECTED_ML_METADATA_COUNT} ML metadata JSON files, "
                f"found {len(json_files)}"
            )
        return f"{len(json_files)} JSON files preserved"

    _run_check(
        results,
        "Existing ML metadata preservation",
        _check_ml_metadata,
    )


def main() -> int:
    """Execute all STEP 12.3 dependency and environment checks."""
    print("=" * 70)
    print("NUTRICARE AI - STEP 12.3 RAG DEPENDENCY VERIFICATION")
    print("=" * 70)

    results: list[dict[str, object]] = []
    versions: dict[str, str] = {}

    with (
        patch.object(socket.socket, "connect", _block_network),
        patch.object(socket.socket, "connect_ex", _block_network),
        patch.object(socket, "create_connection", _block_network),
        patch.object(socket, "getaddrinfo", _block_network),
    ):
        _run_check(results, "Python version 3.12", _check_python_version)
        _run_check(results, "Virtual environment .venv312", _check_virtual_env)

        _verify_package_group(results, "RAG", RAG_PACKAGES, versions)
        _verify_package_group(results, "Core", CORE_PACKAGES, versions)

        _run_check(results, "Smoke test: PyTorch CPU tensor ops", _smoke_test_torch_cpu)
        _run_check(results, "Smoke test: FAISS local vector index", _smoke_test_faiss)
        _run_check(results, "Smoke test: BM25 keyword retrieval", _smoke_test_bm25)
        _run_check(results, "Smoke test: PyMuPDF synthetic PDF", _smoke_test_pymupdf)
        _run_check(
            results,
            "Smoke test: BeautifulSoup synthetic HTML",
            _smoke_test_beautifulsoup,
        )
        _run_check(
            results,
            "Smoke test: NumPy and Scikit-learn similarity",
            _smoke_test_numpy_sklearn,
        )
        _run_check(
            results,
            "Smoke test: langdetect and tqdm",
            _smoke_test_langdetect_and_tqdm,
        )
        _run_check(
            results,
            "Sentence Transformers offline readiness (no model download)",
            _check_sentence_transformers_ready,
        )

        _verify_filesystem_layout(results)

    total = len(results)
    passed = sum(1 for item in results if item["passed"])
    failed = total - passed
    overall_status = "PASS" if failed == 0 else "FAIL"

    report = {
        "project": "NutriCare AI Chatbot",
        "step": "12.3",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "python_version": sys.version.split()[0],
        "python_executable": str(Path(sys.executable).resolve()),
        "virtual_environment": str(Path(sys.prefix).resolve()),
        "overall_status": overall_status,
        "total_checks": total,
        "passed_checks": passed,
        "failed_checks": failed,
        "package_versions": versions,
        "proposed_embedding_model": {
            "name": PROPOSED_EMBEDDING_MODEL,
            "expected_dimensions": EXPECTED_EMBEDDING_DIMENSIONS,
            "model_downloaded": False,
            "model_initialized": False,
        },
        "safety": {
            "external_api_requests": 0,
            "embedding_model_downloads": 0,
            "real_patient_data_used": False,
            "clinical_use_allowed": False,
            "secret_disclosure": False,
        },
        "checks": results,
    }

    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.write_text(
        json.dumps(report, indent=4, ensure_ascii=False),
        encoding="utf-8",
    )

    print("\n" + "=" * 70)
    print(f"Total checks:  {total}")
    print(f"Passed checks: {passed}")
    print(f"Failed checks: {failed}")
    print(f"Overall status: {overall_status}")
    print(f"Report saved:  {REPORT_PATH}")
    print("=" * 70)

    return 0 if failed == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
