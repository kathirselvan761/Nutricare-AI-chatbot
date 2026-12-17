import base64
from pathlib import Path
import pymupdf
import pytest

from chatbot.rag.pdf_extractor import PdfExtractionError, extract_pdf_file


def _create_synthetic_pdf(path: Path, pages: list[str], *, title: str = "Nutrition PDF") -> None:
    doc = pymupdf.open()
    for text in pages:
        page = doc.new_page()
        page.insert_text((72, 72), text, fontsize=11)
    doc.set_metadata({"title": title})
    doc.save(str(path))
    doc.close()


def test_valid_multipage_pdf_and_medical_symbols(tmp_path: Path) -> None:
    pdf_path = tmp_path / "valid_diet.pdf"
    _create_synthetic_pdf(
        pdf_path,
        [
            "CLINICAL NUTRITION\nTarget LDL <= 100 mg/dL and sodium < 2,000 mg/day.",
            "Caution: Do not take potassium supplements without physician guidance.",
        ],
        title="Lipid Nutrition Guide",
    )
    out = extract_pdf_file(pdf_path, source_id="pdf_lipid_01")
    assert out.page_count == 2
    assert out.extracted_title == "Lipid Nutrition Guide"
    assert len(out.content_blocks) >= 3
    locs = [b.source_location for b in out.content_blocks]
    assert any("pdf:page:1:" in loc for loc in locs)
    assert any("pdf:page:2:" in loc for loc in locs)
    combined = " ".join(b.original_text for b in out.content_blocks)
    assert "<= 100 mg/dL" in combined
    assert "< 2,000 mg/day" in combined
    assert "Do not take potassium supplements" in combined


def test_pdf_rejects_empty_invalid_encrypted_and_page_limit(tmp_path: Path) -> None:
    invalid_pdf = tmp_path / "fake.pdf"
    invalid_pdf.write_bytes(b"<html>not a pdf</html>")
    with pytest.raises(PdfExtractionError):
        extract_pdf_file(invalid_pdf, source_id="fake_pdf")

    empty_pdf = tmp_path / "empty.pdf"
    doc = pymupdf.open()
    doc.new_page()
    doc.save(str(empty_pdf))
    doc.close()
    with pytest.raises(PdfExtractionError):
        extract_pdf_file(empty_pdf, source_id="empty_pdf")

    enc_pdf = tmp_path / "secret.pdf"
    doc2 = pymupdf.open()
    page = doc2.new_page()
    page.insert_text((72, 72), "Protected clinical guide")
    doc2.save(
        str(enc_pdf),
        encryption=pymupdf.PDF_ENCRYPT_AES_256,
        user_pw="user123",
        owner_pw="owner456",
    )
    doc2.close()
    with pytest.raises(PdfExtractionError):
        extract_pdf_file(enc_pdf, source_id="enc_pdf")

    many_pdf = tmp_path / "many.pdf"
    _create_synthetic_pdf(many_pdf, ["Page 1", "Page 2", "Page 3"])
    with pytest.raises(PdfExtractionError):
        extract_pdf_file(many_pdf, source_id="many_pdf", max_pdf_pages=2)


def test_scanned_image_only_page_and_multicolumn_warning(tmp_path: Path) -> None:
    # 1x1 transparent PNG
    png_bytes = base64.b64decode(
        "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mNk+A8AAQUBAScY42YAAAAASUVORK5CYII="
    )
    pdf_path = tmp_path / "mixed_scan.pdf"
    doc = pymupdf.open()
    p1 = doc.new_page()
    p1.insert_image(pymupdf.Rect(50, 50, 150, 150), stream=png_bytes)
    p2 = doc.new_page()
    p2.insert_text((40, 100), "Left column clinical guidance for diabetes meal planning.")
    p2.insert_text((350, 100), "Right column sodium restriction < 2.3 g/day instructions.")
    doc.set_metadata({"title": "Scanned Mix"})
    doc.save(str(pdf_path))
    doc.close()

    out = extract_pdf_file(pdf_path, source_id="scan_pdf")
    assert out.image_only_pages == (1,)
    assert 2 in out.uncertain_order_pages
    assert any("image objects" in w.lower() for w in out.warnings)
    assert any("multi-column" in w.lower() for w in out.warnings)
