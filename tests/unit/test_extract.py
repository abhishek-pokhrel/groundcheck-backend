import pytest

from app.errors import AppError
from app.pipeline.extract import extract_document, extract_text
from tests.pdfmaker import make_pdf

POLICY = (
    "Employees may carry over a maximum of five unused vacation days into the following "
    "calendar year. Carried-over days must be taken by March 31 or they are forfeited. "
    "Part-time employees accrue vacation on a pro-rated basis according to their hours."
)


def code(exc: pytest.ExceptionInfo[AppError]) -> tuple[str, int]:
    return exc.value.code, exc.value.status


def test_txt_ok():
    doc = extract_document("policy.txt", POLICY.encode())
    assert doc.source_type == "txt"
    assert doc.page_count is None
    assert doc.pages[0].number is None
    assert doc.content == POLICY


def test_txt_latin1_fallback():
    doc = extract_document("a.txt", "Café résumé".encode("latin-1"))
    assert doc.content == "Café résumé"


def test_txt_crlf_normalised():
    assert extract_document("a.txt", b"one line\r\ntwo line").content == "one line\ntwo line"


def test_txt_empty_is_unreadable():
    with pytest.raises(AppError) as e:
        extract_document("a.txt", b"  \n ")
    assert code(e) == ("document_unreadable", 422)


def test_txt_too_long():
    with pytest.raises(AppError) as e:
        extract_document("a.txt", b"a " * 30_001)
    assert code(e) == ("document_too_long", 422)


def test_file_too_large():
    with pytest.raises(AppError) as e:
        extract_document("a.txt", b"a" * (5 * 1024 * 1024 + 1))
    assert code(e) == ("file_too_large", 413)


@pytest.mark.parametrize("name", ["a.docx", "a", "a.pdf.exe"])
def test_unsupported_type(name):
    with pytest.raises(AppError) as e:
        extract_document(name, b"hello")
    assert code(e) == ("unsupported_file_type", 415)


def test_extension_is_case_insensitive():
    assert extract_document("A.TXT", POLICY.encode()).source_type == "txt"


def test_pdf_pages_and_offsets():
    doc = extract_document("p.pdf", make_pdf([POLICY, POLICY.replace("five", "ten")]))
    assert doc.source_type == "pdf"
    assert doc.page_count == 2
    assert [p.number for p in doc.pages] == [1, 2]
    for page in doc.pages:
        assert doc.content[page.start_char : page.start_char + len(page.text)] == page.text
    assert "five" in doc.pages[0].text and "ten" in doc.pages[1].text


def test_scanned_pdf_is_unreadable_and_mentions_scan():
    with pytest.raises(AppError) as e:
        extract_document("scan.pdf", make_pdf(["", ""]))
    assert code(e) == ("document_unreadable", 422)
    assert "scanned" in e.value.message


def test_sparse_pdf_is_unreadable():
    # 20 pages x ~40 chars: total is enough but the per-page average is too low
    with pytest.raises(AppError) as e:
        extract_document("sparse.pdf", make_pdf(["Page with a few words only."] * 20))
    assert code(e) == ("document_unreadable", 422)


def test_pdf_too_many_pages():
    with pytest.raises(AppError) as e:
        extract_document("long.pdf", make_pdf([POLICY] * 21))
    assert code(e) == ("document_too_long", 422)


def test_twenty_pages_ok():
    assert extract_document("ok.pdf", make_pdf([POLICY] * 20)).page_count == 20


def test_corrupt_pdf_is_unreadable():
    with pytest.raises(AppError) as e:
        extract_document("bad.pdf", b"%PDF-1.4 this is not a pdf")
    assert code(e) == ("document_unreadable", 422)


def test_extract_text_for_pasted_document():
    assert extract_text(POLICY).content == POLICY
