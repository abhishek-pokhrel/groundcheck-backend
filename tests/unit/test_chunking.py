from app.pipeline.chunking import MAX_WORDS, MIN_WORDS, chunk_pages
from app.pipeline.extract import extract_document
from app.pipeline.text import word_count
from app.pipeline.types import Page
from tests.pdfmaker import make_pdf


def sentences(n: int, words: int = 10, tag: str = "s") -> str:
    return " ".join(
        f"{tag}{i} " + " ".join(["word"] * (words - 2)) + " end." for i in range(n)
    )


def one_page(text: str) -> list[Page]:
    return [Page(number=None, text=text, start_char=0)]


def test_short_page_is_one_chunk():
    text = "Carry over is five days. Forfeit after March."
    chunks = chunk_pages(one_page(text))
    assert len(chunks) == 1
    assert (chunks[0].start_char, chunks[0].end_char) == (0, len(text))
    assert chunks[0].text == text


def test_empty_pages_give_no_chunks():
    assert chunk_pages([]) == []
    assert chunk_pages(one_page("")) == []


def test_chunk_text_matches_offsets_and_size_bounds():
    text = sentences(60)  # ~600 words
    chunks = chunk_pages(one_page(text))
    assert len(chunks) > 3
    for c in chunks:
        assert text[c.start_char : c.end_char] == c.text
        assert word_count(c.text) <= MAX_WORDS + 10  # one sentence of slack at most
    for c in chunks[:-1]:
        assert word_count(c.text) >= MIN_WORDS


def test_one_sentence_overlap():
    text = sentences(40, tag="x")
    chunks = chunk_pages(one_page(text))
    assert len(chunks) > 2
    for a, b in zip(chunks, chunks[1:], strict=False):
        # the next chunk starts at the last sentence of the previous one
        shared = text[b.start_char : a.end_char]
        assert a.text.endswith(shared)
        assert shared.startswith("x") and shared.count(" end.") == 1
    assert chunks[-1].end_char == len(text)


def test_chunks_cover_whole_text():
    text = sentences(50)
    chunks = chunk_pages(one_page(text))
    assert chunks[0].start_char == 0
    assert chunks[-1].end_char == len(text)
    for a, b in zip(chunks, chunks[1:], strict=False):
        assert b.start_char <= a.end_char  # no gaps


def test_indexes_are_sequential_across_pages():
    pages = [Page(1, sentences(30, tag="a"), 0), Page(2, sentences(30, tag="b"), 5_000)]
    chunks = chunk_pages(pages)
    assert [c.index for c in chunks] == list(range(len(chunks)))


def test_chunks_never_cross_pages_and_keep_page_numbers():
    pdf = extract_document(
        "p.pdf", make_pdf([sentences(25, tag="a"), sentences(25, tag="b")])
    )
    chunks = chunk_pages(pdf.pages)
    assert {c.page for c in chunks} == {1, 2}
    for c in chunks:
        assert pdf.content[c.start_char : c.end_char].replace("\n", " ").split()[0][0] == (
            "a" if c.page == 1 else "b"
        )
        page = pdf.pages[c.page - 1]
        assert page.start_char <= c.start_char < c.end_char <= page.start_char + len(page.text)


def test_text_file_pages_have_no_page_number():
    chunks = chunk_pages(one_page("Some policy sentence here. Another one follows it."))
    assert chunks[0].page is None


def test_very_long_sentence_is_split():
    text = " ".join(["word"] * 400) + "."
    chunks = chunk_pages(one_page(text))
    assert len(chunks) >= 3
    for c in chunks:
        assert word_count(c.text) <= MAX_WORDS
        assert text[c.start_char : c.end_char] == c.text


def test_unicode_offsets():
    text = "Café policy applies here today. " * 30
    chunks = chunk_pages(one_page(text))
    for c in chunks:
        assert text[c.start_char : c.end_char] == c.text


def test_window_sizes_are_configurable():
    text = sentences(30)  # ~300 words
    big = chunk_pages(one_page(text), min_words=80, max_words=120)
    default = chunk_pages(one_page(text))
    assert len(default) > len(big)
    assert all(word_count(c.text) <= 120 for c in big)
