"""
unit tests for inverse/serve.py: wrapping the page and routing requests.

usage:
    python -m pytest tests/test_serve.py
"""

import pytest

import serve


def test_wrap_page_puts_the_content_in_a_document():
    page = serve.wrap_page("<h1>results</h1>")
    assert page.startswith("<!doctype html>")
    assert '<meta charset="utf-8">' in page
    assert "<body>\n<h1>results</h1>\n</body>" in page
    assert "%PAGE%" not in page


@pytest.mark.parametrize("path, is_page", [("/", True), ("/index.html", True), ("/?tab=2", True),
                                           ("/index.html#latent", True), ("/figures/a.jpg", False),
                                           ("/index.htm", False)])
def test_is_page_request(path, is_page):
    assert serve.is_page_request(path) is is_page
