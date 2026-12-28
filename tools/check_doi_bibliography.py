#!/usr/bin/env python3
"""Check that every DOI linked from the documentation has an entry in the local bibliography.

MyST turns a link to a DOI into a citation and, unless a BibTeX entry in the project carries
the same `doi` field, looks it up on doi.org while building. A lookup that times out is an
error and `myst build --strict` stops on it, so a DOI with no local entry makes the docs build
depend on doi.org answering in time. This script fails when such a DOI exists:

    python3 tools/check_doi_bibliography.py

It reads `README.md`, which the landing page includes, and every page under `docs/`, so it
should run after the generated pages are written. It needs only the standard library.
"""

from __future__ import annotations

import json
import re
import sys
from collections.abc import Iterable, Iterator
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DOCS = ROOT / "docs"
SOURCES = (ROOT / "README.md",)
PAGE_SUFFIXES = (".md", ".ipynb")

# A DOI as MyST recognises it in a link: a doi.org URL or the `doi:` scheme. The DOI itself
# runs to the first character that ends a URL in markdown or HTML.
DOI_LINK = re.compile(
    r"(?:https?://(?:dx\.)?doi\.org/|\bdoi:)(10\.\d{4,9}/[^\s<>()\[\]\"'`]+)", re.IGNORECASE
)
BIB_DOI = re.compile(r"\bdoi\s*=\s*[{\"]\s*([^}\"]+?)\s*[}\"]", re.IGNORECASE)


def normalise(doi: str) -> str:
    """Return a DOI in the form used to compare it.

    Parameters
    ----------
    doi
        A DOI as written in a page or a BibTeX entry.

    Returns
    -------
    str
        The DOI in lower case, without trailing sentence punctuation. DOIs are case
        insensitive, and MyST compares them in lower case too.
    """
    return doi.rstrip(".,;:").lower()


def pages(docs: Path) -> Iterator[Path]:
    """Yield the documentation pages under a directory, skipping build output.

    Parameters
    ----------
    docs
        The MyST project directory.

    Yields
    ------
    Path
        Each `.md` and `.ipynb` file outside `_build/`.
    """
    for path in sorted(docs.rglob("*")):
        if path.suffix in PAGE_SUFFIXES and "_build" not in path.relative_to(docs).parts:
            yield path


def text_of(path: Path) -> str:
    """Return the text of a page that a reader would see.

    Parameters
    ----------
    path
        A markdown file or a notebook.

    Returns
    -------
    str
        The file's contents, or for a notebook the source of its cells, so that a DOI in
        stored output or metadata is not mistaken for a link on the page.
    """
    raw = path.read_text(encoding="utf-8")
    if path.suffix != ".ipynb":
        return raw
    cells = json.loads(raw).get("cells", [])
    return "\n".join(
        "".join(cell["source"]) if isinstance(cell["source"], list) else cell["source"]
        for cell in cells
    )


def linked_dois(paths: Iterable[Path]) -> dict[str, list[Path]]:
    """Find the DOIs linked from a set of pages.

    Parameters
    ----------
    paths
        The pages to read.

    Returns
    -------
    dict[str, list[Path]]
        Each normalised DOI, mapped to the pages that link to it.
    """
    found: dict[str, list[Path]] = {}
    for path in paths:
        for match in DOI_LINK.finditer(text_of(path)):
            found.setdefault(normalise(match.group(1)), []).append(path)
    return found


def bibliography_dois(docs: Path) -> set[str]:
    """Collect the DOIs of the BibTeX entries MyST will load from the project.

    Parameters
    ----------
    docs
        The MyST project directory.

    Returns
    -------
    set[str]
        The normalised `doi` field of every entry in every `.bib` file outside `_build/`.
    """
    dois: set[str] = set()
    for path in sorted(docs.rglob("*.bib")):
        if "_build" in path.relative_to(docs).parts:
            continue
        dois.update(normalise(m.group(1)) for m in BIB_DOI.finditer(path.read_text("utf-8")))
    return dois


def main() -> int:
    """Report linked DOIs with no local BibTeX entry.

    Returns
    -------
    int
        0 if every linked DOI has an entry, 1 otherwise.
    """
    linked = linked_dois([*SOURCES, *pages(DOCS)])
    known = bibliography_dois(DOCS)
    missing = sorted(set(linked) - known)
    for doi in missing:
        where = ", ".join(sorted({str(p.relative_to(ROOT)) for p in linked[doi]}))
        print(f"doi:{doi} is linked from {where} but has no entry in a .bib file under docs/")
    if missing:
        print("Add an entry with a matching `doi` field to docs/references.bib.")
        return 1
    print(f"All {len(linked)} linked DOIs have a local BibTeX entry.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
