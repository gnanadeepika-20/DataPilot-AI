
"""Extract text from PDF and TXT documents."""

from dataclasses import dataclass
from pathlib import Path

from pypdf import PdfReader


class DocumentLoadError(Exception):
    """Raised when a document cannot be safely processed."""


@dataclass
class DocumentData:
    """Extracted document content with source information."""

    file_name: str
    pages: list[dict[str, object]]

    @property
    def full_text(self) -> str:
        """Return all extracted page text as one string."""
        return "\n\n".join(
            str(page["text"]) for page in self.pages
        )

    @property
    def page_count(self) -> int:
        """Return the number of extracted pages."""
        return len(self.pages)


def load_document(file_path: str | Path) -> DocumentData:
    """
    Extract text from a PDF or TXT file.

    The original document is never modified.
    PDF page numbers are retained for later source citations.
    """

    if file_path is None or str(file_path).strip() == "":
        raise DocumentLoadError("No document path was provided.")

    path = Path(file_path)

    if not path.exists():
        raise DocumentLoadError(f"Document not found: {path}")

    if not path.is_file():
        raise DocumentLoadError(f"Path is not a file: {path}")

    if path.stat().st_size == 0:
        raise DocumentLoadError("The document is empty.")

    extension = path.suffix.lower()

    try:
        if extension == ".txt":
            text = path.read_text(encoding="utf-8-sig")

            if not text.strip():
                raise DocumentLoadError(
                    "The text document contains no readable content."
                )

            pages = [{"page_number": 1, "text": text}]

        elif extension == ".pdf":
            reader = PdfReader(str(path))

            if reader.is_encrypted:
                raise DocumentLoadError(
                    "Encrypted PDFs are not supported."
                )

            pages = []

            for page_number, page in enumerate(
                reader.pages, start=1
            ):
                extracted_text = page.extract_text() or ""

                if extracted_text.strip():
                    pages.append(
                        {
                            "page_number": page_number,
                            "text": extracted_text,
                        }
                    )

            if not pages:
                raise DocumentLoadError(
                    "No readable text was found in the PDF. "
                    "It may be a scanned document."
                )

        else:
            raise DocumentLoadError(
                "Unsupported file type. Upload a PDF or TXT file."
            )

    except DocumentLoadError:
        raise
    except Exception as exc:
        raise DocumentLoadError(
            f"Could not read document: {exc}"
        ) from exc

    return DocumentData(
        file_name=path.name,
        pages=pages,
    )
