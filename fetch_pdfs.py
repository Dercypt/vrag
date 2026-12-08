"""Download a sample of QASPER arXiv PDFs with a polite request delay."""

from __future__ import annotations

import os
import time
import urllib.request

from datasets import load_dataset


def main() -> None:
    """Load the allenai/qasper dataset and download the first 10 train PDFs from arXiv."""
    ds = load_dataset("allenai/qasper", trust_remote_code=True)
    os.makedirs("pdfs", exist_ok=True)

    for paper in ds["train"].select(range(10)):
        paper_id = paper["id"]
        url = f"https://arxiv.org/pdf/{paper_id}.pdf"
        out_path = os.path.join("pdfs", f"{paper_id}.pdf")

        if os.path.exists(out_path) and os.path.getsize(out_path) > 0:
            print(f"Skipping (already exists): {paper_id}")
            continue

        try:
            urllib.request.urlretrieve(url, out_path)
            print(f"Downloaded: {paper_id}")
        except Exception as exc:
            print(f"Failed {paper_id}: {exc}")

        time.sleep(3)


if __name__ == "__main__":
    main()
