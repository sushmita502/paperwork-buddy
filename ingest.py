"""
ingest.py
Downloads official French admin pages and saves their main text into docs/
Each file starts with a SOURCE line so the assistant can cite it later.

Run:  python ingest.py
"""

import os
import requests
from bs4 import BeautifulSoup

PAGES = {
    "titre_de_sejour.txt": "https://www.service-public.gouv.fr/particuliers/vosdroits/F2231",
    "apl.txt": "https://www.service-public.gouv.fr/particuliers/vosdroits/F1563",
    "securite_sociale.txt": "https://www.service-public.gouv.fr/particuliers/vosdroits/F675",
    "ameli_international.txt": "https://www.etudiant.gouv.fr/fr/la-securite-sociale-pour-les-etudiants-internationaux-217",
    "compte_bancaire.txt": "https://www.service-public.gouv.fr/particuliers/vosdroits/F2417",
}

HEADERS = {"User-Agent": "Mozilla/5.0 (paperwork-buddy student project)"}


BLOCK_TAGS = ["h1", "h2", "h3", "h4", "p", "li"]


def get_main_text(html):
    soup = BeautifulSoup(html, "html.parser")

    # remove parts we never want: scripts, menus, buttons, pop-ups
    for tag in soup(["script", "style", "nav", "header", "footer", "form", "aside", "button", "dialog"]):
        tag.decompose()
    for tag in soup.select("[role=dialog], [aria-hidden=true]"):
        tag.decompose()

    # the real content starts at the page title (h1), so skip everything before it
    start = soup.find("h1")
    blocks = start.find_all_next(BLOCK_TAGS) if start else soup.find_all(BLOCK_TAGS)
    if start:
        blocks = [start] + blocks

    lines = []
    for block in blocks:
        # a list item that contains paragraphs would repeat their text, so skip it
        if block.name == "li" and block.find("p"):
            continue
        # join the pieces inside one block with spaces, so sentences stay whole
        text = block.get_text(" ", strip=True)
        text = " ".join(text.split())
        if text and (not lines or lines[-1] != text):
            lines.append(text)
    return "\n".join(lines)


def main():
    os.makedirs("docs", exist_ok=True)
    for filename, url in PAGES.items():
        print("Downloading", url)
        response = requests.get(url, headers=HEADERS, timeout=30)
        response.raise_for_status()
        text = get_main_text(response.text)
        with open(os.path.join("docs", filename), "w", encoding="utf-8") as f:
            f.write("SOURCE: " + url + "\n")
            f.write(text)
        print("  saved docs/" + filename, "(" + str(len(text)) + " characters)")


if __name__ == "__main__":
    main()
