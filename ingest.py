"""Script d'ingestion multimodale du manuel PDF vers Qdrant (`maintidoc_text` et `maintidoc_visual`)."""
from __future__ import annotations

import argparse
import hashlib
import io
import logging
import re
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pymupdf
from PIL import Image

from rag.config import (
    DEFAULT_PDF_PATH,
    IMAGES_DIR,
    TEXT_COLLECTION,
    VISUAL_COLLECTION,
    OllamaModelError,
    get_document_id,
    get_document_revision,
    verify_ollama_model,
)
from rag.embeddings import encode_clip_images, encode_texts
from rag.qdrant_store import (
    count_collection_points,
    delete_document_points,
    ensure_collections,
    get_indexed_document_hash,
    get_qdrant_client,
    make_deterministic_point_id,
    upsert_points,
)

logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(message)s")
logger = logging.getLogger("maintidoc.ingest")

# Expressions régulières pour normaliser et extraire les identifiants métier du manuel
HYPHEN_NORM_RE = re.compile(
    r"\b(ALARM|FIG|AL|INC|DIAG|DISC|PROC|SAN|VOL)\s*-\s*([A-Z0-9]+)(?:\s*-\s*([A-Z0-9]+))?\b"
)
ELEMENT_ID_RE = re.compile(
    r"\b(?:ALARM-TAB-\d{2}|FIG-\d{2}|AL-\d{2}|INC-\d{3}|DIAG-[A-Z0-9]+-\d{2}|DISC-\d{2}|PROC-[A-Z0-9]+-\d{2})\b"
)
FOOTER_RE = re.compile(
    r"SAN-MAN-\d+\s*\|\s*MaintiDoc\s*\|\s*Manuel\s+pedagogique\s+fictif\s+Page\s+\d+",
    re.IGNORECASE,
)
SECTION_HEADING_RE = re.compile(
    r"^(?:\d+\.\s+|Regles prealables|Controle non intrusif|Cas DISC-\d+|"
    r"Interpretation d une photographie|Procedure standard|Arret et escalade|"
    r"Exemple de ticket|Conseils d['’]indexation|Limites du corpus)",
    re.IGNORECASE,
)


def sha256_bytes(data: bytes) -> str:
    """Calcule l'empreinte SHA-256 hexadécimale d'un contenu binaire."""
    return hashlib.sha256(data).hexdigest()


def sha256_text(text: str) -> str:
    """Calcule l'empreinte SHA-256 hexadécimale d'une chaîne UTF-8."""
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def normalize_text(raw: str) -> str:
    """Nettoie les espaces superflus et recolle les tirets d'identifiants coupés par le PDF."""
    cleaned = FOOTER_RE.sub("", raw or "")
    cleaned = re.sub(r"[ \t]+", " ", cleaned)
    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned).strip()

    def _fix_hyphen(match: re.Match[str]) -> str:
        p1, p2, p3 = match.group(1), match.group(2), match.group(3)
        return f"{p1}-{p2}-{p3}" if p3 else f"{p1}-{p2}"

    return HYPHEN_NORM_RE.sub(_fix_hyphen, cleaned)


def extract_element_ids(text: str) -> list[str]:
    """Extrait tous les `element_id` normalisés (FIG-xx, AL-xx, INC-xxx, DIAG-, DISC-, PROC-, ALARM-TAB-)."""
    seen: list[str] = []
    for m in ELEMENT_ID_RE.findall(normalize_text(text)):
        if m not in seen:
            seen.append(m)
    return seen


def _bbox_contains_center(outer: tuple[float, float, float, float], inner: tuple[float, float, float, float]) -> bool:
    """Vérifie si le centre géométrique d'un bloc tombe dans la boîte englobante d'un tableau."""
    cx = (inner[0] + inner[2]) / 2.0
    cy = (inner[1] + inner[3]) / 2.0
    return (outer[0] - 2.0 <= cx <= outer[2] + 2.0) and (outer[1] - 2.0 <= cy <= outer[3] + 2.0)


def check_blank_or_ocr_page(page: pymupdf.Page, page_num: int) -> str:
    """Rasterise une page sans texte natif : ignore si réellement blanche, sinon applique RapidOCR."""
    rect = page.rect
    # Exclure les 8 % inférieurs correspondant au pied de page courant
    body_clip = pymupdf.Rect(rect.x0, rect.y0, rect.x1, rect.y1 * 0.92)
    pix = page.get_pixmap(dpi=150, clip=body_clip, alpha=False)
    arr = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width, pix.n)

    # Ratio de pixels non blancs (< 245)
    non_white_ratio = float(np.mean(arr < 245))
    if non_white_ratio < 0.002:
        logger.info(
            "Page %d : vérifiée réellement vide après rasterisation (ratio non-blanc=%.5f) — ignorée.",
            page_num,
            non_white_ratio,
        )
        return ""

    logger.info("Page %d : contenu visuel détecté sans texte natif — lancement de l'OCR local...", page_num)
    try:
        from rapidocr_onnxruntime import RapidOCR

        ocr_engine = RapidOCR()
        png_bytes = pix.tobytes("png")
        result, _ = ocr_engine(png_bytes)
        if not result:
            return ""
        lines = [str(item[1]).strip() for item in result if len(item) >= 2 and str(item[1]).strip()]
        return normalize_text("\n".join(lines))
    except Exception as exc:
        logger.warning("OCR local indisponible sur la page %d (%s).", page_num, exc)
        return ""


def _extract_clean_table_rows(page: pymupdf.Page, table: Any) -> list[list[str]]:
    """Extrait les cellules d'un tableau PyMuPDF via leur rectangle afin de préserver espaces et tirets."""
    extracted_rows: list[list[str]] = []
    for row_obj in table.rows:
        row_cells: list[str] = []
        for cell_rect in row_obj.cells:
            if cell_rect is None:
                row_cells.append("")
            else:
                txt = page.get_text("text", clip=cell_rect, sort=True)
                cell_clean = re.sub(r"\s+", " ", normalize_text(txt)).strip()
                row_cells.append(cell_clean)
        if any(row_cells):
            extracted_rows.append(row_cells)
    return extracted_rows


def _choose_table_row_element_id(
    page_num: int,
    table_idx: int,
    row_idx: int,
    headers: list[str],
    values: list[str],
    row_text: str,
    page_full_text: str,
) -> tuple[str, list[str]]:
    """Détermine l'`element_id` principal et la liste complète des IDs liés à une ligne de tableau."""
    found_ids = extract_element_ids(row_text)
    first_val = values[0].strip() if values else ""
    header_join = " ".join(h.lower() for h in headers)

    # Tableau du jeu d'évaluation (section 7, Q01..Q12) : ne pas usurper l'element_id de la source cible
    if re.fullmatch(r"Q\d{2}", first_val):
        eid = f"P{page_num:02d}-{first_val}"
        return eid, [eid, *found_ids]

    # Tableau d'index récapitulatif en annexe (page 9) : garder un ID d'annexe distinct
    if page_num == 9 and "reference" in header_join and "contenu" in header_join:
        eid = f"P09-ANNEXE-{row_idx:02d}"
        return eid, [eid, *found_ids]

    # Tableau des codes d'alarmes (page 5) référencé comme ALARM-TAB-01 dans le manuel
    if "code" in header_join and ("signification" in header_join or first_val.startswith("AL-")):
        primary = "ALARM-TAB-01" if "ALARM-TAB-01" in page_full_text or page_num == 5 else (found_ids[0] if found_ids else f"P{page_num:02d}-TAB{table_idx:02d}-R{row_idx:02d}")
        all_ids = [primary] + [x for x in found_ids if x != primary]
        return primary, all_ids

    # Tableau d'historique d'incidents (INC-104, INC-117, etc.)
    if first_val.startswith("INC-"):
        all_ids = [first_val] + [x for x in found_ids if x != first_val]
        return first_val, all_ids

    # Tableau d'exemple de ticket (section 6)
    if page_num == 7 and "champ" in header_join and "exemple" in header_join:
        eid = "SECTION-6"
        return eid, [eid, f"P07-TICKET-EX-{row_idx:02d}", *found_ids]

    if found_ids:
        return found_ids[0], found_ids

    fallback = f"P{page_num:02d}-TAB{table_idx:02d}-R{row_idx:02d}"
    return fallback, [fallback]


def _choose_paragraph_element_id(page_num: int, chunk_idx: int, chunk_text: str) -> tuple[str, list[str]]:
    """Détermine l'`element_id` principal d'un paragraphe (priorité aux procédures DIAG/DISC/PROC puis FIG)."""
    found_ids = extract_element_ids(chunk_text)

    # Priorité aux identifiants de procédures / tableaux nommés dans le paragraphe
    for prefix in ("DIAG-", "DISC-", "PROC-", "ALARM-TAB-"):
        for item in found_ids:
            if item.startswith(prefix):
                return item, found_ids

    if found_ids:
        return found_ids[0], found_ids

    # Détection de section numérotée (ex: "2. Reseau..." -> SECTION-2)
    sec_match = re.match(r"^(\d+)\.\s+", chunk_text.strip())
    if sec_match:
        sec_id = f"SECTION-{sec_match.group(1)}"
        return sec_id, [sec_id]

    if "Conseils d" in chunk_text and "indexation" in chunk_text:
        return "P09-CONSEILS-INDEXATION", ["P09-CONSEILS-INDEXATION"]

    fallback = f"P{page_num:02d}-TEXT-{chunk_idx:02d}"
    return fallback, [fallback]


def extract_pdf_elements(
    pdf_path: Path,
    document_id: str,
    revision: str,
    images_dir: Path = IMAGES_DIR,
    access_groups: list[str] | None = None,
) -> tuple[str, list[dict[str, Any]], list[dict[str, Any]]]:
    """Extrait les points textuels/tableaux et visuels depuis le PDF avec métadonnées complètes."""
    if not pdf_path.is_file():
        raise FileNotFoundError(f"Fichier PDF introuvable : {pdf_path}")

    groups = access_groups or ["maintenance"]
    images_dir.mkdir(parents=True, exist_ok=True)
    pdf_bytes = pdf_path.read_bytes()
    pdf_sha256 = sha256_bytes(pdf_bytes)

    doc = pymupdf.open(stream=pdf_bytes, filetype="pdf")
    text_records: list[dict[str, Any]] = []
    visual_records: list[dict[str, Any]] = []
    seen_point_ids: set[str] = set()

    try:
        for page_idx, page in enumerate(doc):
            page_num = page_idx + 1
            raw_page_text = normalize_text(page.get_text("text", sort=True))

            # 1. Extraction des tableaux (une ligne = un point avec en-têtes répétés + row dict)
            table_bboxes: list[tuple[float, float, float, float]] = []
            try:
                detected_tables = page.find_tables().tables
            except Exception as exc:
                logger.warning("Détection de tableaux échouée page %d : %s", page_num, exc)
                detected_tables = []

            for t_idx, table in enumerate(detected_tables, start=1):
                tbbox = tuple(float(v) for v in table.bbox)
                table_bboxes.append(tbbox)
                clean_rows = _extract_clean_table_rows(page, table)
                if len(clean_rows) < 2:
                    continue

                headers = [
                    h if h else f"Colonne_{i + 1}"
                    for i, h in enumerate(clean_rows[0])
                ]
                for r_idx, values in enumerate(clean_rows[1:], start=1):
                    padded = values + [""] * (len(headers) - len(values))
                    row_dict = {headers[i]: padded[i] for i in range(len(headers))}
                    if not any(v.strip() for v in row_dict.values()):
                        continue

                    formatted_row = " | ".join(
                        f"{col}: {val}" for col, val in row_dict.items() if val.strip()
                    )
                    elem_id, all_ids = _choose_table_row_element_id(
                        page_num=page_num,
                        table_idx=t_idx,
                        row_idx=r_idx,
                        headers=headers,
                        values=padded,
                        row_text=formatted_row,
                        page_full_text=raw_page_text,
                    )
                    c_sha = sha256_text(f"p{page_num}:tableau:{formatted_row}")
                    pid = make_deterministic_point_id(document_id, c_sha)
                    if pid in seen_point_ids:
                        continue
                    seen_point_ids.add(pid)

                    text_records.append(
                        {
                            "point_id": pid,
                            "payload": {
                                "document_id": document_id,
                                "document_sha256": pdf_sha256,
                                "revision": revision,
                                "page": page_num,
                                "element_id": elem_id,
                                "all_element_ids": all_ids,
                                "type": "tableau",
                                "text": formatted_row,
                                "row": row_dict,
                                "image_path": None,
                                "access_groups": groups,
                                "content_sha256": c_sha,
                            },
                        }
                    )

            # 2. Extraction des blocs de texte hors tableaux (préserve légendes, procédures et bas de page 9)
            blocks = page.get_text("blocks", sort=True)
            free_paragraphs: list[str] = []
            for b in blocks:
                if len(b) < 7 or b[6] != 0:  # b[6] == 0 => bloc texte
                    continue
                b_rect = (float(b[0]), float(b[1]), float(b[2]), float(b[3]))
                if any(_bbox_contains_center(tb, b_rect) for tb in table_bboxes):
                    continue
                b_txt = normalize_text(str(b[4]))
                if b_txt:
                    free_paragraphs.append(b_txt)

            # Si aucun texte ni tableau n'est présent sur la page (ex. page 8), vérifier par rasterisation / OCR
            if not free_paragraphs and not table_bboxes:
                ocr_text = check_blank_or_ocr_page(page, page_num)
                if ocr_text:
                    free_paragraphs.append(ocr_text)

            # Regroupement logique des paragraphes en sections cohérentes (sans perdre les petits blocs en bas de page)
            grouped_chunks: list[str] = []
            current_buf: list[str] = []
            for para in free_paragraphs:
                is_new_section = bool(SECTION_HEADING_RE.match(para))
                current_len = sum(len(x) for x in current_buf)
                if current_buf and (is_new_section or current_len + len(para) > 900):
                    grouped_chunks.append("\n".join(current_buf))
                    current_buf = [para]
                else:
                    current_buf.append(para)
            if current_buf:
                grouped_chunks.append("\n".join(current_buf))

            # Propager le numéro de section de la page aux sous-blocs de la même page pour faciliter la traçabilité
            page_sec_match = re.search(r"(?:^|\n)\s*(\d+)\.\s+[A-Za-zÀ-ÿ]", raw_page_text)
            page_section_tag = f"SECTION-{page_sec_match.group(1)}" if page_sec_match else None

            for c_idx, chunk in enumerate(grouped_chunks, start=1):
                elem_id, all_ids = _choose_paragraph_element_id(page_num, c_idx, chunk)
                if page_section_tag and page_section_tag not in all_ids:
                    all_ids.append(page_section_tag)

                c_sha = sha256_text(f"p{page_num}:texte:{chunk}")
                pid = make_deterministic_point_id(document_id, c_sha)
                if pid in seen_point_ids:
                    continue
                seen_point_ids.add(pid)

                text_records.append(
                    {
                        "point_id": pid,
                        "payload": {
                            "document_id": document_id,
                            "document_sha256": pdf_sha256,
                            "revision": revision,
                            "page": page_num,
                            "element_id": elem_id,
                            "all_element_ids": all_ids,
                            "type": "texte",
                            "text": chunk,
                            "image_path": None,
                            "access_groups": groups,
                            "content_sha256": c_sha,
                        },
                    }
                )

            # 3. Extraction des schémas (FIG-01..FIG-05) et de la photo de couverture
            seen_xrefs: set[int] = set()
            page_figs = [fid for fid in extract_element_ids(raw_page_text) if fid.startswith("FIG-")]
            # Recherche d'une légende explicite "FIG-xx : ..." sur la page
            caption_match = re.search(r"(FIG-\d{2}\s*:\s*[^\n]+(?:\n[^\n]+)?)", raw_page_text)
            caption_text = (
                re.sub(r"\s+", " ", caption_match.group(1)).strip()
                if caption_match
                else (raw_page_text[:300].replace("\n", " ") if raw_page_text else f"Illustration page {page_num}")
            )

            img_counter = 0
            for img_info in page.get_images(full=True):
                xref = int(img_info[0])
                if xref in seen_xrefs:
                    continue
                seen_xrefs.add(xref)

                extracted = doc.extract_image(xref)
                if not extracted or "image" not in extracted:
                    continue
                raw_img_bytes: bytes = extracted["image"]
                with Image.open(io.BytesIO(raw_img_bytes)) as pil_im:
                    width, height = pil_im.size
                    if width < 120 or height < 85:
                        continue
                    # Sauvegarde en PNG propre dans data/images/
                    png_buf = io.BytesIO()
                    pil_im.convert("RGB").save(png_buf, format="PNG")
                    png_bytes = png_buf.getvalue()

                img_counter += 1
                if page_figs:
                    fig_id = page_figs[min(img_counter - 1, len(page_figs) - 1)]
                elif page_num == 1:
                    fig_id = "COVER-01"
                else:
                    fig_id = f"P{page_num:02d}-IMG-{img_counter:02d}"

                img_filename = f"{document_id}_p{page_num:02d}_{fig_id}.png"
                saved_path = images_dir / img_filename
                saved_path.write_bytes(png_bytes)

                # Chemin relatif portable (compatible Windows/macOS/Linux via pathlib)
                rel_img_path = saved_path.relative_to(images_dir.parent.parent).as_posix()
                img_sha = sha256_bytes(raw_img_bytes)
                pid = make_deterministic_point_id(document_id, img_sha)
                if pid in seen_point_ids:
                    continue
                seen_point_ids.add(pid)

                visual_records.append(
                    {
                        "point_id": pid,
                        "abs_image_path": saved_path,
                        "payload": {
                            "document_id": document_id,
                            "document_sha256": pdf_sha256,
                            "revision": revision,
                            "page": page_num,
                            "element_id": fig_id,
                            "all_element_ids": [fig_id],
                            "type": "image",
                            "text": caption_text,
                            "image_path": rel_img_path,
                            "access_groups": groups,
                            "content_sha256": img_sha,
                        },
                    }
                )
    finally:
        doc.close()

    return pdf_sha256, text_records, visual_records


def ingest_pdf(
    pdf_path: Path = DEFAULT_PDF_PATH,
    reset: bool = False,
    qdrant_url: str | None = None,
    qdrant_local_path: Path | str | None = None,
    force_local: bool = False,
    skip_if_unchanged: bool = False,
) -> dict[str, Any]:
    """Exécute le pipeline complet PyMuPDF -> Chunks/Tableaux/Images -> Embeddings -> Qdrant."""
    document_id = get_document_id()
    revision = get_document_revision()

    client, mode = get_qdrant_client(
        url=qdrant_url,
        local_path=qdrant_local_path,
        force_local=force_local,
    )
    logger.info("Qdrant connecté en mode : %s", mode)

    ensure_collections(client, reset=reset)

    if skip_if_unchanged and not reset and pdf_path.is_file():
        quick_sha = sha256_bytes(pdf_path.read_bytes())
        if get_indexed_document_hash(client, document_id) == quick_sha:
            total_text = count_collection_points(client, TEXT_COLLECTION, document_id=document_id)
            total_visual = count_collection_points(client, VISUAL_COLLECTION, document_id=document_id)
            if total_text > 0 and total_visual > 0:
                return {
                    "mode": mode,
                    "document_id": document_id,
                    "revision": revision,
                    "pdf_sha256": quick_sha,
                    "upserted_text": 0,
                    "upserted_visual": 0,
                    "total_text_in_qdrant": total_text,
                    "total_visual_in_qdrant": total_visual,
                }

    pdf_sha256, text_records, visual_records = extract_pdf_elements(
        pdf_path=pdf_path,
        document_id=document_id,
        revision=revision,
    )

    existing_hash = get_indexed_document_hash(client, document_id)
    if existing_hash and existing_hash != pdf_sha256:
        logger.info(
            "Changement du hash PDF détecté pour %s (%s -> %s) : suppression des anciens points...",
            document_id,
            existing_hash[:12],
            pdf_sha256[:12],
        )
        delete_document_points(client, document_id)
    elif reset and not existing_hash:
        logger.info("Collections Qdrant réinitialisées (--reset).")

    logger.info("Calcul séquentiel des embeddings texte BGE-M3 (%d points)...", len(text_records))
    text_vectors = encode_texts([r["payload"]["text"] for r in text_records])
    upserted_text = upsert_points(client, TEXT_COLLECTION, text_records, text_vectors)

    logger.info("Calcul séquentiel des embeddings visuels CLIP (%d images)...", len(visual_records))
    vis_paths = [r["abs_image_path"] for r in visual_records]
    clean_vis_records = [{"point_id": r["point_id"], "payload": r["payload"]} for r in visual_records]
    visual_vectors = encode_clip_images(vis_paths)
    upserted_visual = upsert_points(client, VISUAL_COLLECTION, clean_vis_records, visual_vectors)

    total_text = count_collection_points(client, TEXT_COLLECTION, document_id=document_id)
    total_visual = count_collection_points(client, VISUAL_COLLECTION, document_id=document_id)

    summary = {
        "mode": mode,
        "document_id": document_id,
        "revision": revision,
        "pdf_sha256": pdf_sha256,
        "upserted_text": upserted_text,
        "upserted_visual": upserted_visual,
        "total_text_in_qdrant": total_text,
        "total_visual_in_qdrant": total_visual,
    }
    logger.info("Ingestion terminée : %s", summary)
    return summary


def main() -> None:
    """Point d'entrée CLI (`python ingest.py --pdf ... --reset`)."""
    parser = argparse.ArgumentParser(description="Ingestion du manuel PDF MaintiDoc dans Qdrant.")
    parser.add_argument(
        "--pdf",
        type=Path,
        default=DEFAULT_PDF_PATH,
        help="Chemin du manuel PDF à indexer.",
    )
    parser.add_argument(
        "--reset",
        action="store_true",
        help="Supprime et recrée les collections Qdrant avant l'indexation.",
    )
    args = parser.parse_args()

    # Vérification stricte de la présence du modèle Ollama configuré au démarrage
    try:
        model_name = verify_ollama_model()
        logger.info("Modèle Ollama vérifié via `ollama list` : %s", model_name)
    except OllamaModelError as err:
        print(f"[ERREUR OLLAMA] {err}", file=sys.stderr)
        sys.exit(1)

    try:
        ingest_pdf(pdf_path=args.pdf, reset=args.reset)
    except Exception as exc:
        print(f"[ERREUR INGESTION] {type(exc).__name__}: {exc}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
