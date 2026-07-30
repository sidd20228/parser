#!/usr/bin/env python3
"""
EnronQA Semantic Search System — Semantic Streaming Ingestion Pipeline

Source: 5 randomly-selected .zip archives from a local directory. Only .eml
entries within each zip are read and ingested (native_/other file types are
skipped).
"""

import os
import re
import glob
import random
import logging
import warnings
import zipfile
import quopri
import email
import xml.etree.ElementTree as ET
from email import policy
from email.message import Message
from email.utils import parsedate_to_datetime
from typing import Dict, Optional, List, Tuple
import eml_parser as _ep

import numpy as np
import scipy.sparse
import torch
import nltk
from nltk.tokenize import sent_tokenize
from bs4 import BeautifulSoup, NavigableString, Tag
from transformers import AutoTokenizer

from pymilvus import MilvusClient, DataType
from pymilvus.model.sparse import SpladeEmbeddingFunction
from sentence_transformers import SentenceTransformer
from tqdm.auto import tqdm

warnings.filterwarnings("ignore")
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)

# ── Global Toggles & Config ───────────────────────────────────────────────────
USE_MILVUS_LITE = True
MILVUS_LITE_PATH = "./milvus_enron4.db"
MILVUS_DOCKER_URI = "http://localhost:19530"
COLLECTION_NAME = "enron_qa_hybrid"

DENSE_MODEL_ID = "BAAI/bge-base-en-v1.5"
SPARSE_MODEL_ID = "naver/splade_v2_max"
SEMANTIC_MODEL_ID = "all-MiniLM-L6-v2"

# Chunking Limits
SOFT_TOKEN_LIMIT = 200
HARD_TOKEN_LIMIT = 510

# H100 Production Targets
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
DENSE_BATCH_SIZE = 2048
SPLADE_BATCH_SIZE = 128
MAX_EMAILS = 9999999

# Streaming Memory Management
DOC_BUFFER_SIZE = 2000  # Number of raw emails to buffer before batch-processing

# ── Local Data Source Config ──────────────────────────────────────────────────
ENRON_ZIP_DIR = "/home/sid/downloads/enron/"
NUM_RANDOM_ZIPS = 5

# ── NLTK Setup (Fault Tolerant) ───────────────────────────────────────────────
try:
    nltk.download("punkt", quiet=True)
    nltk.download("punkt_tab", quiet=True)
except (ET.ParseError, Exception) as e:
    logger.warning(f"NLTK remote index check failed. Assuming locally cached. {e}")

# ── Preprocessing Logic ───────────────────────────────────────────────────────
def clean_qp_artifacts(text: str) -> str:
    """Forcefully decodes orphaned Quoted-Printable text and cleans lingering artifacts."""
    if not text:
        return text
    try:
        text = quopri.decodestring(text.encode('utf-8')).decode('utf-8', errors='replace')
    except Exception:
        pass
    text = re.sub(r'=\s*\n', '', text)
    text = text.replace('=20', ' ').replace('=09', '\t').replace('=3D', '=')
    return re.sub(r'[ \t]+', ' ', text).strip()

def extract_email_metadata(email_message: Message) -> dict:
    return _ep.extract_email_metadata_compat(email_message)

def remove_original_message_block(decoded_text: str) -> str:
    if not decoded_text:
        return decoded_text

    # Eradicate EDRM ZL Technologies Legal Disclaimer
    edrm_pattern = re.compile(r"(?mi)^\*+[\s\n]*EDRM Enron Email Data Set[\s\S]*")
    match = edrm_pattern.search(decoded_text)
    if match:
        decoded_text = decoded_text[:match.start()]

    boundary_pattern = r"(?mi)^[-= _]*\s*(?:Begin\s+)?(?:Forwarded|Original)\s+message\s*[-= _]*$"
    decoded_text = re.sub(boundary_pattern, "", decoded_text)
    header_pattern = r"(?mi)^(?:From|To|Subject|Cc|Bcc|Date|Sent)\s*:.*(?:\n[ \t]+.*)*$"
    decoded_text = re.sub(header_pattern, "", decoded_text)

    signoffs = [
        r"Regards", r"Best\s*regards", r"Warm\s*regards", r"Kind\s*regards",
        r"Thanks", r"Thank\s*you", r"Thanks\s*(?:and|&)\s*regards",
        r"Sincerely", r"Cheers", r"Yours\s*(?:truly|faithfully)", r"भवदीय", r"सादर"
    ]
    signoff_pattern = rf"(?mi)^[ \t]*(?:{'|'.join(signoffs)})[ \t,.\-]*$"
    decoded_text = re.sub(signoff_pattern, "", decoded_text)
    return re.sub(r"\n{3,}", "\n\n", decoded_text).strip()

def extract_email_body(msg: Message) -> Dict[str, Optional[str]]:
    body = {"plain": None, "html": None}
    try:
        if msg.is_multipart():
            for part in msg.walk():
                if "attachment" in str(part.get("Content-Disposition", "")):
                    continue
                content_type = part.get_content_type()
                if content_type == "text/plain" and body["plain"] is None:
                    payload = part.get_payload(decode=True)
                    if payload:
                        raw = payload.decode(part.get_content_charset() or 'utf-8', errors="replace").strip()
                        body["plain"] = remove_original_message_block(clean_qp_artifacts(raw))
                elif content_type == "text/html" and body["html"] is None:
                    payload = part.get_payload(decode=True)
                    if payload:
                        raw = payload.decode(part.get_content_charset() or 'utf-8', errors="replace").strip()
                        body["html"] = remove_original_message_block(clean_qp_artifacts(raw))
        else:
            payload = msg.get_payload(decode=True)
            if payload:
                content = clean_qp_artifacts(payload.decode(msg.get_content_charset() or 'utf-8', errors="replace").replace("\r", ""))
                processed = remove_original_message_block(content)
                if msg.get_content_type() == "text/html":
                    body["html"] = processed
                else:
                    body["plain"] = processed
    except Exception as e:
        logger.error(f"Error extracting body: {e}")
    return body

def extract_visible_text_from_html(html_content: str) -> str:
    soup = BeautifulSoup(html_content, "html.parser")
    block_elements = {"p", "div", "br", "section", "article", "header", "footer", "li", "ul", "ol", "table", "tr", "td", "blockquote"}
    def process_element(element) -> list:
        texts = []
        for child in element.children:
            if isinstance(child, NavigableString):
                text = str(child).strip()
                if text:
                    texts.append(text)
            elif isinstance(child, Tag):
                tag_name = child.name
                if tag_name in {"script", "style", "head"}:
                    continue
                elif tag_name in ["b", "strong"]:
                    bold_text = " ".join(process_element(child))
                    if bold_text:
                        texts.append((bold_text + " ") * 3)
                elif tag_name == "img":
                    alt_text = child.get("alt", "[inline image]")
                    if alt_text:
                        texts.append(alt_text)
                else:
                    inner_texts = process_element(child)
                    if inner_texts:
                        inner_joined = " ".join(inner_texts)
                        if tag_name in block_elements:
                            texts.append(inner_joined + "\n")
                        else:
                            texts.append(inner_joined)
        return texts
    return " ".join(" ".join(process_element(soup.body or soup)).split())

def parse_epoch_time(date_str: str) -> int:
    try:
        if not date_str:
            return 0
        return int(parsedate_to_datetime(date_str).timestamp())
    except Exception:
        return 0

# ── Local Zip / .eml Discovery ────────────────────────────────────────────────
def collect_eml_entries_from_zips(zip_dir: str, num_zips: int) -> List[Tuple[str, str]]:
    """
    Pick `num_zips` random zip files from `zip_dir` and return a flat list of
    (zip_path, eml_entry_name) tuples for every .eml file found inside them.
    Non-.eml entries (native_*, pst artifacts, etc.) are ignored.
    """
    all_zips = glob.glob(os.path.join(zip_dir, "*.zip"))
    if not all_zips:
        raise FileNotFoundError(f"No .zip files found in {zip_dir}")

    chosen_zips = random.sample(all_zips, min(num_zips, len(all_zips)))
    logger.info(f"Selected {len(chosen_zips)} random zip(s): {[os.path.basename(z) for z in chosen_zips]}")

    entries: List[Tuple[str, str]] = []
    for zip_path in chosen_zips:
        with zipfile.ZipFile(zip_path, 'r') as z:
            eml_files = [f for f in z.namelist() if f.lower().endswith('.eml') and not f.endswith('/')]
            logger.info(f"  {os.path.basename(zip_path)}: {len(eml_files)} .eml file(s)")
            entries.extend((zip_path, f) for f in eml_files)

    return entries

# ── Core Streaming Logic (Semantic Chunking & Embedding) ──────────────────────
def process_and_insert_docs(doc_buffer: List[Dict], sent_model, dense_model, splade_ef, tokenizer, client):
    if not doc_buffer:
        return

    all_sentences = []
    doc_sent_spans = []

    # 1. Flatten all documents into sentences for parallel processing
    current_idx = 0
    for doc in doc_buffer:
        sentences = sent_tokenize(doc["text"])
        if not sentences:
            doc_sent_spans.append((0, 0, []))
            continue

        tok_counts = [len(tokenizer.tokenize(s)) for s in sentences]
        all_sentences.extend(sentences)
        doc_sent_spans.append((current_idx, current_idx + len(sentences), tok_counts))
        current_idx += len(sentences)

    # 2. Extract semantic features in one massive GPU sweep
    if all_sentences:
        sent_embs = sent_model.encode(all_sentences, batch_size=DENSE_BATCH_SIZE, normalize_embeddings=True, convert_to_numpy=True)
    else:
        sent_embs = np.array([])

    # 3. Assemble Semantic Chunks (Soft/Hard Constraint Logic)
    chunk_payloads = []
    for i, doc in enumerate(doc_buffer):
        start, end, tok_counts = doc_sent_spans[i]
        if start == end:
            continue

        doc_sents = all_sentences[start:end]
        doc_embs = sent_embs[start:end]

        if len(doc_embs) > 1:
            sims = np.sum(doc_embs[:-1] * doc_embs[1:], axis=1)
            threshold = np.mean(sims) - 0.5 * np.std(sims) if len(sims) > 0 else 0
        else:
            sims = []
            threshold = 0

        chunks = []
        curr_chunk = []
        curr_tokens = 0

        for j, (sent, tok_count) in enumerate(zip(doc_sents, tok_counts)):

            if tok_count > HARD_TOKEN_LIMIT:
                if curr_chunk:
                    chunks.append(" ".join(curr_chunk))
                    curr_chunk, curr_tokens = [], 0

                words = sent.split()
                tmp_chunk, tmp_toks = [], 0
                for w in words:
                    w_tok = len(tokenizer.tokenize(w))
                    if tmp_toks + w_tok > HARD_TOKEN_LIMIT:
                        chunks.append(" ".join(tmp_chunk))
                        tmp_chunk, tmp_toks = [w], w_tok
                    else:
                        tmp_chunk.append(w)
                        tmp_toks += w_tok
                if tmp_chunk:
                    curr_chunk, curr_tokens = tmp_chunk, tmp_toks
                continue

            is_semantic_boundary = (j > 0 and sims[j - 1] < threshold)

            if curr_tokens + tok_count > HARD_TOKEN_LIMIT:
                chunks.append(" ".join(curr_chunk))
                curr_chunk = [sent]
                curr_tokens = tok_count
            elif curr_tokens + tok_count > SOFT_TOKEN_LIMIT and is_semantic_boundary:
                chunks.append(" ".join(curr_chunk))
                curr_chunk = [sent]
                curr_tokens = tok_count
            else:
                curr_chunk.append(sent)
                curr_tokens += tok_count

        if curr_chunk:
            chunks.append(" ".join(curr_chunk))

        context_str = f"Sender: {doc['sender']} | Date: {doc['timestamp']} | Subject: {doc['subject']}\n\n"
        for ch_idx, ch in enumerate(chunks):
            final_text = (context_str + ch).strip()[:65500]
            chunk_payloads.append({
                "chunk_id": f"{doc['doc_id']}::ch_{ch_idx}",
                "doc_id": doc["doc_id"],
                "sender": doc["sender"],
                "timestamp": doc["timestamp"],
                "subject": doc["subject"],
                "text": final_text
            })

    if not chunk_payloads:
        return

    # 4. Final Document Embeddings (BGE & SPLADE)
    chunk_texts = [c["text"] for c in chunk_payloads]
    dense_vecs = dense_model.encode(chunk_texts, batch_size=DENSE_BATCH_SIZE, normalize_embeddings=True, convert_to_numpy=True)

    sparse_vecs = []
    for i in range(0, len(chunk_texts), SPLADE_BATCH_SIZE):
        batch = chunk_texts[i:i + SPLADE_BATCH_SIZE]
        raw_sparse = splade_ef.encode_documents(batch)
        if scipy.sparse.issparse(raw_sparse):
            csr = raw_sparse.tocsr()
            for j in range(csr.shape[0]):
                s_ptr, e_ptr = csr.indptr[j], csr.indptr[j + 1]
                sparse_vecs.append({int(csr.indices[k]): float(csr.data[k]) for k in range(s_ptr, e_ptr)})
        else:
            sparse_vecs.extend(raw_sparse)

    # 5. Insert into Database
    for i, c in enumerate(chunk_payloads):
        c["dense_vector"] = dense_vecs[i].tolist()
        c["sparse_vector"] = sparse_vecs[i]

    for i in range(0, len(chunk_payloads), 1000):
        client.insert(COLLECTION_NAME, chunk_payloads[i:i + 1000])

# ── Main Execution ────────────────────────────────────────────────────────────
def main():
    logger.info("Connecting to Milvus and preparing schema...")
    uri = MILVUS_LITE_PATH if USE_MILVUS_LITE else MILVUS_DOCKER_URI
    client = MilvusClient(uri)

    if client.has_collection(COLLECTION_NAME):
        client.drop_collection(COLLECTION_NAME)

    schema = MilvusClient.create_schema(auto_id=False, enable_dynamic_field=True)
    schema.add_field("chunk_id", DataType.VARCHAR, max_length=65535, is_primary=True)
    schema.add_field("doc_id", DataType.VARCHAR, max_length=65535)
    schema.add_field("sender", DataType.VARCHAR, max_length=65535)
    schema.add_field("timestamp", DataType.INT64)
    schema.add_field("subject", DataType.VARCHAR, max_length=65535)
    schema.add_field("text", DataType.VARCHAR, max_length=65535)
    schema.add_field("dense_vector", DataType.FLOAT_VECTOR, dim=768)
    schema.add_field("sparse_vector", DataType.SPARSE_FLOAT_VECTOR)

    client.create_collection(COLLECTION_NAME, schema=schema)
    idx_params = client.prepare_index_params()
    idx_params.add_index("dense_vector", index_type="HNSW", metric_type="IP", params={"M": 16, "efConstruction": 200})
    idx_params.add_index("sparse_vector", index_type="SPARSE_INVERTED_INDEX", metric_type="IP", params={"drop_ratio_build": 0.2})
    client.create_index(COLLECTION_NAME, index_params=idx_params)
    client.load_collection(COLLECTION_NAME)

    logger.info("Initializing models...")
    sent_model = SentenceTransformer(SEMANTIC_MODEL_ID, device=DEVICE)
    dense_model = SentenceTransformer(DENSE_MODEL_ID, device=DEVICE)
    tokenizer = AutoTokenizer.from_pretrained(DENSE_MODEL_ID)

    splade_ef = SpladeEmbeddingFunction(model_name=SPARSE_MODEL_ID, device=DEVICE)
    if not hasattr(splade_ef.model.tokenizer, 'batch_encode_plus'):
        splade_ef.model.tokenizer.batch_encode_plus = splade_ef.model.tokenizer.__call__

    logger.info(f"Scanning {ENRON_ZIP_DIR} for zip archives...")
    eml_entries = collect_eml_entries_from_zips(ENRON_ZIP_DIR, NUM_RANDOM_ZIPS)
    logger.info(f"Total .eml files to process: {len(eml_entries)}")

    if not eml_entries:
        logger.warning("No .eml entries found in the selected zip(s). Nothing to ingest.")
        return

    logger.info("Beginning Batch-Streaming Ingestion...")
    seen_docs = set()
    doc_buffer = []
    total_docs_processed = 0

    # Keep zip handles open across the loop rather than reopening per-file
    open_zips: Dict[str, zipfile.ZipFile] = {}

    def get_zip(path: str) -> zipfile.ZipFile:
        if path not in open_zips:
            open_zips[path] = zipfile.ZipFile(path, 'r')
        return open_zips[path]

    try:
        for idx, (zip_path, entry_name) in enumerate(tqdm(eml_entries, desc="Processing .eml files")):
            if idx >= MAX_EMAILS:
                break

            doc_id = f"{os.path.basename(zip_path)}::{entry_name}"
            if doc_id in seen_docs:
                continue
            seen_docs.add(doc_id)

            try:
                zf = get_zip(zip_path)
                raw_bytes = zf.read(entry_name)
            except Exception as e:
                logger.warning(f"Failed to read {doc_id}: {e}")
                continue

            msg = email.message_from_bytes(raw_bytes, policy=policy.default)
            meta = extract_email_metadata(msg)
            body_dict = extract_email_body(msg)

            clean_text = body_dict["plain"] or ""
            if not clean_text and body_dict["html"]:
                clean_text = extract_visible_text_from_html(body_dict["html"])

            if clean_text:
                doc_buffer.append({
                    "doc_id": doc_id,
                    "sender": meta["from"][:65500],
                    "timestamp": parse_epoch_time(meta["date"]),
                    "subject": (meta["subject"] or "No Subject")[:65500],
                    "text": clean_text
                })

            if len(doc_buffer) >= DOC_BUFFER_SIZE:
                logger.info(f"Buffer hit {len(doc_buffer)} docs. Executing Semantic Chunking & GPU Embedding...")
                process_and_insert_docs(doc_buffer, sent_model, dense_model, splade_ef, tokenizer, client)
                total_docs_processed += len(doc_buffer)
                doc_buffer.clear()

        if doc_buffer:
            logger.info(f"Flushing final {len(doc_buffer)} docs...")
            process_and_insert_docs(doc_buffer, sent_model, dense_model, splade_ef, tokenizer, client)
            total_docs_processed += len(doc_buffer)
            doc_buffer.clear()
    finally:
        for z in open_zips.values():
            z.close()

    logger.info(f"Ingestion Complete. Fully processed and chunked {total_docs_processed} distinct .eml file(s).")

if __name__ == "__main__":
    main()
