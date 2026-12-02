"""Incremental indexing for the sources belonging to one project."""

import json
import os
from dataclasses import asdict
from datetime import datetime, timezone
from hashlib import sha256
from pathlib import Path
from threading import Lock

from pypdf import __version__ as pdf_version
from pypdf.errors import PdfReadError

from .retrieval import CHUNKS, INDEX, MAX_PDF_BYTES, SOURCE_TYPES, Chunk, KnowledgeIndex, source_chunks

PARSER_VERSION = f"4/pypdf-{pdf_version}"


class KnowledgeLibrary:
    def __init__(self, data_dir: Path, *, persist: bool = True, allow_external: bool = True):
        configured = os.getenv("MATERIALS_KNOWLEDGE_DIR") if allow_external else None
        self.folder = Path(configured).resolve() if configured else data_dir.resolve() / "knowledge"
        if configured and not self.folder.is_dir():
            raise ValueError("MATERIALS_KNOWLEDGE_DIR must be a directory")
        if not configured and self.folder.resolve() != self.folder:
            raise ValueError("项目资料目录不能指向项目外")
        self.cache = data_dir / "knowledge-index.json"
        self.persist = persist
        self.lock = Lock()
        self.index = INDEX
        self.files = {}
        self.excluded = set()
        if self.cache.exists():
            saved = json.loads(self.cache.read_text(encoding="utf-8"))
            self.excluded = set(saved["excluded"])
            if saved["parser_version"] == PARSER_VERSION:
                self.files = saved["files"]
        self.progress = {}
        self.rebuild()

    def search(self, query: str, material: str | None = None, *,
               mode: str = "hybrid", limit: int = 3, filters: dict | None = None):
        return self.index.search(query, material, mode=mode, limit=limit, filters=filters)

    def pdf(self, version: str) -> bytes | None:
        return self.index.pdf(version)

    def evidence_fields(self, evidence_id: str) -> dict | None:
        return self.index.evidence_fields(evidence_id)

    def status(self) -> dict:
        return {
            "parser_version": PARSER_VERSION,
            "progress": self.progress,
            "documents": [{**{key: entry[key] for key in ("name", "sha256", "date")},
                           "id": document, "chunks": len(entry["chunks"])}
                          for document, entry in self.files.items()],
        }

    def rebuild(self) -> dict:
        with self.lock:
            return self._rebuild(self.excluded)

    def remove(self, document: str) -> dict | None:
        with self.lock:
            if document not in self.files:
                return None
            return self._rebuild(self.excluded | {document})

    def _rebuild(self, excluded: set[str]) -> dict:
        paths = sorted(path for path in self.folder.iterdir()
                       if path.suffix.casefold() in SOURCE_TYPES and not path.is_symlink() and path.is_file()
                       ) if self.folder.is_dir() else []
        self.progress = {"state": "indexing", "total": len(paths), "processed": 0, "parsed": 0, "reused": 0}
        files, chunks, pdfs = {}, {}, {}
        try:
            if len(paths) > 40:
                raise ValueError("一次最多导入 40 个资料文件")
            for path in paths:
                self.progress = {**self.progress, "file": path.name}
                self._index_file(path, excluded, files, chunks, pdfs)
                self.progress = {**self.progress, "processed": self.progress["processed"] + 1}
            index = KnowledgeIndex([*CHUNKS, *chunks.values()], pdfs=pdfs) if files else INDEX
            if self.persist and (files or excluded or self.cache.exists()):
                content = json.dumps({"parser_version": PARSER_VERSION, "excluded": sorted(excluded), "files": files},
                                     ensure_ascii=False).encode()
                if not self.cache.exists() or content != self.cache.read_bytes():
                    pending = self.cache.with_suffix(".tmp")
                    pending.write_bytes(content)
                    os.replace(pending, self.cache)
        except (OSError, PdfReadError, ValueError) as error:
            self.progress = {**self.progress, "state": "failed", "error": str(error)}
            raise ValueError("资料索引更新失败，请检查导入进度") from error
        self.index, self.files, self.excluded = index, files, excluded
        self.progress = {key: value for key, value in self.progress.items() if key != "file"}
        self.progress = {**self.progress, "state": "complete"}
        return self.status()

    def _index_file(self, path: Path, excluded: set[str], files: dict, chunks: dict, pdfs: dict):
        if path.is_symlink() or path.resolve().parent != self.folder:
            raise ValueError("资料附件不能指向项目目录之外")
        suffix = path.suffix.casefold()
        ceiling = MAX_PDF_BYTES if suffix == ".pdf" else 256_000
        with path.open("rb") as stream:
            data = stream.read(ceiling + 1)
        if len(data) > ceiling:
            raise ValueError(f"资料文件超过大小上限：{path.name}")
        digest = sha256(data).hexdigest()
        document = sha256(f"{suffix}:{digest}".encode()).hexdigest()
        if document in excluded or document in files:
            return
        date = datetime.fromtimestamp(path.stat().st_mtime, timezone.utc).date().isoformat()
        old = self.files.get(document)
        if old and old["name"] == path.name and old["date"] == date:
            records = [Chunk(**chunk) for chunk in old["chunks"]]
            self.progress = {**self.progress, "reused": self.progress["reused"] + 1}
        else:
            records = source_chunks(path, data, digest, date)
            self.progress = {**self.progress, "parsed": self.progress["parsed"] + 1}
        files[document] = {"name": path.name, "sha256": digest, "date": date, "chunks": [asdict(chunk) for chunk in records]}
        if suffix == ".pdf":
            pdfs[digest] = path
        for record in records:
            chunks.setdefault(record.id, record)
        if len(chunks) > 2500:
            raise ValueError("项目资料合计最多 2500 个证据片段")
