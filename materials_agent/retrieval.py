"""Small bilingual sparse index for the local, curated knowledge base."""

import csv
import json
import math
import re
from collections import Counter
from dataclasses import asdict, dataclass, replace
from functools import cached_property
from hashlib import sha256
from io import BytesIO, StringIO
from pathlib import Path
from urllib.parse import quote, urlsplit

from pypdf import PdfReader

from .catalog import REFERENCES
from .evidence_quantities import DECIMAL_TEXT, extract_quantity
from .material_metadata import PROPERTY_NAMES, MaterialFilters, matches_material, material_metadata
from .semantic_search import SEMANTIC_MODES, configured_encoder


@dataclass(frozen=True)
class Chunk:
    id: str
    material: str | None
    title: str
    text: str
    url: str | None
    phrases: tuple[str, ...]
    page: int | None = None
    source_kind: str | None = None
    source_date: str | None = None
    source_version: str | None = None
    doi: str | None = None
    material_fields: dict | None = None


CHUNKS = (
    *(Chunk(
        f"{reference.material}-identity", reference.material, reference.title,
        reference.summary, reference.url,
        ("资料", "是什么", "元素", "化学符号", "atomic symbol", "element", "information"),
    ) for reference in REFERENCES),
    Chunk("silicon-structure", "silicon", "硅 · 晶体结构资料", (
        "常温常压下晶体硅通常采用金刚石立方结构。晶体结构描述的是原子在空间中的周期排列。"
    ), "https://www.webelements.com/silicon/crystal_structure.html",
        ("晶体结构", "金刚石", "diamond cubic", "crystal structure")),
    Chunk("aluminum-structure", "aluminum", "铝 · 晶体结构资料", (
        "常温常压下晶体铝为面心立方结构，常用缩写为 FCC。"
    ), "https://www.webelements.com/aluminium/crystal_structure.html",
        ("晶体结构", "面心立方", "fcc", "crystal structure")),
    Chunk("iron-structure", "iron", "铁 · 晶体结构资料", (
        "常温常压下的 α 铁为体心立方结构，常用缩写为 BCC。铁的晶体结构随温度和相而变化。"
    ), "https://www.webelements.com/iron/crystal_structure.html",
        ("晶体结构", "体心立方", "bcc", "crystal structure")),
    Chunk("guide-energy", None, "工作台 · 能量计算", (
        "模拟后端的评分没有能量单位，仅用于验证调度。结构实验室的 ASE / EMT 单点能量以 eV 表示，"
        "结果依赖输入结构和经验势。"
    ), None, ("能量单位", "能量计算", "能量评分", "energy score", "energy unit")),
    Chunk("guide-relaxation", None, "工作台 · 几何优化", (
        "几何优化（弛豫）迭代更新原子位置，直到最大受力满足收敛阈值或达到步数上限。"
        "结构实验室用 ASE BFGS 优化固定晶胞内的坐标，并导出计算前后的结构。"
    ), "https://ase.gitlab.io/ase/ase/optimize.html",
        ("几何优化", "弛豫", "原子位置", "力收敛", "force convergence", "relaxation")),
    Chunk("guide-retry", None, "工作台 · 任务重试", (
        "计算工具超时后最多重试一次。持续超时的任务进入失败状态。"
        "客户端可以用相同的幂等键重发同一请求并查询原任务。"
    ), None, ("工具超时", "超时之后", "任务重试", "幂等", "timeout", "retry", "idempotency")),
    Chunk("guide-recovery", None, "工作台 · 恢复与检查点", (
        "工作流在缺参数和等待审批时把状态存到检查点。后台 Worker 用租约领取任务，"
        "租约过期后的旧 Worker 结果会被拒绝。"
    ), None, ("检查点", "断线续跑", "进程重启", "租约", "checkpoint", "lease", "restart")),
)


def tokens(text: str) -> list[str]:
    words = re.findall(r"[a-z0-9]+|[\u3400-\u9fff]+", text.casefold())
    return [
        token for word in words
        for token in (
            [word] if word.isascii() or len(word) == 1
            else [word[index:index + 2] for index in range(len(word) - 1)]
        )
    ]


def grams(text: str) -> Counter:
    cleaned = " ".join(re.findall(r"[a-z0-9\u3400-\u9fff]+", text.casefold()))
    return Counter(cleaned[i:i + size] for size in (2, 3) for i in range(len(cleaned) - size + 1))


def cosine(query: Counter, document: Counter) -> float:
    dot = sum(count * document.get(term, 0) for term, count in query.items())
    norm = math.sqrt(sum(n * n for n in query.values()) * sum(n * n for n in document.values()))
    return dot / norm if norm else 0


class KnowledgeIndex:
    def __init__(self, chunks=CHUNKS, *, pdfs: dict[str, Path] | None = None):
        self.chunks = tuple(chunks)
        self.pdfs = pdfs or {}
        texts = []
        for chunk in self.chunks:
            fields = chunk.material_fields or {}
            property_labels = PROPERTY_NAMES.get(fields.get("property"), "")
            method = "实验 experiment" if fields.get("method") == "experiment" else fields.get("method", "")
            texts.append(" ".join([chunk.title, chunk.text, property_labels, method, *fields.get("elements", ())]))
        self.index_texts = texts
        self.lexical = [Counter(tokens(text)) for text in texts]
        self.character = [grams(text) for text in texts]
        self.lengths = [sum(document.values()) for document in self.lexical]
        self.avg_length = sum(self.lengths) / max(1, len(self.chunks))
        self.df = Counter(term for document in self.lexical for term in document)

    def evidence_fields(self, evidence_id: str) -> dict | None:
        return next((chunk.material_fields or {} for chunk in self.chunks if chunk.id == evidence_id), None)

    @cached_property
    def encoder(self):
        return configured_encoder()

    @cached_property
    def vectors(self):
        return self.encoder.encode(self.index_texts, normalize_embeddings=True, show_progress_bar=False)

    def rerank(self, query_vector, hits, limit):
        candidates = hits[:max(limit, 12)]
        sentences = [
            [text.strip() for text in re.split(r"(?<=[。！？])\s*|(?<=[.!?])\s+", hit["text"]) if text.strip()][:6]
            for hit in candidates
        ]
        vectors = self.encoder.encode([text for group in sentences for text in group],
                                      normalize_embeddings=True, show_progress_bar=False)
        start = 0
        for hit, group in zip(candidates, sentences):
            score = max(vectors[start:start + len(group)] @ query_vector, default=0.0)
            start += len(group)
            hit["rerank_score"] = round(hit["score"] + 0.05 * float(score), 5)
        return sorted(candidates, key=lambda hit: (-hit["rerank_score"], hit["id"]))

    def bm25(self, query: set[str], index: int) -> float:
        document = self.lexical[index]
        length_penalty = 1.5 * (0.25 + 0.75 * self.lengths[index] / self.avg_length)
        return sum(
            math.log1p((len(self.chunks) - self.df[term] + 0.5) / (self.df[term] + 0.5))
            * document[term] * 2.5 / (document[term] + length_penalty)
            for term in query if term in document
        )

    def search(self, query: str, material: str | None = None,
               *, mode: str = "hybrid", limit: int = 3, filters: dict | None = None) -> list[dict]:
        lexical_query, character_query = set(tokens(query)), grams(query)
        candidates = [
            i for i, chunk in enumerate(self.chunks)
            if (material is None or chunk.material in (None, material))
            and (not filters or matches_material(chunk.material_fields or {}, filters))
        ]
        lexical = {i: self.bm25(lexical_query, i) for i in candidates}
        character = {i: cosine(character_query, self.character[i]) for i in candidates}

        def ranks(scores):
            return {
                index: rank for rank, (index, _) in enumerate(
                    sorted((item for item in scores.items() if item[1] > 0),
                           key=lambda item: (-item[1], self.chunks[item[0]].id)), 1)
            }

        lexical_rank, character_rank = ranks(lexical), ranks(character)
        vector_rank = {}
        query_vector = None
        if mode in SEMANTIC_MODES and candidates:
            query_vector = self.encoder.encode(query, normalize_embeddings=True, show_progress_bar=False)
            similarity = self.vectors[candidates] @ query_vector
            vector_rank = ranks({i: float(score) for i, score in zip(candidates, similarity) if score >= 0.45})
        normalized = query.casefold()
        hits = []
        for i in candidates:
            chunk = self.chunks[i]
            matched = [phrase for phrase in chunk.phrases if phrase in normalized]
            if chunk.id.endswith("-identity") and material is None:
                matched = []
            if mode == "bm25":
                score = lexical[i]
            else:
                score = sum(1 / (10 + ranking[i])
                            for ranking in (lexical_rank, character_rank) if i in ranking)
                score += 0.25 * len(matched)
                if i in vector_rank:
                    score += 0.8 / (10 + vector_rank[i])
            if score <= 0 or (
                mode != "bm25" and not matched and lexical[i] == 0 and character[i] < 0.18 and i not in vector_rank
            ):
                continue
            hit = {key: value for key, value in asdict(chunk).items() if key != "phrases"}
            for key in ("page", "source_kind", "source_date", "source_version", "doi", "material_fields"):
                if hit[key] is None:
                    del hit[key]
            hit.update({"score": round(score, 5), "matched_phrases": matched})
            hits.append(hit)
        hits.sort(key=lambda hit: (-hit["score"], hit["id"]))
        if mode == "reranked" and hits:
            hits = self.rerank(query_vector, hits, limit)
        return hits[:limit]

    def pdf(self, version: str) -> bytes | None:
        path = self.pdfs.get(version)
        if path is None or path.is_symlink():
            return None
        try:
            with path.open("rb") as stream:
                data = stream.read(MAX_PDF_BYTES + 1)
        except OSError:
            return None
        return data if len(data) <= MAX_PDF_BYTES and sha256(data).hexdigest() == version else None


INDEX = KnowledgeIndex()


def markdown_chunks(path: Path, *, size: int = 450, overlap: int = 60) -> list[Chunk]:
    return _markdown_chunks(path, path.read_text(encoding="utf-8"), size, overlap)


def _markdown_chunks(path: Path, text: str, size: int = 450, overlap: int = 60) -> list[Chunk]:
    sections = re.split(r"(?m)^#{1,6}\s+(.+?)\s*$", text)
    named = [(path.stem, sections[0]), *zip(sections[1::2], sections[2::2])]
    chunks = []
    for heading, body in named:
        body = " ".join(body.split())
        if not body:
            continue
        for start in range(0, len(body), size - overlap):
            chunks.append(Chunk(
                f"md:{path.name}:{len(chunks) + 1}", None,
                f"{path.stem} · {heading}", body[start:start + size], None, (),
            ))
            if start + size >= len(body):
                break
    return chunks


MAX_PDF_BYTES = 12 * 1024 * 1024
SOURCE_TYPES = {".md", ".txt", ".pdf", ".json", ".csv"}


def source_passages(text: str, title: str, version: str, kind: str, date: str,
                    *, url: str | None = None, page: int | None = None, doi: str | None = None,
                    fields: dict | None = None) -> list[Chunk]:
    body = " ".join(text.split())
    chunks = []
    for offset in range(0, len(body), 390):
        excerpt = body[offset:offset + 450]
        if offset and len(excerpt) <= 60:
            break
        chunks.append(Chunk(f"{kind}:{version}:{page or 0}:{offset}", None, title, excerpt, url, (),
                            page=page, source_kind=kind, source_date=date, source_version=version, doi=doi,
                            material_fields=reported_fields(title, excerpt, fields)))
    return chunks


def reported_fields(title: str, text: str, fields: dict | None = None) -> dict | None:
    metadata = material_metadata(title + " " + text, fields)
    if metadata.get("property") and not metadata.get("value"):
        value = extract_quantity(text, metadata.get("unit"))
        if value is not None:
            metadata["value"] = value
    return metadata or None


def pdf_chunks(data: bytes, name: str, version: str, date: str) -> list[Chunk]:
    reader = PdfReader(BytesIO(data))
    if reader.is_encrypted or len(reader.pages) > 200:
        raise ValueError("PDF 必须未加密且最多 200 页")
    title = (reader.metadata.title if reader.metadata else None) or name
    chunks = []
    for number, page in enumerate(reader.pages, start=1):
        contents = page.get_contents()
        if contents and len(contents.get_data()) > 2_000_000:
            raise ValueError("PDF 单页内容流超过 2 MB")
        url = f"/api/knowledge/pdfs/{version}#page={number}"
        text = page.extract_text()
        if len(text) > 20_000 or len(chunks) > 1000:
            raise ValueError("PDF 提取的正文超过索引上限")
        chunks.extend(source_passages(text, f"{title} · 第 {number} 页", version, "pdf", date,
                                      url=url, page=number))
    return chunks


def metadata_chunks(text: str, suffix: str, date: str) -> list[Chunk]:
    rows = list(csv.DictReader(StringIO(text))) if suffix == ".csv" else json.loads(text)
    if not isinstance(rows, list) or len(rows) > 500:
        raise ValueError("资料条目必须是最多 500 条的列表")
    chunks = []
    for row in rows:
        if not isinstance(row, dict) or not isinstance(row.get("title"), str) or not row["title"].strip():
            raise ValueError("资料条目需要 title")
        title = row["title"].strip()
        doi = str(row.get("DOI") or row.get("doi") or "").strip()
        if doi and not re.fullmatch(r"10\.\d{4,9}/[^\s]+", doi):
            raise ValueError("无法识别 DOI")
        url = row.get("URL") or row.get("url")
        if url:
            if not isinstance(url, str) or urlsplit(url).scheme not in {"http", "https"} or not urlsplit(url).netloc:
                raise ValueError("资料链接需要有效的 HTTP(S) URL")
        url = "https://doi.org/" + quote(doi, safe="/") if doi else url
        kind = "dataset" if suffix == ".csv" or row.get("type") == "dataset" else "zotero"
        labels = [row.get(field) for field in ("formula", "abstract", "description", "container-title", "version")]
        body = " · ".join([title, *(label for label in labels if isinstance(label, str) and label)])
        fields = MaterialFilters.model_validate({
            key: row[key] for key in MaterialFilters.model_fields if row.get(key) not in (None, "")
        }).model_dump(exclude_none=True)
        if "temperature_k" in fields:
            body += " · " + str(fields["temperature_k"]).removesuffix(".0") + " K"
        if row.get("value") not in (None, ""):
            value = str(row["value"]).strip()
            if not fields.get("unit") or not fields.get("property") or not re.fullmatch(DECIMAL_TEXT, value):
                raise ValueError("数值资料需要有效的 value、unit 和 property")
            fields["value"] = value
            body += " · " + value + " " + fields["unit"]
        if row.get("reference_state"):
            reference = str(row["reference_state"]).strip()
            if not reference or len(reference) > 160:
                raise ValueError("参考态需要 1–160 个字符")
            fields["reference_state"] = reference
        version = sha256(json.dumps([kind, url, body, fields], ensure_ascii=False, sort_keys=True).encode()).hexdigest()
        issued = row.get("issued")
        parts = issued.get("date-parts") if isinstance(issued, dict) else None
        if isinstance(parts, list) and parts and isinstance(parts[0], list) and all(type(x) is int for x in parts[0]):
            date_value = "-".join(str(x).zfill(2) for x in parts[0])
        else:
            date_value = str(row.get("date") or date)
        chunks.extend(source_passages(body, title, version, kind, date_value, url=url, doi=doi or None, fields=fields))
    return chunks


def source_chunks(path: Path, data: bytes, version: str, date: str) -> list[Chunk]:
    suffix = path.suffix.casefold()
    if suffix == ".pdf":
        return pdf_chunks(data, path.stem, version, date)
    text = data.decode("utf-8-sig")
    if suffix == ".md":
        return [replace(chunk, source_kind="markdown", source_date=date, source_version=version,
                        material_fields=reported_fields(chunk.title, chunk.text))
                for chunk in _markdown_chunks(path, text)]
    if suffix == ".txt":
        return source_passages(text, path.stem, version, "note", date)
    return metadata_chunks(text, suffix, date)
