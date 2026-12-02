"""Optional local sentence embeddings for retrieval."""

import os
from functools import lru_cache
from pathlib import Path
from typing import Literal

SearchMode = Literal["bm25", "hybrid", "fused", "reranked"]
SEMANTIC_MODES = {"fused", "reranked"}


def configured_encoder():
    setting = os.getenv("MATERIALS_EMBEDDING_MODEL")
    if not setting or not Path(setting).is_dir():
        raise ValueError("向量检索需要将 MATERIALS_EMBEDDING_MODEL 指向本地模型目录")
    return load_encoder(Path(setting).resolve())


@lru_cache(maxsize=1)
def load_encoder(path: Path):
    try:
        from sentence_transformers import SentenceTransformer
    except ImportError as error:
        raise ValueError("向量检索需要在服务的 Python 环境安装 sentence-transformers") from error
    try:
        return SentenceTransformer(str(path), device="cpu", local_files_only=True, trust_remote_code=False,
                                   model_kwargs={"use_safetensors": True})
    except (OSError, ValueError) as error:
        raise ValueError("未能加载本地向量模型，请检查模型目录和 safetensors 权重") from error
