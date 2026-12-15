"""Embedding providers for the index step.

An embedder turns texts into L2-normalized float32 vectors, so a dot product is the cosine
similarity. OpenAI is what the index uses; Gemini (free tier) is there to compare against it
(`scripts/embedding_eval.py`). Another provider only has to follow `Embedder`.
"""
from __future__ import annotations

import os
import platform
from pathlib import Path
from typing import Any, Optional, Protocol, Sequence

import numpy as np

from podcast_skill.config import section

DEFAULT_MODEL = "text-embedding-3-large"   # text-embedding-3-small is cheaper, good for testing
DEFAULT_API_KEY_ENV = "OPENAI_API_KEY"


class Embedder(Protocol):
    model: str
    dimensions: Optional[int]   # None = the model's native size

    def embed(self, texts: Sequence[str]) -> np.ndarray:
        """Return an array of shape (len(texts), dim), rows L2-normalized."""
        ...


def normalize(vectors: np.ndarray) -> np.ndarray:
    vectors = np.asarray(vectors, dtype=np.float32)
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return vectors / norms


class OpenAIEmbedder:
    def __init__(
        self,
        model: str = DEFAULT_MODEL,
        dimensions: Optional[int] = None,
        api_key_env: str = DEFAULT_API_KEY_ENV,
        batch_size: int = 96,
        client: Any = None,
    ):
        self.model = model
        self.dimensions = dimensions
        self.batch_size = batch_size
        self._api_key_env = api_key_env
        self._client = client

    def _get_client(self):
        if self._client is None:
            api_key = os.environ.get(self._api_key_env)
            if not api_key:
                raise RuntimeError(
                    f"Environment variable {self._api_key_env} is not set. "
                    f"Export your OpenAI API key first: export {self._api_key_env}=sk-..."
                )
            from openai import OpenAI

            self._client = OpenAI(api_key=api_key, max_retries=5)
        return self._client

    def embed(self, texts: Sequence[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, 0), dtype=np.float32)
        client = self._get_client()
        kwargs: dict[str, Any] = {"model": self.model}
        if self.dimensions:
            kwargs["dimensions"] = self.dimensions
        vectors: list[list[float]] = []
        for start in range(0, len(texts), self.batch_size):
            response = client.embeddings.create(input=list(texts[start:start + self.batch_size]), **kwargs)
            vectors.extend(item.embedding for item in sorted(response.data, key=lambda item: item.index))
        return normalize(np.array(vectors, dtype=np.float32))


GEMINI_DEFAULT_MODEL = "gemini-embedding-2"
GEMINI_API_KEY_ENV = "GEMINI_API_KEY"
# gemini-embedding-2 takes the task as a text prefix (no task_type); see the Gemini embeddings docs.
GEMINI_PREFIX = {"query": "task: search result | query: {}", "document": "title: none | text: {}"}
GEMINI_TASK_TYPE = {"query": "RETRIEVAL_QUERY", "document": "RETRIEVAL_DOCUMENT"}   # gemini-embedding-001


class GeminiEmbedder:
    """Gemini embeddings through `google-genai` (free tier with an AI Studio key).

    Retrieval is asymmetric: build one embedder with role="query" for questions and one with
    role="document" for chunks. Each text is sent as its own `Content`, because plain strings in
    one request are merged into a single embedding by gemini-embedding-2.
    """

    def __init__(
        self,
        model: str = GEMINI_DEFAULT_MODEL,
        dimensions: Optional[int] = None,
        role: str = "document",
        api_key_env: str = GEMINI_API_KEY_ENV,
        batch_size: int = 100,
        client: Any = None,
    ):
        if role not in GEMINI_PREFIX:
            raise ValueError(f"role must be one of {sorted(GEMINI_PREFIX)}, not {role!r}")
        self.model = model
        self.dimensions = dimensions
        self.role = role
        self.batch_size = batch_size
        self._api_key_env = api_key_env
        self._client = client

    def _get_client(self):
        if self._client is None:
            api_key = os.environ.get(self._api_key_env)
            if not api_key:
                raise RuntimeError(
                    f"Environment variable {self._api_key_env} is not set. Get a free key at "
                    f"https://aistudio.google.com/apikey and put {self._api_key_env}=... in .env"
                )
            from google import genai

            self._client = genai.Client(api_key=api_key)
        return self._client

    def _uses_prefix(self) -> bool:
        return not self.model.startswith("gemini-embedding-001")

    def embed(self, texts: Sequence[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, 0), dtype=np.float32)
        from google.genai import types

        config: dict[str, Any] = {}
        if self.dimensions:
            config["output_dimensionality"] = self.dimensions
        if self._uses_prefix():
            texts = [GEMINI_PREFIX[self.role].format(text) for text in texts]
        else:
            config["task_type"] = GEMINI_TASK_TYPE[self.role]
        client = self._get_client()
        vectors: list[list[float]] = []
        for start in range(0, len(texts), self.batch_size):
            batch = texts[start:start + self.batch_size]
            response = client.models.embed_content(
                model=self.model,
                contents=[types.Content(parts=[types.Part.from_text(text=text)]) for text in batch],
                config=types.EmbedContentConfig(**config) if config else None,
            )
            if len(response.embeddings) != len(batch):
                raise RuntimeError(f"Gemini returned {len(response.embeddings)} embeddings for {len(batch)} texts")
            vectors.extend(item.values for item in response.embeddings)
        return normalize(np.array(vectors, dtype=np.float32))


# Prefixes the model was trained with; models not listed get none (e.g. BAAI/bge-m3).
LOCAL_PREFIX = {
    "intfloat/multilingual-e5": {"query": "query: ", "document": "passage: "},
    "google/embeddinggemma": {"query": "task: search result | query: ", "document": "title: none | text: "},
}
_LOCAL_MODELS: dict[tuple, Any] = {}


QUANTIZATIONS = ("onnx-int8", "torch-int8")


def onnx_int8_config() -> str:
    """onnxruntime dynamic-quantization preset for this CPU: arm64 (Apple, Graviton) or avx2 (any x86 server)."""
    return "arm64" if platform.machine().lower() in ("arm64", "aarch64") else "avx2"


def _load_local(model: str, quantize: Optional[str], device: Optional[str]) -> Any:
    from sentence_transformers import SentenceTransformer

    if quantize is None:
        return SentenceTransformer(model, device=device)
    if quantize == "torch-int8":
        # int8 weights for every Linear layer, computed on the CPU (PyTorch dynamic quantization)
        import torch

        if platform.machine().lower() in ("arm64", "aarch64"):
            torch.backends.quantized.engine = "qnnpack"
        st = SentenceTransformer(model, device="cpu")
        return torch.ao.quantization.quantize_dynamic(st, {torch.nn.Linear}, dtype=torch.qint8)
    if quantize == "onnx-int8":
        # Export to ONNX once, quantize the weights to int8, keep it under ~/.cache/podcast_agent/onnx.
        from sentence_transformers import export_dynamic_quantized_onnx_model

        preset = onnx_int8_config()
        root = Path(os.environ.get("PODCAST_ONNX_DIR") or Path.home() / ".cache" / "podcast_agent" / "onnx")
        folder = root / model.replace("/", "__")
        file_name = f"onnx/model_qint8_{preset}.onnx"
        if not (folder / file_name).exists():
            exported = SentenceTransformer(model, backend="onnx", device="cpu",
                                           model_kwargs={"provider": "CPUExecutionProvider"})
            exported.save(str(folder))
            export_dynamic_quantized_onnx_model(exported, preset, str(folder))
        # Plain CPU provider: on a Mac onnxruntime would pick CoreML, which kept growing in memory
        # (28 GB after 2,000 chunks) and ran slower than the CPU for this model.
        return SentenceTransformer(str(folder), backend="onnx", device="cpu",
                                   model_kwargs={"file_name": file_name, "provider": "CPUExecutionProvider"})
    raise ValueError(f"quantize must be one of {QUANTIZATIONS} or None, not {quantize!r}")


class LocalEmbedder:
    """Open model run on this machine with sentence-transformers (`pip install sentence-transformers`).

    Weights are downloaded from Hugging Face on first use. The loaded model is shared by the query
    and document embedders with the same name, quantization and device.
    `quantize`: None (float32), "onnx-int8" (onnxruntime, needs `sentence-transformers[onnx]`) or
    "torch-int8" (PyTorch dynamic quantization); both int8 variants run on the CPU.
    """

    def __init__(self, model: str, role: str = "document", dimensions: Optional[int] = None,
                 batch_size: int = 32, model_obj: Any = None, quantize: Optional[str] = None,
                 device: Optional[str] = None):
        if role not in ("query", "document"):
            raise ValueError(f"role must be 'query' or 'document', not {role!r}")
        if quantize is not None and quantize not in QUANTIZATIONS:
            raise ValueError(f"quantize must be one of {QUANTIZATIONS} or None, not {quantize!r}")
        self.model = model
        self.role = role
        self.dimensions = dimensions
        self.batch_size = batch_size
        self.quantize = quantize
        self.device = device
        self._key = (model, quantize, device)
        if model_obj is not None:
            _LOCAL_MODELS[self._key] = model_obj
        prefixes = next((v for k, v in LOCAL_PREFIX.items() if model.startswith(k)), {})
        self.prefix = prefixes.get(role, "")

    def _get_model(self):
        if self._key not in _LOCAL_MODELS:
            _LOCAL_MODELS[self._key] = _load_local(self.model, self.quantize, self.device)
        return _LOCAL_MODELS[self._key]

    def embed(self, texts: Sequence[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, 0), dtype=np.float32)
        vectors = self._get_model().encode([self.prefix + t for t in texts], batch_size=self.batch_size,
                                           convert_to_numpy=True, normalize_embeddings=False)
        vectors = np.asarray(vectors, dtype=np.float32)
        if self.dimensions:
            vectors = vectors[:, :self.dimensions]
        return normalize(vectors)


def build_embedder(config: dict[str, Any], model: Optional[str] = None) -> Embedder:
    cfg = section(config, "index")
    return OpenAIEmbedder(
        model=model or cfg.get("embedding_model") or DEFAULT_MODEL,
        dimensions=cfg.get("dimensions") or None,
        api_key_env=cfg.get("api_key_env") or DEFAULT_API_KEY_ENV,
        batch_size=int(cfg.get("batch_size") or 96),
    )
