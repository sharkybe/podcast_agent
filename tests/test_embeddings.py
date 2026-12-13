from types import SimpleNamespace

import numpy as np
import pytest

from podcast_skill.embeddings import GeminiEmbedder


class FakeModels:
    def __init__(self):
        self.calls = []

    def embed_content(self, model, contents, config=None):
        texts = [c.parts[0].text for c in contents]
        self.calls.append({"model": model, "texts": texts, "config": config})
        return SimpleNamespace(embeddings=[SimpleNamespace(values=[float(len(t)), 1.0, 0.0]) for t in texts])


def fake_client():
    return SimpleNamespace(models=FakeModels())


def test_gemini_embeds_each_text_separately_with_the_role_prefix():
    client = fake_client()
    embedder = GeminiEmbedder(role="query", batch_size=2, client=client)
    vectors = embedder.embed(["a", "bb", "ccc"])
    assert vectors.shape == (3, 3)
    assert np.allclose(np.linalg.norm(vectors, axis=1), 1.0)
    calls = client.models.calls
    assert [len(c["texts"]) for c in calls] == [2, 1]
    assert calls[0]["texts"][0] == "task: search result | query: a"
    assert calls[0]["config"] is None


def test_gemini_documents_and_dimensions():
    client = fake_client()
    GeminiEmbedder(role="document", dimensions=768, client=client).embed(["x"])
    call = client.models.calls[0]
    assert call["texts"] == ["title: none | text: x"]
    assert call["config"].output_dimensionality == 768


def test_gemini_embedding_001_uses_task_type():
    client = fake_client()
    GeminiEmbedder(model="gemini-embedding-001", role="query", client=client).embed(["x"])
    call = client.models.calls[0]
    assert call["texts"] == ["x"]
    assert call["config"].task_type == "RETRIEVAL_QUERY"


def test_gemini_rejects_unknown_role():
    with pytest.raises(ValueError):
        GeminiEmbedder(role="passage")
