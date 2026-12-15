import numpy as np
import pytest

from podcast_skill import episodes_csv as csvstore
from podcast_skill.embeddings import CloudflareAPIError, CloudflareEmbedder, build_embedder, normalize
from podcast_skill.index import format_hits, index_show, search_episodes
from podcast_skill.paths import ShowPaths

TOPICS = ["food", "sleep", "school"]


class FakeEmbedder:
    """Embeds a text as the count of topic keywords it contains (one axis per topic)."""

    def __init__(self, model="fake-model", dimensions=None):
        self.model = model
        self.dimensions = dimensions
        self.calls = 0

    def embed(self, texts):
        self.calls += len(texts)
        vectors = np.array([[text.count(topic) for topic in TOPICS] for text in texts], dtype=np.float32)
        vectors += 0.01  # no all-zero vectors
        return normalize(vectors)


def words(text):
    return len(text.split())


EPISODES = {
    1: "[0:00] food food food\n[0:30] food dinner\n[1:00] sleep",
    2: "[0:00] sleep sleep sleep\n[0:30] night sleep",
    3: "[0:00] school school\n[0:30] school bus",
}


@pytest.fixture
def show(config, tmp_path):
    config["index"] = {"chunk_tokens": 4, "overlap_tokens": 0}
    paths = ShowPaths(config, "demo")
    paths.transcripts_dir.mkdir(parents=True)
    episodes = []
    for episode_id, text in EPISODES.items():
        paths.transcript_file(episode_id).write_text(text, encoding="utf-8")
        episodes.append(csvstore.Episode(
            id=episode_id, title=f"Episode {episode_id}", pub_date=f"2020-01-0{episode_id}",
            status=csvstore.DONE, transcript_path=f"transcripts/{episode_id:03d}.txt",
        ))
    csvstore.write_episodes(paths.episodes_csv, episodes)
    return paths


def run_index(config, paths, embedder, **kwargs):
    return index_show(config, paths, embedder=embedder, count_tokens=words, **kwargs)


def test_index_then_search_ranks_episodes_by_topic(config, show):
    embedder = FakeEmbedder()
    counts = run_index(config, show, embedder)
    assert counts["indexed"] == 3 and counts["chunks"] > 0

    results = search_episodes(config, show, "sleep", top_chunks=4, embedder=embedder)
    assert results[0].episode_id == 2
    assert results[0].title == "Episode 2"
    assert results[0].pub_date == "2020-01-02"
    assert [p.t_start for p in results[0].passages] == sorted(p.t_start for p in results[0].passages)


def test_search_can_be_limited_to_episodes(config, show):
    embedder = FakeEmbedder()
    run_index(config, show, embedder)
    results = search_episodes(config, show, "food", top_chunks=10, episode_ids=[2, 3], embedder=embedder)
    assert {r.episode_id for r in results} <= {2, 3}


def test_min_score_drops_weak_passages(config, show):
    embedder = FakeEmbedder()
    run_index(config, show, embedder)
    results = search_episodes(config, show, "school", top_chunks=10, min_score=0.9, embedder=embedder)
    assert [r.episode_id for r in results] == [3]


def test_second_run_embeds_nothing(config, show):
    embedder = FakeEmbedder()
    run_index(config, show, embedder)
    calls = embedder.calls
    counts = run_index(config, show, embedder)
    assert counts["indexed"] == 0 and counts["unchanged"] == 3
    assert embedder.calls == calls


def test_changed_transcript_is_reindexed_alone(config, show):
    embedder = FakeEmbedder()
    run_index(config, show, embedder)
    show.transcript_file(2).write_text("[0:00] sleep again", encoding="utf-8")
    counts = run_index(config, show, embedder)
    assert counts["indexed"] == 1 and counts["unchanged"] == 2
    results = search_episodes(config, show, "sleep", top_chunks=50, episode_ids=[2], embedder=embedder)
    assert [p.text for p in results[0].passages] == ["sleep again"]


def test_changed_chunk_settings_reindex_everything(config, show):
    embedder = FakeEmbedder()
    run_index(config, show, embedder)
    config["index"]["chunk_tokens"] = 6
    assert run_index(config, show, embedder)["indexed"] == 3


def test_episode_no_longer_done_is_removed(config, show):
    embedder = FakeEmbedder()
    run_index(config, show, embedder)
    episodes = csvstore.read_episodes(show.episodes_csv)
    episodes[0].status = csvstore.UNAVAILABLE
    csvstore.write_episodes(show.episodes_csv, episodes)
    assert run_index(config, show, embedder)["removed"] == 1
    results = search_episodes(config, show, "food", top_chunks=50, embedder=embedder)
    assert 1 not in {r.episode_id for r in results}


def test_each_model_gets_its_own_index_file(config, show):
    large, small = FakeEmbedder("big"), FakeEmbedder("small")
    run_index(config, show, large)
    assert not show.index_file("small").exists()
    run_index(config, show, small)
    assert show.index_file("big").exists() and show.index_file("small").exists()
    assert show.index_file("big", 1024).name == "big-1024d.db"


def test_rebuild_embeds_everything_again(config, show):
    embedder = FakeEmbedder()
    run_index(config, show, embedder)
    assert run_index(config, show, embedder, rebuild=True)["indexed"] == 3


def test_search_before_indexing_explains_what_to_do(config, show):
    with pytest.raises(FileNotFoundError, match="run the index step"):
        search_episodes(config, show, "food", embedder=FakeEmbedder())


def test_empty_query_rejected(config, show):
    with pytest.raises(ValueError):
        search_episodes(config, show, "  ", embedder=FakeEmbedder())


def test_format_hits(config, show):
    embedder = FakeEmbedder()
    run_index(config, show, embedder)
    text = format_hits(search_episodes(config, show, "sleep", top_chunks=3, embedder=embedder))
    assert "#2 Episode 2" in text and "[0:00]" in text
    assert format_hits([]) == "No matching passages."


class _FakeCloudflare:
    """Stands in for the HTTP POST to Workers AI; can fail the first calls with an HTTP status."""

    def __init__(self, fail_with=()):
        self.requests = []
        self.fail_with = list(fail_with)

    def __call__(self, url, headers, payload):
        self.requests.append((url, headers, payload))
        if self.fail_with:
            raise CloudflareAPIError(self.fail_with.pop(0), "busy")
        data = [[float(len(t)), 1.0] for t in payload["text"]]
        return {"success": True, "result": {"shape": [len(data), 2], "data": data}}


@pytest.fixture
def cloudflare_env(monkeypatch):
    monkeypatch.setenv("CLOUDFLARE_ACCOUNT_ID", "acct")
    monkeypatch.setenv("CLOUDFLARE_API_TOKEN", "tok")


def test_cloudflare_embedder_batches_and_normalizes(cloudflare_env):
    post = _FakeCloudflare()
    embedder = CloudflareEmbedder(batch_size=2, post=post)
    vectors = embedder.embed(["a", "bbb", "cc"])
    assert [len(r[2]["text"]) for r in post.requests] == [2, 1]
    url, headers, _ = post.requests[0]
    assert url == "https://api.cloudflare.com/client/v4/accounts/acct/ai/run/@cf/baai/bge-m3"
    assert headers["Authorization"] == "Bearer tok"
    assert vectors.shape == (3, 2)
    assert np.allclose(np.linalg.norm(vectors, axis=1), 1.0)
    assert vectors[1][0] > vectors[0][0]  # "bbb" (3) kept its place after "a" (1)


def test_cloudflare_embedder_retries_rate_limits_only(cloudflare_env):
    sleeps = []
    post = _FakeCloudflare(fail_with=[429, 503])
    vectors = CloudflareEmbedder(post=post, sleep=sleeps.append).embed(["x"])
    assert vectors.shape == (1, 2) and len(post.requests) == 3 and len(sleeps) == 2
    with pytest.raises(CloudflareAPIError, match="401"):
        CloudflareEmbedder(post=_FakeCloudflare(fail_with=[401]), sleep=sleeps.append).embed(["x"])


def test_cloudflare_embedder_retries_connection_resets(cloudflare_env):
    calls = []

    def post(url, headers, payload):
        calls.append(payload)
        if len(calls) == 1:
            raise ConnectionResetError(54, "Connection reset by peer")
        return {"success": True, "result": {"data": [[1.0, 0.0]]}}

    vectors = CloudflareEmbedder(post=post, sleep=lambda s: None).embed(["x"])
    assert vectors.shape == (1, 2) and len(calls) == 2


def test_cloudflare_embedder_rejects_wrong_count(cloudflare_env):
    def post(url, headers, payload):
        return {"success": True, "result": {"data": [[1.0, 0.0]]}}

    with pytest.raises(RuntimeError, match="1 embeddings for 2 texts"):
        CloudflareEmbedder(post=post).embed(["a", "b"])


def test_cloudflare_embedder_requires_credentials(monkeypatch):
    monkeypatch.delenv("CLOUDFLARE_ACCOUNT_ID", raising=False)
    monkeypatch.setenv("CLOUDFLARE_API_TOKEN", "tok")
    with pytest.raises(RuntimeError, match="CLOUDFLARE_ACCOUNT_ID"):
        CloudflareEmbedder(post=_FakeCloudflare()).embed(["x"])


def test_build_embedder_reads_config():
    embedder = build_embedder({"index": {"embedding_model": "@cf/baai/bge-m3", "batch_size": 8}})
    assert isinstance(embedder, CloudflareEmbedder)
    assert embedder.model == "@cf/baai/bge-m3" and embedder.batch_size == 8 and embedder.dimensions is None


def test_index_file_is_named_after_the_model(show):
    assert show.index_file("@cf/baai/bge-m3").name == "bge-m3.db"
