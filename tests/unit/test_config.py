from app.config import Settings


def test_origins_split_and_trim():
    s = Settings(allowed_origins="http://a.com, https://b.com ,")
    assert s.origins == ["http://a.com", "https://b.com"]


def test_defaults_match_spec():
    s = Settings(_env_file=None)  # ignore a developer's local .env
    assert (s.top_k, s.entail_threshold, s.contra_threshold) == (3, 0.5, 0.7)
