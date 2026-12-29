from app.nlp.preprocess import normalize_text


def test_normalize_strips_urls_and_handles():
    text = normalize_text("Hello @airline https://x.com/a  #delay  please", strip_handles=True)
    assert "@airline" not in text
    assert "http" not in text
    assert "delay" in text
