from app.nlp.extractor import extract_entities


def test_extract_order_and_email():
    text = "Order ORD-123456 charged $20.00. Contact me at a@b.com"
    result = extract_entities(text)
    assert result.order_id == "ORD-123456"
    assert result.contact_email == "a@b.com"
    assert result.payment_amount is not None
