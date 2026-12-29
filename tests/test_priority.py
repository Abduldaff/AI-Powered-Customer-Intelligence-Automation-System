from app.nlp.priority import detect_priority


def test_negative_is_not_automatically_critical():
    result = detect_priority("The packaging looks a bit cheap.", "negative", 0.9, "General Enquiry")
    assert result.priority != "Critical"


def test_fraud_is_critical():
    result = detect_priority("My card was stolen and I see unauthorized charges.", "negative", 0.8, "Billing and Payments")
    assert result.priority == "Critical"


def test_immediate_refund_request_is_high_when_negative():
    result = detect_priority(
        "I need a refund immediately.",
        "negative",
        0.9,
        "Refund and Cancellation",
    )
    assert result.priority == "High"
