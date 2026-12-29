from app.customer_profiles import find_customer_context
from app.services import run_analysis


def test_profile_matches_known_order():
    profile = find_customer_context(
        "My order ORD-77821 has not arrived.",
        {"customer_name": None, "order_id": "ORD-77821"},
    )
    assert profile is not None
    assert profile["customer_name"] == "Alex Chen"
    assert profile["customer_id"] == "CUST-1001"


def test_unknown_customer_does_not_create_profile():
    profile = find_customer_context(
        "I need help updating my account.",
        {"customer_name": None, "order_id": None},
    )
    assert profile is None


def test_analysis_returns_profile_data_for_known_customer():
    result = run_analysis(
        "My name is Alex Chen, order ORD-77821, please track the delivery.",
        generate=False,
    )
    assert result["customer_profile"]["customer_id"] == "CUST-1001"
