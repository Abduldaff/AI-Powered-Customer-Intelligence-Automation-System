from app.ml.label_maps import map_banking77_label, map_bitext_label


def test_bitext_complaint_maps_to_complaints():
    assert map_bitext_label("FEEDBACK", "complaint") == "Customer Complaints"


def test_bitext_cancel_order_maps_to_refund():
    assert map_bitext_label("ORDER", "cancel_order") == "Refund and Cancellation"


def test_banking_refund_maps():
    assert map_banking77_label("request_refund") == "Refund and Cancellation"
