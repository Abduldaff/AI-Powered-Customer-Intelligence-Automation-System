"""Canonical category mapping.

Original public labels are always preserved in `original_label`.
Mapped labels are a separate column used only after explicit review.
BANKING77 is banking-domain intent data, not e-commerce tickets.
Bitext is a synthetic customer-service QA corpus (CDLA-Sharing-1.0).
"""

from __future__ import annotations

TARGET_CATEGORIES: list[str] = [
    "Technical Support",
    "Billing and Payments",
    "Order and Delivery",
    "Refund and Cancellation",
    "Account Management",
    "General Enquiry",
    "Customer Complaints",
]

# Bitext high-level category -> project category (intent overrides applied first).
BITEXT_CATEGORY_MAP: dict[str, str] = {
    "ACCOUNT": "Account Management",
    "CANCELLATION_FEE": "Refund and Cancellation",
    "DELIVERY": "Order and Delivery",
    "FEEDBACK": "General Enquiry",
    "INVOICE": "Billing and Payments",
    "NEWSLETTER": "General Enquiry",
    "ORDER": "Order and Delivery",
    "PAYMENT": "Billing and Payments",
    "REFUND": "Refund and Cancellation",
    "SHIPPING_ADDRESS": "Order and Delivery",
}

BITEXT_INTENT_OVERRIDES: dict[str, str] = {
    "complaint": "Customer Complaints",
    "cancel_order": "Refund and Cancellation",
}

# BANKING77 fine-grained intents -> project categories.
# Mapping is coarse-grained and documented; original 77-way labels stay in original_label.
BANKING77_INTENT_MAP: dict[str, str] = {
    "activate_my_card": "Technical Support",
    "age_limit": "General Enquiry",
    "apple_pay_or_google_pay": "Technical Support",
    "atm_support": "Technical Support",
    "automatic_top_up": "Billing and Payments",
    "balance_not_updated_after_bank_transfer": "Billing and Payments",
    "balance_not_updated_after_cheque_or_cash_deposit": "Billing and Payments",
    "beneficiary_not_allowed": "Account Management",
    "cancel_transfer": "Refund and Cancellation",
    "card_about_to_expire": "Technical Support",
    "card_acceptance": "Technical Support",
    "card_arrival": "Order and Delivery",
    "card_delivery_estimate": "Order and Delivery",
    "card_linking": "Technical Support",
    "card_not_working": "Technical Support",
    "card_payment_fee_charged": "Billing and Payments",
    "card_payment_not_recognised": "Customer Complaints",
    "card_payment_wrong_exchange_rate": "Billing and Payments",
    "card_swallowed": "Technical Support",
    "cash_withdrawal_charge": "Billing and Payments",
    "cash_withdrawal_not_recognised": "Customer Complaints",
    "change_pin": "Account Management",
    "compromised_card": "Customer Complaints",
    "contactless_not_working": "Technical Support",
    "country_support": "General Enquiry",
    "declined_card_payment": "Billing and Payments",
    "declined_cash_withdrawal": "Technical Support",
    "declined_transfer": "Billing and Payments",
    "direct_debit_payment_not_recognised": "Customer Complaints",
    "disposable_card_limits": "General Enquiry",
    "edit_personal_details": "Account Management",
    "exchange_charge": "Billing and Payments",
    "exchange_rate": "General Enquiry",
    "exchange_via_app": "Technical Support",
    "extra_charge_on_statement": "Billing and Payments",
    "failed_transfer": "Billing and Payments",
    "fiat_currency_support": "General Enquiry",
    "get_disposable_virtual_card": "Technical Support",
    "get_physical_card": "Order and Delivery",
    "getting_spare_card": "Order and Delivery",
    "getting_virtual_card": "Technical Support",
    "lost_or_stolen_card": "Customer Complaints",
    "lost_or_stolen_phone": "Account Management",
    "order_physical_card": "Order and Delivery",
    "passcode_forgotten": "Account Management",
    "pending_card_payment": "Billing and Payments",
    "pending_cash_withdrawal": "Billing and Payments",
    "pending_top_up": "Billing and Payments",
    "pending_transfer": "Billing and Payments",
    "pin_blocked": "Technical Support",
    "receiving_money": "Billing and Payments",
    "Refund_not_showing_up": "Refund and Cancellation",
    "request_refund": "Refund and Cancellation",
    "reverted_card_payment?": "Refund and Cancellation",
    "supported_cards_and_currencies": "General Enquiry",
    "terminate_account": "Account Management",
    "top_up_by_bank_transfer_charge": "Billing and Payments",
    "top_up_by_card_charge": "Billing and Payments",
    "top_up_by_cash_or_cheque": "Billing and Payments",
    "top_up_failed": "Technical Support",
    "top_up_limits": "General Enquiry",
    "top_up_reverted": "Refund and Cancellation",
    "topping_up_by_card": "Billing and Payments",
    "transaction_charged_twice": "Customer Complaints",
    "transfer_fee_charged": "Billing and Payments",
    "transfer_into_account": "Billing and Payments",
    "transfer_not_received_by_recipient": "Customer Complaints",
    "transfer_timing": "General Enquiry",
    "unable_to_verify_identity": "Account Management",
    "verify_my_identity": "Account Management",
    "verify_source_of_funds": "Account Management",
    "verify_top_up": "Billing and Payments",
    "virtual_card_not_working": "Technical Support",
    "visa_or_mastercard": "General Enquiry",
    "why_verify_identity": "General Enquiry",
    "wrong_amount_of_cash_received": "Customer Complaints",
    "wrong_exchange_rate_for_cash_withdrawal": "Billing and Payments",
}


def map_bitext_label(category: str, intent: str) -> str:
    if intent in BITEXT_INTENT_OVERRIDES:
        return BITEXT_INTENT_OVERRIDES[intent]
    mapped = BITEXT_CATEGORY_MAP.get(str(category).upper())
    if mapped is None:
        return "General Enquiry"
    return mapped


def map_banking77_label(intent_name: str) -> str:
    return BANKING77_INTENT_MAP.get(intent_name, "General Enquiry")
