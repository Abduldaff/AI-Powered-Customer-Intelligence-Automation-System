"""Create demonstration policy PDFs. These are sample documents, not real company policy."""

from __future__ import annotations

from pathlib import Path

from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer

ROOT = Path(__file__).resolve().parent.parent
KB = ROOT / "data" / "knowledge_base"

DOCS = {
    "refund_policy.pdf": """
    DEMO REFUND POLICY — ImpactVibes Sample Knowledge Base
    This document is a demonstration policy for the assignment. It is not a real company policy.
    Standard refund window: 14 days from delivery for unopened items in original packaging.
    Refunds are issued to the original payment method within 5 to 7 business days after approval.
    Digital products and gift cards are not refundable unless required by law.
    Partial refunds may apply if an item is used, damaged by the customer, or missing accessories.
    Customers must provide the order ID when requesting a refund.
    Fraudulent refund requests may be declined and the account reviewed.
    """,
    "delivery_policy.pdf": """
    DEMO DELIVERY POLICY — ImpactVibes Sample Knowledge Base
    This document is a demonstration policy for the assignment. It is not a real company policy.
    Standard delivery: 3 to 5 business days after dispatch.
    Express delivery: 1 to 2 business days in eligible postcodes.
    Orders placed after 6pm local time are processed the next business day.
    A tracking number is emailed when the parcel is handed to the courier.
    If a parcel is marked delivered but not received, wait 24 hours then contact support with the order ID.
    We do not guarantee a calendar date unless the checkout page showed a guaranteed delivery option.
    """,
    "payment_policy.pdf": """
    DEMO PAYMENT POLICY — ImpactVibes Sample Knowledge Base
    This document is a demonstration policy for the assignment. It is not a real company policy.
    Accepted methods: credit card, debit card, and approved digital wallets.
    Payments are authorised at checkout and captured when the order is confirmed.
    Duplicate charges should be reported with the payment amount, date, and order ID.
    Failed payments are not treated as completed orders.
    We never ask customers to send card CVV codes by email or chat.
    Billing questions that mention unauthorised transactions are escalated as high priority.
    """,
    "cancellation_policy.pdf": """
    DEMO CANCELLATION POLICY — ImpactVibes Sample Knowledge Base
    This document is a demonstration policy for the assignment. It is not a real company policy.
    An order can be cancelled in full if it has not been dispatched.
    After dispatch, cancellation is converted to a return or refund request under the refund policy.
    Cancellation fees apply only when the checkout terms showed a restocking or customisation fee.
    Subscription cancellations take effect at the end of the current billing period unless otherwise stated.
    Provide the order ID to process a cancellation.
    """,
    "product_information.pdf": """
    DEMO PRODUCT INFORMATION — ImpactVibes Sample Knowledge Base
    This document is a demonstration policy for the assignment. It is not a real company policy.
    AuraPulse Headphones: wireless, 30-hour battery, 1-year limited hardware warranty.
    NovaHome Hub: smart-home controller, requires 2.4GHz Wi-Fi, firmware updates over the air.
    LumenCharge Power Bank: 20,000 mAh, includes USB-C cable, not suitable for airline checked baggage in some regions.
    Warranty does not cover accidental damage, liquid damage, or unauthorised repairs.
    Replacement parts are available only for products still inside the warranty window.
    """,
    "customer_faq.pdf": """
    DEMO CUSTOMER FAQ — ImpactVibes Sample Knowledge Base
    This document is a demonstration policy for the assignment. It is not a real company policy.
    How do I track an order? Use the tracking link in the dispatch email or provide the order ID in chat.
    How do I update my account email? Sign in, open Account Management, and change the email address.
    What if my package is late? Check tracking first. If it exceeds the published delivery window, contact support.
    Do you offer refunds for change of mind? Yes within 14 days if the item is unused and in original packaging.
    Who do I contact for technical issues? Technical Support can help with setup, pairing, and warranty diagnostics.
    The assistant must not invent extra FAQ answers beyond this document.
    """,
}


def write_pdf(path: Path, text: str) -> None:
    styles = getSampleStyleSheet()
    doc = SimpleDocTemplate(str(path), pagesize=letter)
    story = []
    for para in text.strip().split("\n"):
        story.append(Paragraph(para.strip(), styles["BodyText"]))
        story.append(Spacer(1, 8))
    doc.build(story)


def main() -> None:
    KB.mkdir(parents=True, exist_ok=True)
    for name, body in DOCS.items():
        write_pdf(KB / name, body)
        print("wrote", name)


if __name__ == "__main__":
    main()
