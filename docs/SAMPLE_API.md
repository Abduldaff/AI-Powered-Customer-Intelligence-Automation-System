# Sample API Requests & Responses

Base URL: `http://127.0.0.1:8000`  
Interactive Swagger UI: `http://127.0.0.1:8000/docs`

All JSON responses below were captured verbatim from the live FastAPI application via `TestClient`.

---

## 1. `GET /health`

```bash
curl http://127.0.0.1:8000/health
```

**Response (`200 OK`):**

```json
{
  "status": "ok",
  "classifier": "ready"
}
```

---

## 2. `POST /classify`

**Request:**

```json
{
  "message": "I want to update the email on my account"
}
```

**Response (`200 OK`):**

```json
{
  "category": "Account Management",
  "confidence": 0.8571960140501947,
  "probabilities": {
    "Account Management": 0.8571960140501947,
    "Billing and Payments": 0.06259663404510905,
    "Customer Complaints": 0.027774944051131376,
    "General Enquiry": 0.031803597602597926,
    "Order and Delivery": 0.00848711073709932,
    "Refund and Cancellation": 0.0014858616670723015,
    "Technical Support": 0.010655837846795177
  },
  "model_name": "linear_svm"
}
```

---

## 3. `POST /sentiment`

**Request:**

```json
{
  "message": "Your support team was fantastic today, thank you"
}
```

**Response (`200 OK`):**

```json
{
  "label": "positive",
  "score": 0.9849721789360046,
  "scores": {
    "positive": 0.9849721789360046,
    "neutral": 0.009672396816313267,
    "negative": 0.005355450790375471
  },
  "model": "cardiffnlp/twitter-roberta-base-sentiment-latest",
  "source": "transformer"
}
```

---

## 4. `POST /extract`

**Request:**

```json
{
  "message": "Customer ID CUST-4421, order ORD-998877, call +1-415-555-0199"
}
```

**Response (`200 OK`):**

```json
{
  "customer_name": null,
  "customer_id": "CUST-4421",
  "order_id": "ORD-998877",
  "product_name": null,
  "payment_amount": null,
  "purchase_date": null,
  "issue_description": "Customer ID CUST-4421, order ORD-998877, call +1-415-555-0199",
  "requested_action": null,
  "contact_email": null,
  "contact_phone": "+1-415-555-0199"
}
```

---

## 5. `POST /generate-response`

**Request:**

```json
{
  "message": "My order ORD-77821 charged $189.00 has not arrived. Please refund."
}
```

**Response (`200 OK`, grounded static fallback shown when Ollama is offline):**

```json
{
  "response": "Hello,\n\nI understand there may be a payment discrepancy. The charge should be checked rather than automatically refunded. Your reference is order ORD-77821 and the recorded amount is $189.00.\n\nI have assessed this case as Medium priority.\n\nKind regards,\nImpactVibes Customer Support",
  "provider": "static_template",
  "model": "grounded-template",
  "static_response": "Hello,\n\nI understand there may be a payment discrepancy. The charge should be checked rather than automatically refunded. Your reference is order ORD-77821 and the recorded amount is $189.00.\n\nI have assessed this case as Medium priority.\n\nKind regards,\nImpactVibes Customer Support",
  "dynamic_response": null,
  "dynamic_error": "Ollama generation failed: [WinError 10061] No connection could be made because the target machine actively refused it",
  "summary": "Refund and Cancellation request with negative sentiment and Medium priority.",
  "model_confidence": {
    "category": 0.78,
    "label": "High"
  },
  "missing_information": [
    "Customer name",
    "Customer ID",
    "Registered email"
  ],
  "action_plan": [
    "Route to the relevant support queue",
    "Verify order ORD-77821 and related transaction history",
    "Reconcile payment amount $189.00"
  ],
  "policy_points": [],
  "grounding_status": "No matching policy evidence",
  "human_review_required": false
}
```

---

## 6. `POST /analyze`

**Request:**

```json
{
  "message": "Hi, I am Alex Chen. Order ORD-77821 for NovaHome Hub charged $189.00 on 2024-12-01. I still have not received it. Please refund. Email alex.chen@example.com",
  "generate_response": true
}
```

**Response (`200 OK`):**

```json
{
  "message": "Hi, I am Alex Chen. Order ORD-77821 for NovaHome Hub charged $189.00 on 2024-12-01. I still have not received it. Please refund. Email alex.chen@example.com",
  "classification": {
    "category": "Refund and Cancellation",
    "confidence": 0.7047051150748839,
    "probabilities": {
      "Account Management": 0.018374862352640096,
      "Billing and Payments": 0.18547008415511612,
      "Customer Complaints": 0.03198777059236443,
      "General Enquiry": 0.015059004014154498,
      "Order and Delivery": 0.028314683024112733,
      "Refund and Cancellation": 0.7047051150748839,
      "Technical Support": 0.01608848078672825
    },
    "model_name": "linear_svm"
  },
  "sentiment": {
    "label": "negative",
    "score": 0.7307260632514954,
    "scores": {
      "positive": 0.012730385176837444,
      "neutral": 0.25654348731040955,
      "negative": 0.7307260632514954
    },
    "model": "cardiffnlp/twitter-roberta-base-sentiment-latest",
    "source": "transformer"
  },
  "priority": {
    "priority": "High",
    "score": 0.8192178189754485,
    "explanation": "High because urgency/service-failure language is present together with negative sentiment (score=0.73). Negative sentiment alone would not have produced Critical.",
    "signals": [
      "urgency_keyword:not received",
      "negative_sentiment"
    ]
  },
  "extraction": {
    "customer_name": "Alex Chen",
    "customer_id": "CUST-1001",
    "order_id": "ORD-77821",
    "product_name": "NovaHome Hub",
    "payment_amount": "$189.00",
    "purchase_date": "2026-12-20",
    "issue_description": "Hi, I am Alex Chen. Order ORD-77821 for NovaHome Hub charged $189.00 on 2024-12-01. I still have not received it. Please refund. Email alex.chen@example.com",
    "requested_action": "request refund",
    "contact_email": "alex.chen@example.com",
    "contact_phone": "+1-415-555-0101"
  },
  "response": {
    "response": "Hello Alex Chen,\n\nI understand there may be a payment discrepancy. The charge should be checked rather than automatically refunded. Your reference is order ORD-77821 and the recorded amount is $189.00.\n\nI have assessed this case as High priority. Because this is marked as an urgent case, please keep the channel open while a support specialist reviews it.\n\nPolicy source: customer_faq.pdf, product_information.pdf, refund_policy.pdf\n\nKind regards,\nImpactVibes Customer Support",
    "provider": "static_template",
    "model": "grounded-template",
    "summary": "Refund and Cancellation request with negative sentiment and High priority.",
    "model_confidence": {
      "category": 0.705,
      "label": "Moderate"
    },
    "missing_information": [],
    "action_plan": [
      "Escalate for immediate human review",
      "Verify order ORD-77821 and related transaction history",
      "Reconcile payment amount $189.00"
    ],
    "grounding_status": "Policy evidence available",
    "human_review_required": true
  },
  "record_id": 70,
  "customer_profile": {
    "customer_name": "Alex Chen",
    "customer_id": "CUST-1001",
    "order_id": "ORD-77821",
    "product_name": "NovaHome Hub",
    "segment": "Retail",
    "lifetime_value": "$842.50",
    "account_status": "Active"
  }
}
```

---

## 7. `POST /rag/query`

**Request:**

```json
{
  "question": "What is the standard delivery time after dispatch?",
  "top_k": 3
}
```

**Response (`200 OK`):**

```json
{
  "answer": "Based on delivery_policy.pdf: DEMO DELIVERY POLICY — ImpactVibes Sample Knowledge Base This document is a demonstration policy for the assignment. It is not a real company policy. Standard delivery: 3 to 5 business days after dispatch. Express delivery: 1 to 2 business days in eligible postcodes. Orders placed after 6pm local time are processed the next business day. A tracking number is emailed when the parcel is handed to the courier. If a parcel is marked delivered but not received, wait 24 hours then contact support with the order ID. We do not guarantee a calendar date unless the checkout page showed a guaranteed delivery option.\n\nThis answer is extracted from the knowledge base. I will not add policy terms that are not in the retrieved text.",
  "sources": [
    "customer_faq.pdf",
    "delivery_policy.pdf",
    "refund_policy.pdf"
  ],
  "contexts": [
    {
      "text": "DEMO DELIVERY POLICY — ImpactVibes Sample Knowledge Base...",
      "source": "delivery_policy.pdf",
      "chunk": 0,
      "similarity": 0.6706
    }
  ],
  "provider": "extractive",
  "dynamic_answer": null
}
```

---

## 8. `POST /rag/upload`

Accepts `multipart/form-data` with a `.pdf` or `.txt` file:

```bash
curl -X POST http://127.0.0.1:8000/rag/upload \
  -F "file=@my_policy.pdf"
```

**Response (`200 OK`):**

```json
{
  "filename": "my_policy.pdf",
  "chunks": 1,
  "status": "ingested"
}
```

---

## 9. `GET /history?limit=5`

```bash
curl "http://127.0.0.1:8000/history?limit=5"
```

**Response (`200 OK`, truncated to summary):**

```json
{
  "summary": {
    "total": 71,
    "by_category": {
      "Account Management": 20,
      "Billing and Payments": 4,
      "Customer Complaints": 6,
      "General Enquiry": 5,
      "Order and Delivery": 7,
      "Refund and Cancellation": 12,
      "Technical Support": 5
    },
    "by_sentiment": {
      "negative": 30,
      "neutral": 22,
      "positive": 7
    },
    "by_priority": {
      "High": 7,
      "Low": 45,
      "Medium": 7
    }
  },
  "items": [ "..." ]
}
```

---

## 10. `POST /assistant`

**Request:**

```json
{
  "message": "Give me an overview summary of the history and analytics"
}
```

**Response (`200 OK`):**

```json
{
  "answer": "The current workspace contains 71 analysed customer records. The most frequent category is Account Management. Sentiment counts are {'negative': 30, 'neutral': 22, 'positive': 7}, and priority counts are {'High': 7, 'Low': 45, 'Medium': 7}.",
  "mode": "analytics_assistant",
  "sources": [],
  "analysis": null,
  "static_answer": "The current workspace contains 71 analysed customer records. The most frequent category is Account Management. Sentiment counts are {'negative': 30, 'neutral': 22, 'positive': 7}, and priority counts are {'High': 7, 'Low': 45, 'Medium': 7}.",
  "dynamic_answer": null,
  "dynamic_error": "Ollama generation failed: [WinError 10061] No connection could be made because the target machine actively refused it"
}
```
