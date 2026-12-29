from types import SimpleNamespace

from app.llm import response_generator


def _static_fallback(system_prompt, user_prompt):
    assert system_prompt and user_prompt
    raise RuntimeError("Ollama is unavailable in this test.")


def _use_ollama_settings(monkeypatch):
    monkeypatch.setattr(
        response_generator,
        "get_settings",
        lambda: SimpleNamespace(
            llm_provider="ollama",
            ollama_model="qwen2.5:3b",
            openai_api_key="",
        ),
    )


def test_refund_response_uses_policy_and_order(monkeypatch):
    _use_ollama_settings(monkeypatch)
    monkeypatch.setattr(response_generator, "generate_ollama_text", _static_fallback)
    result = response_generator.generate_response(
        message="My order ORD-77821 is unused. How many days do I have for a refund?",
        category="Refund and Cancellation",
        confidence=0.90,
        sentiment="neutral",
        sentiment_score=0.70,
        priority="Medium",
        priority_explanation="Operational issue.",
        entities={
            "customer_name": "Alex",
            "order_id": "ORD-77821",
            "payment_amount": None,
        },
        contexts=[
            {
                "source": "refund_policy.pdf",
                "text": "Unused items may be refunded within 14 days from delivery.",
            }
        ],
    )
    assert "14 days" in result["response"]
    assert "ORD-77821" in result["response"]
    assert "refund_policy.pdf" in result["response"]
    assert result["static_response"] == result["response"]
    assert result["dynamic_response"] is None
    assert result["summary"]
    assert "action_plan" in result


def test_locked_account_response_is_specific(monkeypatch):
    _use_ollama_settings(monkeypatch)
    monkeypatch.setattr(response_generator, "generate_ollama_text", _static_fallback)
    result = response_generator.generate_response(
        message="My account CUST-4421 appears to be locked.",
        category="Account Management",
        confidence=0.88,
        sentiment="negative",
        sentiment_score=0.80,
        priority="Medium",
        priority_explanation="Account issue.",
        entities={
            "customer_name": "Priya Sharma",
            "customer_id": "CUST-4421",
        },
    )
    assert "temporarily locked" in result["response"]
    assert "CUST-4421" in result["response"]
    assert "account management" not in result["response"].lower() or "temporarily locked" in result["response"]


def test_dynamic_response_keeps_static_alternative(monkeypatch):
    _use_ollama_settings(monkeypatch)
    monkeypatch.setattr(
        response_generator,
        "generate_ollama_text",
        lambda system, user: (
            "Here is the dynamically generated answer." if system and user else ""
        ),
    )

    result = response_generator.generate_response(
        message="My order has not arrived.",
        category="Order and Delivery",
        confidence=0.90,
        sentiment="negative",
        sentiment_score=0.80,
        priority="Medium",
        priority_explanation="Delivery issue.",
        entities={},
    )

    assert result["provider"] == "ollama"
    assert result["dynamic_response"] == "Here is the dynamically generated answer."
    assert result["response"] == result["dynamic_response"]
    assert result["static_response"]


def test_ollama_text_uses_configured_local_chat_endpoint(monkeypatch):
    _use_ollama_settings(monkeypatch)
    monkeypatch.setattr(
        response_generator,
        "get_settings",
        lambda: SimpleNamespace(
            ollama_base_url="http://127.0.0.1:11434/",
            ollama_model="qwen2.5:3b",
            ollama_timeout_seconds=45.0,
        ),
    )

    class FakeResponse:
        def raise_for_status(self):
            pass

        def json(self):
            return {"message": {"content": " Local model answer "}}

    def fake_post(url, *, json, timeout):
        assert url == "http://127.0.0.1:11434/api/chat"
        assert json["model"] == "qwen2.5:3b"
        assert json["messages"][0]["role"] == "system"
        assert json["messages"][1]["content"] == "Question"
        assert timeout == 45.0
        return FakeResponse()

    monkeypatch.setattr(response_generator.httpx, "post", fake_post)

    assert response_generator.generate_ollama_text("Instructions", "Question") == "Local model answer"
