"""
LexRAG - LLM Client (Sprint 4)
Unified client for local LLM inference.

Priority chain:
1. Ollama (local, zero cost, private) — primary
2. Groq API (free tier, fast) — fallback if Ollama not running
3. FakeLLMClient (deterministic) — tests only, no network

All clients expose the same interface:
    client.complete(prompt, system_prompt) -> str

This means swapping models never requires changing the generation code.
"""

import os
import json
import re
from abc import ABC, abstractmethod
from loguru import logger


# ── Base interface ─────────────────────────────────────────────────────────────

class BaseLLMClient(ABC):
    """Abstract base — all clients implement complete()."""

    @abstractmethod
    def complete(self, prompt: str, system_prompt: str = "") -> str:
        """
        Send a prompt and return the model's response as a string.

        Args:
            prompt: User message / query
            system_prompt: System instructions

        Returns:
            Model response string
        """

    def complete_json(self, prompt: str, system_prompt: str = "") -> dict:
        """
        Like complete() but parses the response as JSON.
        Strips markdown code fences if present.

        Returns:
            Parsed dict, or {"error": "..."} on parse failure
        """
        raw = self.complete(prompt, system_prompt)
        # Strip markdown code fences
        clean = re.sub(r'```(?:json)?', '', raw).strip().rstrip('`').strip()
        try:
            return json.loads(clean)
        except json.JSONDecodeError as e:
            logger.warning(f"JSON parse failed: {e}\nRaw response: {raw[:200]}")
            return {"error": str(e), "raw": raw}


# ── Ollama client ──────────────────────────────────────────────────────────────

class OllamaClient(BaseLLMClient):
    """
    Calls Ollama running locally at http://localhost:11434.
    Install: https://ollama.com  then  ollama pull llama3
    """

    DEFAULT_MODEL = os.environ.get("OLLAMA_MODEL", "llama3")
    BASE_URL = os.environ.get("OLLAMA_BASE_URL", "http://localhost:11434")

    def __init__(self, model: str = DEFAULT_MODEL, timeout: int = 120):
        self.model = model
        self.timeout = timeout
        logger.info(f"OllamaClient initialized (model={model})")

    def is_available(self) -> bool:
        """Checks if Ollama server is running."""
        try:
            import httpx
            resp = httpx.get(f"{self.BASE_URL}/api/tags", timeout=3)
            return resp.status_code == 200
        except Exception:
            return False

    def complete(self, prompt: str, system_prompt: str = "") -> str:
        import httpx

        messages = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": prompt})

        payload = {
            "model": self.model,
            "messages": messages,
            "stream": False,
            "options": {
                "temperature": 0.1,       # Low temp for consistent legal output
                "num_predict": 1500,
            }
        }

        try:
            resp = httpx.post(
                f"{self.BASE_URL}/api/chat",
                json=payload,
                timeout=self.timeout
            )
            resp.raise_for_status()
            data = resp.json()
            return data["message"]["content"].strip()
        except Exception as e:
            logger.error(f"Ollama request failed: {e}")
            raise


# ── Groq client (free tier fallback) ──────────────────────────────────────────

class GroqClient(BaseLLMClient):
    """
    Calls Groq API — free tier, fast inference, no credit card needed.
    Register at: console.groq.com

    Set env var: GROQ_API_KEY=your_key_here
    """

    BASE_URL = "https://api.groq.com/openai/v1/chat/completions"
    DEFAULT_MODEL = os.environ.get("GROQ_MODEL", "llama3-8b-8192")

    def __init__(self, model: str = DEFAULT_MODEL):
        self.model = model
        self.api_key = os.environ.get("GROQ_API_KEY", "")
        if not self.api_key:
            logger.warning("GROQ_API_KEY not set. GroqClient will fail at runtime.")
        logger.info(f"GroqClient initialized (model={model})")

    def complete(self, prompt: str, system_prompt: str = "") -> str:
        import httpx

        messages = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": prompt})

        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json"
        }
        payload = {
            "model": self.model,
            "messages": messages,
            "temperature": 0.1,
            "max_tokens": 1500,
        }

        try:
            resp = httpx.post(self.BASE_URL, json=payload, headers=headers, timeout=60)
            resp.raise_for_status()
            return resp.json()["choices"][0]["message"]["content"].strip()
        except Exception as e:
            logger.error(f"Groq request failed: {e}")
            raise


# ── Fake client for testing ────────────────────────────────────────────────────

class FakeLLMClient(BaseLLMClient):
    """
    Deterministic fake LLM for tests — no network, no model needed.

    Returns pre-defined responses based on keywords in the prompt.
    Produces valid IRAC structure so downstream parsing tests pass.
    """

    IRAC_TEMPLATE = """**ISSUE**
Whether the act described constitutes an offence under Indian law, specifically
whether the accused is liable for punishment under the applicable sections.

**RULE**
{sections}

**APPLICATION**
Based on the facts described, the elements of the offence appear to be satisfied.
The act was done voluntarily with knowledge of its likely consequences.
The relevant sections cited above directly apply to the facts as presented.
The ingredients of the offence including intent, act, and result are all present.

**CONCLUSION**
The offence under the cited sections is prima facie made out based on the facts.
The accused may be liable for punishment as prescribed under the applicable section.
Prosecution must prove: (1) the accused committed the act, (2) with the required
intent or knowledge, (3) causing the described harm or consequence.

*Disclaimer: This is AI-assisted legal analysis, not legal advice.
Consult a qualified advocate for decisions affecting your legal rights.*"""

    def complete(self, prompt: str, system_prompt: str = "") -> str:
        """Returns a template IRAC response with sections extracted from prompt."""
        # Extract section numbers mentioned in the prompt
        sections_found = re.findall(r'Section\s+(\d+[A-Za-z]?)', prompt)
        if sections_found:
            section_text = "\n".join(
                f"Section {s} — Applicable provision extracted from uploaded act."
                for s in sections_found[:3]
            )
        else:
            section_text = "Section 302 — Punishment for murder (example)"

        return self.IRAC_TEMPLATE.format(sections=section_text)

    def complete_json(self, prompt: str, system_prompt: str = "") -> dict:
        """Returns a valid JSON fact pattern for fact extraction tests."""
        return {
            "act_type": "physical_harm",
            "intent": "voluntary",
            "query_intent": "offence_query",
            "victim_type": "person",
            "weapon_used": False,
            "weapon_description": "",
            "victim_is_minor": False,
            "public_servant_involved": False,
            "confidence": 0.8
        }


# ── Auto-select client ─────────────────────────────────────────────────────────

def get_llm_client(prefer: str = os.environ.get("LLM_PREFER", "auto")) -> BaseLLMClient:
    """
    Returns the best available LLM client.

    Args:
        prefer: "ollama" | "groq" | "fake" | "auto"
            - auto: tries Ollama first, then Groq, then raises
            - fake: always returns FakeLLMClient (for tests)

    Returns:
        A BaseLLMClient instance ready to use
    """
    if prefer == "fake":
        logger.info("Using FakeLLMClient (test mode)")
        return FakeLLMClient()

    if prefer == "ollama" or prefer == "auto":
        client = OllamaClient()
        if client.is_available():
            logger.info("Using OllamaClient (local LLM)")
            return client
        elif prefer == "ollama":
            raise RuntimeError(
                "Ollama not available. Start Ollama with: ollama serve"
            )

    if prefer == "groq" or prefer == "auto":
        api_key = os.environ.get("GROQ_API_KEY", "")
        if api_key:
            logger.info("Using GroqClient (cloud fallback)")
            return GroqClient()
        elif prefer == "groq":
            raise RuntimeError(
                "GROQ_API_KEY not set. "
                "Get a free key at console.groq.com"
            )

    raise RuntimeError(
        "No LLM available. Options:\n"
        "  1. Install Ollama: https://ollama.com then 'ollama pull llama3'\n"
        "  2. Set GROQ_API_KEY from console.groq.com (free)\n"
        "  3. Use prefer='fake' for testing"
    )