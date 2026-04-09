"""Model adapters for EvalKit."""

from __future__ import annotations

import logging
import os
from abc import ABC, abstractmethod
from typing import Any, Dict

import requests
from dotenv import load_dotenv

LOGGER = logging.getLogger(__name__)
load_dotenv()


class BaseModelAdapter(ABC):
    """Abstract model adapter used by EvalKit."""

    @abstractmethod
    def generate(self, prompt: str) -> str:
        """Generate text for a prompt."""


class HuggingFaceModel(BaseModelAdapter):
    """Hugging Face transformers text generation adapter."""

    def __init__(self, model_id: str, device: str = "auto") -> None:
        """Initialize tokenizer, model, and generation pipeline."""
        from transformers import AutoModelForCausalLM, AutoTokenizer, pipeline

        self.model_id = model_id
        self.tokenizer = AutoTokenizer.from_pretrained(model_id)
        self.model = AutoModelForCausalLM.from_pretrained(model_id)
        self.generator = pipeline(
            "text-generation",
            model=self.model,
            tokenizer=self.tokenizer,
            device_map=device,
        )

    def generate(self, prompt: str) -> str:
        """Generate model response from prompt."""
        outputs = self.generator(prompt, max_new_tokens=512, do_sample=False)
        if not outputs:
            return ""
        text = outputs[0].get("generated_text", "")
        return text[len(prompt) :].strip() if text.startswith(prompt) else text.strip()


class OpenAIModel(BaseModelAdapter):
    """OpenAI chat-completions adapter."""

    def __init__(self, model: str = "gpt-4o") -> None:
        """Initialize OpenAI client with environment key."""
        from openai import OpenAI

        self.model = model
        self.client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))

    def generate(self, prompt: str) -> str:
        """Generate model response using OpenAI API."""
        response = self.client.responses.create(
            model=self.model,
            input=[{"role": "user", "content": prompt}],
        )
        return response.output_text.strip()


class OllamaModel(BaseModelAdapter):
    """Ollama REST API adapter."""

    def __init__(self, model: str = "llama3.1") -> None:
        """Initialize Ollama model and base URL."""
        self.model = model
        self.base_url = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")

    def generate(self, prompt: str) -> str:
        """Generate response from Ollama local API."""
        url = f"{self.base_url.rstrip('/')}/api/generate"
        payload: Dict[str, Any] = {
            "model": self.model,
            "prompt": prompt,
            "stream": False,
            "options": {"num_predict": 512},
        }
        response = requests.post(url, json=payload, timeout=90)
        response.raise_for_status()
        data = response.json()
        return str(data.get("response", "")).strip()


class SarvamModel(BaseModelAdapter):
    """Sarvam AI REST API adapter."""

    def __init__(self, model: str = "sarvam-m") -> None:
        """Initialize Sarvam API settings from env vars."""
        self.model = model
        self.api_key = os.getenv("SARVAM_API_KEY")
        self.base_url = os.getenv("SARVAM_BASE_URL", "https://api.sarvam.ai/v1/chat/completions")

    def generate(self, prompt: str) -> str:
        """Generate response from Sarvam AI API."""
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }
        payload: Dict[str, Any] = {
            "model": self.model,
            "messages": [{"role": "user", "content": prompt}],
            "max_tokens": 512,
            "temperature": 0.2,
        }
        response = requests.post(self.base_url, headers=headers, json=payload, timeout=90)
        response.raise_for_status()
        data = response.json()
        return str(data["choices"][0]["message"]["content"]).strip()


def get_model_adapter(model_key: str) -> BaseModelAdapter:
    """Return a model adapter from a short model key."""
    key = model_key.lower()
    if key in {"gpt4o", "openai"}:
        return OpenAIModel(model="gpt-4o")
    if key == "sarvam":
        return SarvamModel()
    if key in {"llama", "hf"}:
        return HuggingFaceModel(model_id="meta-llama/Meta-Llama-3.1-8B-Instruct")
    if key == "ollama":
        return OllamaModel(model="llama3.1")
    raise ValueError(f"Unsupported model key: {model_key}")
