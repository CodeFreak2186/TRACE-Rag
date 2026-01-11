"""
LLM Interface Module

This module provides a unified interface to LLMs for:
- Claim extraction from backstories
- Contradiction analysis
- Any other reasoning tasks

SUPPORTED BACKENDS:
1. OpenAI API (GPT-3.5, GPT-4)
2. Local models via transformers (Mistral, Llama, etc.)
3. Ollama (local server)
4. Mock mode (for testing)

DESIGN PRINCIPLES:
- LLM is a TOOL, not the decision maker
- All outputs are STRUCTURED (JSON)
- Failures are handled gracefully
- Prompts are explicit and controlled
"""

from typing import Optional, Dict, Any, List
from abc import ABC, abstractmethod
from loguru import logger
import os
import json
import re


class LLMInterface(ABC):
    """Abstract base class for LLM interfaces."""
    
    @abstractmethod
    def generate(
        self,
        prompt: str,
        max_tokens: int = 1000,
        temperature: float = 0.7,
        stop: Optional[List[str]] = None
    ) -> str:
        """Generate text from prompt."""
        pass
    
    @abstractmethod
    def is_available(self) -> bool:
        """Check if the LLM is available."""
        pass


class OpenAIInterface(LLMInterface):
    """OpenAI API interface (GPT-3.5, GPT-4)."""
    
    def __init__(
        self,
        model: str = "gpt-3.5-turbo",
        api_key: Optional[str] = None,
        base_url: Optional[str] = None
    ):
        """
        Initialize OpenAI interface.
        
        Args:
            model: Model name (gpt-3.5-turbo, gpt-4, etc.)
            api_key: API key (or from OPENAI_API_KEY env var)
            base_url: Custom API base URL (for Azure, proxies, etc.)
        """
        self.model = model
        self.api_key = api_key or os.environ.get("OPENAI_API_KEY")
        self.base_url = base_url
        self._client = None
    
    def _get_client(self):
        """Lazy load OpenAI client."""
        if self._client is None:
            try:
                from openai import OpenAI
                self._client = OpenAI(
                    api_key=self.api_key,
                    base_url=self.base_url
                )
            except ImportError:
                logger.error("openai package not installed")
                return None
        return self._client
    
    def is_available(self) -> bool:
        """Check if OpenAI is available."""
        return self.api_key is not None and self._get_client() is not None
    
    def generate(
        self,
        prompt: str,
        max_tokens: int = 1000,
        temperature: float = 0.7,
        stop: Optional[List[str]] = None
    ) -> str:
        """Generate using OpenAI API."""
        client = self._get_client()
        if not client:
            raise RuntimeError("OpenAI client not available")
        
        try:
            response = client.chat.completions.create(
                model=self.model,
                messages=[{"role": "user", "content": prompt}],
                max_tokens=max_tokens,
                temperature=temperature,
                stop=stop
            )
            return response.choices[0].message.content
        except Exception as e:
            logger.error(f"OpenAI API error: {e}")
            raise


class OllamaInterface(LLMInterface):
    """Ollama local server interface."""
    
    def __init__(
        self,
        model: str = "mistral",
        base_url: str = "http://localhost:11434"
    ):
        """
        Initialize Ollama interface.
        
        Args:
            model: Model name (mistral, llama2, etc.)
            base_url: Ollama server URL
        """
        self.model = model
        self.base_url = base_url
    
    def is_available(self) -> bool:
        """Check if Ollama server is running."""
        try:
            import requests
            response = requests.get(f"{self.base_url}/api/tags", timeout=2)
            return response.status_code == 200
        except:
            return False
    
    def generate(
        self,
        prompt: str,
        max_tokens: int = 1000,
        temperature: float = 0.7,
        stop: Optional[List[str]] = None
    ) -> str:
        """Generate using Ollama API."""
        import requests
        
        response = requests.post(
            f"{self.base_url}/api/generate",
            json={
                "model": self.model,
                "prompt": prompt,
                "stream": False,
                "options": {
                    "num_predict": max_tokens,
                    "temperature": temperature,
                    "stop": stop or []
                }
            },
            timeout=120
        )
        
        if response.status_code != 200:
            raise RuntimeError(f"Ollama error: {response.text}")
        
        return response.json()["response"]


class TransformersInterface(LLMInterface):
    """Local transformers model interface."""
    
    def __init__(
        self,
        model_name: str = "mistralai/Mistral-7B-Instruct-v0.1",
        device: str = "auto",
        load_in_4bit: bool = True
    ):
        """
        Initialize transformers interface.
        
        Args:
            model_name: HuggingFace model name
            device: Device to run on
            load_in_4bit: Use 4-bit quantization
        """
        self.model_name = model_name
        self.device = device
        self.load_in_4bit = load_in_4bit
        self._model = None
        self._tokenizer = None
    
    def _load_model(self):
        """Load model and tokenizer."""
        if self._model is not None:
            return
        
        from transformers import AutoModelForCausalLM, AutoTokenizer
        import torch
        
        logger.info(f"Loading model: {self.model_name}")
        
        self._tokenizer = AutoTokenizer.from_pretrained(self.model_name)
        
        load_kwargs = {"device_map": self.device}
        if self.load_in_4bit:
            try:
                from transformers import BitsAndBytesConfig
                load_kwargs["quantization_config"] = BitsAndBytesConfig(
                    load_in_4bit=True,
                    bnb_4bit_compute_dtype=torch.float16
                )
            except ImportError:
                logger.warning("bitsandbytes not available, loading in fp16")
                load_kwargs["torch_dtype"] = torch.float16
        
        self._model = AutoModelForCausalLM.from_pretrained(
            self.model_name,
            **load_kwargs
        )
    
    def is_available(self) -> bool:
        """Check if transformers is available."""
        try:
            import transformers
            import torch
            return torch.cuda.is_available() or True  # CPU works too
        except ImportError:
            return False
    
    def generate(
        self,
        prompt: str,
        max_tokens: int = 1000,
        temperature: float = 0.7,
        stop: Optional[List[str]] = None
    ) -> str:
        """Generate using local model."""
        self._load_model()
        
        inputs = self._tokenizer(prompt, return_tensors="pt")
        inputs = {k: v.to(self._model.device) for k, v in inputs.items()}
        
        outputs = self._model.generate(
            **inputs,
            max_new_tokens=max_tokens,
            temperature=temperature,
            do_sample=temperature > 0,
            pad_token_id=self._tokenizer.eos_token_id
        )
        
        response = self._tokenizer.decode(
            outputs[0][inputs["input_ids"].shape[1]:],
            skip_special_tokens=True
        )
        
        return response


class MockLLMInterface(LLMInterface):
    """Mock LLM for testing without API calls."""
    
    def __init__(self):
        """Initialize mock interface."""
        self._responses = {}
    
    def is_available(self) -> bool:
        """Mock is always available."""
        return True
    
    def set_response(self, prompt_contains: str, response: str):
        """Set a mock response for prompts containing a string."""
        self._responses[prompt_contains] = response
    
    def generate(
        self,
        prompt: str,
        max_tokens: int = 1000,
        temperature: float = 0.7,
        stop: Optional[List[str]] = None
    ) -> str:
        """Generate mock response."""
        # Check for matching response
        for key, response in self._responses.items():
            if key.lower() in prompt.lower():
                return response
        
        # Default mock response for claim extraction
        if "extract" in prompt.lower() and "claim" in prompt.lower():
            return json.dumps({
                "claims": [
                    {
                        "type": "belief",
                        "text": "The character believes in justice",
                        "keywords": ["justice", "belief", "moral"],
                        "original_context": "Mock context"
                    },
                    {
                        "type": "motivation",
                        "text": "The character seeks revenge for past wrongs",
                        "keywords": ["revenge", "past", "wrongs"],
                        "original_context": "Mock context"
                    }
                ]
            })
        
        # Default mock for contradiction check
        if "contradict" in prompt.lower():
            return json.dumps({
                "contradiction_type": "none",
                "severity": "none",
                "confidence": 0.5,
                "explanation": "No clear contradiction found",
                "supporting_quotes": []
            })
        
        return "Mock LLM response"


def get_llm_interface(
    backend: str = "auto",
    model: Optional[str] = None,
    api_key: Optional[str] = None,
    **kwargs
) -> LLMInterface:
    """
    Factory function to get appropriate LLM interface.
    
    Args:
        backend: One of 'openai', 'ollama', 'transformers', 'mock', 'auto'
        model: Model name
        api_key: API key (for OpenAI)
        **kwargs: Additional backend-specific arguments
        
    Returns:
        Configured LLMInterface instance
    """
    if backend == "mock":
        return MockLLMInterface()
    
    if backend == "openai" or (backend == "auto" and api_key):
        interface = OpenAIInterface(
            model=model or "gpt-3.5-turbo",
            api_key=api_key,
            **kwargs
        )
        if interface.is_available():
            return interface
    
    if backend == "ollama" or backend == "auto":
        interface = OllamaInterface(
            model=model or "mistral",
            **kwargs
        )
        if interface.is_available():
            logger.info("Using Ollama backend")
            return interface
    
    if backend == "transformers" or backend == "auto":
        interface = TransformersInterface(
            model_name=model or "mistralai/Mistral-7B-Instruct-v0.1",
            **kwargs
        )
        if interface.is_available():
            logger.info("Using local transformers backend")
            return interface
    
    # Fallback to mock
    logger.warning("No LLM backend available, using mock")
    return MockLLMInterface()
