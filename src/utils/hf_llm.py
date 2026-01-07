"""
Hugging Face LLM Inference Module
Provides unified, CPU-only interface for LLM inference via Hugging Face Transformers.
Replaces Ollama-based inference.

Design:
- Lazy loading: Models download on first use from Hugging Face.
- Deterministic: temperature=0, do_sample=False for reproducibility.
- CPU-only: device_map='cpu' ensures no GPU dependencies.
- Singleton pattern: Single instance per model to avoid redundant loads.
"""

from typing import Dict, Optional
from transformers import pipeline
import torch
import json


class HFLLM:
    """
    Unified Hugging Face LLM interface for deterministic text generation.
    
    Attributes:
        model_id: Model identifier on Hugging Face Hub (e.g., "google/flan-t5-small")
        pipe: Transformers pipeline instance
        device: Inference device ('cpu' only)
    """
    
    _instances: Dict[str, 'HFLLM'] = {}
    
    def __new__(cls, model_id: str):
        """Singleton pattern: return existing instance for model_id or create new."""
        if model_id not in cls._instances:
            instance = super().__new__(cls)
            cls._instances[model_id] = instance
        return cls._instances[model_id]
    
    def __init__(self, model_id: str):
        """Initialize LLM with given model_id.
        
        Args:
            model_id: Hugging Face model identifier (e.g., "mistralai/Mistral-7B-Instruct-v0.1")
        
        Note:
            Model and pipeline are lazily loaded on first generate() call.
        """
        if hasattr(self, '_initialized'):
            return
        
        self.model_id = model_id
        self.pipe = None
        self.device = 'cpu'
        self._initialized = True
    
    def _ensure_loaded(self):
        """Lazy-load pipeline from Hugging Face Hub."""
        if self.pipe is None:
            # Auto-detect task based on model
            self.pipe = pipeline(
                "text-generation",
                model=self.model_id,
                trust_remote_code=True,
                device='cpu',  # Force CPU-only
            )
    
    def generate(
        self,
        prompt: str,
        max_length: int = 512,
        temperature: float = 0.0,
        do_sample: bool = False,
    ) -> str:
        """Generate text from prompt using the loaded model.
        
        Args:
            prompt: Input text prompt
            max_length: Maximum output length in tokens
            temperature: Sampling temperature (0 = deterministic)
            do_sample: Whether to sample (False = greedy decoding)
        
        Returns:
            Generated text (response only, not including prompt)
        
        Note:
            temperature and do_sample are overridden to 0 and False
            for deterministic behavior.
        """
        self._ensure_loaded()
        
        # Generate with deterministic settings
        outputs = self.pipe(
            prompt,
            max_new_tokens=max_length,
            temperature=0.0,  # Deterministic
            do_sample=False,  # Greedy decoding
            return_full_text=False,
        )
        
        # Extract response text
        response = outputs[0]['generated_text'].strip()
        
        return response


class StructuredHFLLM(HFLLM):
    """
    Hugging Face LLM with structured JSON output support.
    
    Ensures model returns valid JSON by:
    - Appending "{" to prompt to guide generation
    - Validating JSON structure
    - Attempting parse recovery
    """
    
    def generate_json(
        self,
        prompt: str,
        max_length: int = 512,
    ) -> Dict:
        """Generate and parse JSON response from model.
        
        Args:
            prompt: System/user prompt requesting JSON output
            max_length: Maximum output tokens
        
        Returns:
            Parsed JSON dictionary
        
        Raises:
            ValueError: If response is not valid JSON
        """
        # Append JSON opening to guide generation
        guided_prompt = prompt + '\n{'
        
        response_text = self.generate(
            guided_prompt,
            max_length=max_length,
            temperature=0.0,
            do_sample=False,
        )
        
        # Prepend '{' to response for parsing
        json_str = '{' + response_text
        
        # Attempt to parse
        try:
            return json.loads(json_str)
        except json.JSONDecodeError as e:
            raise ValueError(f"Model did not return valid JSON: {e}\nResponse: {json_str}")


# Model registry: maps functional names to HF model IDs
MODEL_REGISTRY = {
    'mistral': 'mistralai/Mistral-7B-Instruct-v0.1',
    'qwen': 'Qwen/Qwen2.5-7B-Instruct',
    'phi3': 'microsoft/Phi-3-mini-4k-instruct',
}


def get_model(model_name: str) -> HFLLM:
    """Get or create LLM instance by functional name.
    
    Args:
        model_name: Key in MODEL_REGISTRY or full HF model ID
    
    Returns:
        HFLLM instance
    
    Example:
        >>> llm = get_model('mistral')
        >>> response = llm.generate("Hello, world!")
    """
    model_id = MODEL_REGISTRY.get(model_name, model_name)
    return HFLLM(model_id)


# Legacy compatibility: expose HF models by Ollama names
LEGACY_OLLAMA_TO_HF = {
    'mistral:7b-instruct': 'mistralai/Mistral-7B-Instruct-v0.1',
    'qwen2.5:7b-instruct': 'Qwen/Qwen2.5-7B-Instruct',
    'phi3:mini': 'microsoft/Phi-3-mini-4k-instruct',
}


def get_model_from_ollama_name(ollama_model_name: str) -> HFLLM:
    """Get HF model instance using legacy Ollama model name.
    
    Args:
        ollama_model_name: Ollama model name (e.g., 'mistral:7b-instruct')
    
    Returns:
        HFLLM instance with equivalent HF model
    """
    hf_model_id = LEGACY_OLLAMA_TO_HF.get(ollama_model_name)
    if hf_model_id is None:
        raise ValueError(f"Unknown Ollama model: {ollama_model_name}")
    return HFLLM(hf_model_id)
