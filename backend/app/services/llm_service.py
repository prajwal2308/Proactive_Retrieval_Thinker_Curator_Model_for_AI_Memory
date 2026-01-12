"""LLM Service for generating intelligent responses using multiple providers"""
import logging
from typing import Optional, Dict, Any, Literal, Union
import requests
import json
import os
from enum import Enum

logger = logging.getLogger(__name__)


class LLMProvider(str, Enum):
    """Supported LLM providers"""
    OLLAMA = "ollama"
    GROQ = "groq"
    GEMINI = "gemini"
    OPENROUTER = "openrouter"
    MISTRAL = "mistral"


class LLMService:
    """Service for generating LLM responses using multiple providers"""
    
    def __init__(
        self,
        provider: str = "ollama",
        model: str = "llama3.2",
        temperature: float = 0.7,
        max_tokens: int = 500,
        base_url: Optional[str] = None
    ):
        """Initialize LLM service
        
        Args:
            provider: Provider name (ollama, groq, gemini, openrouter)
            model: Model name (varies by provider)
            temperature: Sampling temperature (0.0-1.0)
            max_tokens: Maximum tokens to generate
            base_url: Optional base URL override (mainly for Ollama)
        """
        self.provider = provider.lower()
        self.model = model
        self.temperature = temperature
        self.max_tokens = max_tokens
        
        # Set base URLs and API keys based on provider
        if self.provider == "ollama":
            self.base_url = base_url or "http://localhost:11434"
            self.api_key = None
        elif self.provider == "groq":
            self.base_url = "https://api.groq.com/openai/v1"
            self.api_key = os.environ.get("GROQ_API_KEY", "")
        elif self.provider == "gemini":
            self.base_url = "https://generativelanguage.googleapis.com/v1beta"
            self.api_key = os.environ.get("GEMINI_API_KEY", "")
        elif self.provider == "openrouter":
            self.base_url = "https://openrouter.ai/api/v1"
            self.api_key = os.environ.get("OPENROUTER_API_KEY", "")
        elif self.provider == "mistral":
            self.base_url = "https://api.mistral.ai/v1"
            self.api_key = os.environ.get("MISTRAL_API_KEY", "")
        else:
            raise ValueError(f"Unsupported provider: {provider}")
        
    def generate_response(
        self,
        text: str,
        salience_context: Optional[Dict[str, Any]] = None,
        return_raw: bool = False
    ) -> Union[str, tuple[str, Dict[str, Any]]]:
        """Generate intelligent response based on input text
        
        Args:
            text: User input text
            salience_context: Optional salience analysis context
            return_raw: If True, return tuple of (response_text, raw_api_response)
            
        Returns:
            Generated response text, or tuple of (response_text, raw_api_response) if return_raw=True
        """
        try:
            if self.provider == "ollama":
                result = self._call_ollama(text, salience_context, return_raw=return_raw)
            elif self.provider == "groq":
                result = self._call_groq(text, salience_context, return_raw=return_raw)
            elif self.provider == "gemini":
                result = self._call_gemini(text, salience_context, return_raw=return_raw)
            elif self.provider == "openrouter":
                result = self._call_openrouter(text, salience_context, return_raw=return_raw)
            elif self.provider == "mistral":
                result = self._call_mistral(text, salience_context, return_raw=return_raw)
            else:
                raise ValueError(f"Unsupported provider: {self.provider}")
            
            if return_raw:
                return result
            else:
                return result if isinstance(result, str) else result[0]
                
        except requests.exceptions.ConnectionError:
            logger.warning(f"{self.provider} API connection failed. Using fallback response.")
            fallback = self._fallback_response(text)
            return (fallback, {"error": "Connection failed", "fallback": True}) if return_raw else fallback
        except Exception as e:
            logger.error(f"LLM generation failed ({self.provider}): {e}")
            fallback = self._fallback_response(text)
            return (fallback, {"error": str(e), "fallback": True}) if return_raw else fallback
    
    def _call_ollama(self, text: str, salience_context: Optional[Dict[str, Any]] = None, return_raw: bool = False) -> Union[str, tuple[str, Dict[str, Any]]]:
        """Call Ollama API"""
        prompt = self._build_prompt(text, salience_context)
        request_payload = {
                    "model": self.model,
                    "prompt": prompt,
                    "stream": False,
                    "options": {
                        "temperature": self.temperature,
                        "num_predict": self.max_tokens
                    }
        }
        response = requests.post(
            f"{self.base_url}/api/generate",
            json=request_payload,
            timeout=30
        )
        
        if response.status_code == 200:
            result = response.json()
            response_text = result.get("response", "").strip()
            if return_raw:
                return (response_text, {
                    "provider": "ollama",
                    "model": self.model,
                    "request": request_payload,
                    "response": result,
                    "status_code": response.status_code
                })
            return response_text
        else:
            raise Exception(f"Ollama API error: {response.status_code}")
    
    def _call_groq(self, text: str, salience_context: Optional[Dict[str, Any]] = None, return_raw: bool = False) -> Union[str, tuple[str, Dict[str, Any]]]:
        """Call Groq API (OpenAI-compatible)"""
        if not self.api_key:
            raise Exception("GROQ_API_KEY not set in environment variables")
        
        prompt = self._build_prompt(text, salience_context)
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json"
        }
        
        request_payload = {
            "model": self.model,
            "messages": [
                {"role": "user", "content": prompt}
            ],
            "temperature": self.temperature,
            "max_tokens": self.max_tokens
        }
        
        response = requests.post(
            f"{self.base_url}/chat/completions",
            headers=headers,
            json=request_payload,
            timeout=30
        )
        
        if response.status_code == 200:
            result = response.json()
            response_text = result["choices"][0]["message"]["content"].strip()
            if return_raw:
                return (response_text, {
                    "provider": "groq",
                    "model": self.model,
                    "request": request_payload,
                    "response": result,
                    "status_code": response.status_code
                })
            return response_text
        else:
            error_msg = response.text
            raise Exception(f"Groq API error: {response.status_code} - {error_msg}")
    
    def _call_gemini(self, text: str, salience_context: Optional[Dict[str, Any]] = None, return_raw: bool = False) -> Union[str, tuple[str, Dict[str, Any]]]:
        """Call Google Gemini API"""
        if not self.api_key:
            raise Exception("GEMINI_API_KEY not set in environment variables")
        
        prompt = self._build_prompt(text, salience_context)
        
        request_payload = {
            "contents": [{
                "parts": [{"text": prompt}]
            }],
            "generationConfig": {
                "temperature": self.temperature,
                "maxOutputTokens": self.max_tokens
            }
        }
        
        response = requests.post(
            f"{self.base_url}/models/{self.model}:generateContent?key={self.api_key}",
            json=request_payload,
            timeout=30
        )
        
        if response.status_code == 200:
            result = response.json()
            if "candidates" in result and len(result["candidates"]) > 0:
                response_text = result["candidates"][0]["content"]["parts"][0]["text"].strip()
                if return_raw:
                    return (response_text, {
                        "provider": "gemini",
                        "model": self.model,
                        "request": request_payload,
                        "response": result,
                        "status_code": response.status_code
                    })
                return response_text
            else:
                raise Exception("Gemini API returned no candidates")
        else:
            error_msg = response.text
            raise Exception(f"Gemini API error: {error_msg}")
            raise Exception(f"Gemini API error: {response.status_code} - {error_msg}")
    
    def _call_openrouter(self, text: str, salience_context: Optional[Dict[str, Any]] = None, return_raw: bool = False) -> Union[str, tuple[str, Dict[str, Any]]]:
        """Call OpenRouter API (OpenAI-compatible)"""
        if not self.api_key:
            raise Exception("OPENROUTER_API_KEY not set in environment variables")
        
        prompt = self._build_prompt(text, salience_context)
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
            "HTTP-Referer": "https://github.com/your-repo",  # Optional but recommended
            "X-Title": "Thinker-Curator System"  # Optional but recommended
        }
        
        request_payload = {
            "model": self.model,
            "messages": [
                {"role": "user", "content": prompt}
            ],
            "temperature": self.temperature,
            "max_tokens": self.max_tokens
        }
        
        response = requests.post(
            f"{self.base_url}/chat/completions",
            headers=headers,
            json=request_payload,
            timeout=30
        )
        
        if response.status_code == 200:
            result = response.json()
            response_text = result["choices"][0]["message"]["content"].strip()
            if return_raw:
                return (response_text, {
                    "provider": "openrouter",
                    "model": self.model,
                    "request": request_payload,
                    "response": result,
                    "status_code": response.status_code,
                    "headers": {k: v for k, v in headers.items() if k != "Authorization"}  # Don't expose API key
                })
            return response_text
        else:
            error_msg = response.text
            raise Exception(f"OpenRouter API error: {response.status_code} - {error_msg}")
    
    def _call_mistral(self, text: str, salience_context: Optional[Dict[str, Any]] = None, return_raw: bool = False) -> Union[str, tuple[str, Dict[str, Any]]]:
        """Call Mistral AI API (OpenAI-compatible)"""
        if not self.api_key:
            raise Exception("MISTRAL_API_KEY not set in environment variables")
        
        prompt = self._build_prompt(text, salience_context)
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json"
        }
        
        request_payload = {
            "model": self.model,
            "messages": [
                {"role": "user", "content": prompt}
            ],
            "temperature": self.temperature,
            "max_tokens": self.max_tokens
        }
        
        response = requests.post(
            f"{self.base_url}/chat/completions",
            headers=headers,
            json=request_payload,
            timeout=30
        )
        
        if response.status_code == 200:
            result = response.json()
            response_text = result["choices"][0]["message"]["content"].strip()
            if return_raw:
                return (response_text, {
                    "provider": "mistral",
                    "model": self.model,
                    "request": request_payload,
                    "response": result,
                    "status_code": response.status_code
                })
            return response_text
        else:
            error_msg = response.text
            raise Exception(f"Mistral API error: {response.status_code} - {error_msg}")
    
    def _build_prompt(
        self,
        text: str,
        salience_context: Optional[Dict[str, Any]] = None
    ) -> str:
        """Build prompt for LLM
        
        Args:
            text: User input (may already contain enriched context from proxy)
            salience_context: Salience analysis context (for internal use, not shown to LLM)
            
        Returns:
            Formatted prompt
        """
        # Simple, natural system context - don't mention the storage system
        system_context = (
            "You are a helpful assistant. "
            "Use the conversation history provided to answer questions naturally. "
            "If previous conversation context is provided, use it to give accurate, contextual responses."
        )
        
        # Don't include salience analysis in the prompt - it's for internal evaluation only
        # Including it makes the LLM talk about the system instead of using the context
        
        # Check if text already contains enriched context (from proxy)
        # If it does, use it as-is. If not, format as simple user message
        if "Previous conversation:" in text or "Current user message:" in text:
            # This is enriched context from proxy - use it directly
            prompt = f"{system_context}\n\n{text}\n\nResponse:"
        else:
            # Simple direct message
            prompt = f"{system_context}\n\nUser message: {text}\n\nResponse:"
        
        return prompt
    
    def _fallback_response(self, text: str) -> str:
        """Generate fallback response when LLM is unavailable
        
        Args:
            text: User input
            
        Returns:
            Simple fallback message
        """
        # Simple rule-based fallback
        text_lower = text.lower()
        
        if any(q in text_lower for q in ['what', 'how', 'why', 'when', 'where', 'who']):
            return (
                f"I understand you're asking about: '{text}'. "
                "This appears to be an information-seeking question. "
                "The Thinker-Curator system has evaluated this input for storage relevance."
            )
        elif any(cmd in text_lower for cmd in ['remember', 'store', 'save']):
            return (
                "I'll help you remember this information. "
                "The system has analyzed its importance and will store it accordingly."
            )
        else:
            return (
                f"I've received your input: '{text}'. "
                "The Thinker-Curator system has evaluated its semantic importance and practical relevance."
            )
    
    def check_availability(self) -> bool:
        """Check if the provider is available
        
        Returns:
            True if provider is available, False otherwise
        """
        try:
            if self.provider == "ollama":
                response = requests.get(f"{self.base_url}/api/tags", timeout=2)
                if response.status_code == 200:
                    models = response.json().get("models", [])
                    return any(m.get("name", "").startswith(self.model) for m in models)
                return False
            elif self.provider in ["groq", "gemini", "openrouter", "mistral"]:
                # For cloud APIs, check if API key is set
                return bool(self.api_key)
            return False
        except:
            return False


# Global LLM service instance (default: Ollama)
_llm_service = None


def get_llm_service(provider: str = "ollama", model: str = "llama3.2") -> LLMService:
    """Get or create LLM service instance
    
    Args:
        provider: Provider name (ollama, groq, gemini, openrouter)
        model: Model name (varies by provider)
    
    Returns:
        LLMService instance
    """
    global _llm_service
    # Create new instance if provider/model changed or doesn't exist
    if _llm_service is None or _llm_service.provider != provider or _llm_service.model != model:
        _llm_service = LLMService(provider=provider, model=model)
    return _llm_service
