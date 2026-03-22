"""
Unified Provider System
Handles all LLM API calls (Ollama, Google, Groq, Together, etc.)
"""

import requests
import json
import os
from typing import Dict, Any, Optional
from dotenv import load_dotenv

# Load environment variables
load_dotenv()


class UnifiedProvider:
    """Unified interface for all LLM providers"""
    
    def __init__(self, config: Dict[str, Any]):
        self.config = config
        self.providers_config = config.get('providers', {})
        
        # Load API keys from environment
        self.api_keys = {
            'google': os.getenv('GOOGLE_API_KEY', ''),
            'groq': os.getenv('GROQ_API_KEY', ''),
            'together': os.getenv('TOGETHER_API_KEY', ''),
            'huggingface': os.getenv('HF_TOKEN', ''),
            'openrouter': os.getenv('OPENROUTER_API_KEY', '')
        }
    
    def generate(self, provider: str, model: str, prompt: str, 
                 temperature: float = 0.7, max_tokens: int = 2000) -> str:
        """
        Generate response from any provider
        
        Args:
            provider: Provider name (ollama, google, groq, etc.)
            model: Model name
            prompt: Input prompt
            temperature: Sampling temperature
            max_tokens: Maximum tokens to generate
            
        Returns:
            Generated text response
        """
        
        provider_methods = {
            'ollama': self._call_ollama,
            'google': self._call_google,
            'groq': self._call_groq,
            'together': self._call_together,
            'huggingface': self._call_huggingface,
            'openrouter': self._call_openrouter
        }
        
        if provider not in provider_methods:
            return f"Error: Unknown provider '{provider}'"
        
        try:
            return provider_methods[provider](model, prompt, temperature, max_tokens)
        except Exception as e:
            return f"Error calling {provider}/{model}: {str(e)}"
    
    def _call_ollama(self, model: str, prompt: str, temperature: float, max_tokens: int) -> str:
        """Call local Ollama"""
        config = self.providers_config.get('ollama', {})
        url = f"{config.get('base_url', 'http://localhost:11434')}/api/generate"
        
        payload = {
            "model": model,
            "prompt": prompt,
            "stream": False,
            "options": {
                "temperature": temperature,
                "num_predict": max_tokens
            }
        }
        
        response = requests.post(url, json=payload, timeout=config.get('timeout', 120))
        response.raise_for_status()
        return response.json()["response"]
    
    def _call_google(self, model: str, prompt: str, temperature: float, max_tokens: int) -> str:
        """Call Google Gemini API"""
        api_key = self.api_keys.get('google', '')
        if not api_key:
            return "Error: GOOGLE_API_KEY not set in .env file"
        
        config = self.providers_config.get('google', {})
        url = f"{config.get('base_url')}/models/{model}:generateContent?key={api_key}"
        
        payload = {
            "contents": [{
                "parts": [{"text": prompt}]
            }],
            "generationConfig": {
                "temperature": temperature,
                "maxOutputTokens": max_tokens
            }
        }
        
        response = requests.post(url, json=payload, timeout=config.get('timeout', 60))
        response.raise_for_status()
        
        data = response.json()
        return data['candidates'][0]['content']['parts'][0]['text']
    
    def _call_groq(self, model: str, prompt: str, temperature: float, max_tokens: int) -> str:
        """Call Groq API (OpenAI-compatible)"""
        api_key = self.api_keys.get('groq', '')
        if not api_key:
            return "Error: GROQ_API_KEY not set in .env file"
        
        config = self.providers_config.get('groq', {})
        url = f"{config.get('base_url')}/chat/completions"
        
        headers = {
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json"
        }
        
        payload = {
            "model": model,
            "messages": [{"role": "user", "content": prompt}],
            "temperature": temperature,
            "max_tokens": max_tokens
        }
        
        response = requests.post(url, headers=headers, json=payload, 
                               timeout=config.get('timeout', 60))
        response.raise_for_status()
        
        data = response.json()
        return data['choices'][0]['message']['content']
    
    def _call_together(self, model: str, prompt: str, temperature: float, max_tokens: int) -> str:
        """Call Together AI API (OpenAI-compatible)"""
        api_key = self.api_keys.get('together', '')
        if not api_key:
            return "Error: TOGETHER_API_KEY not set in .env file"
        
        config = self.providers_config.get('together', {})
        url = f"{config.get('base_url')}/chat/completions"
        
        headers = {
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json"
        }
        
        payload = {
            "model": model,
            "messages": [{"role": "user", "content": prompt}],
            "temperature": temperature,
            "max_tokens": max_tokens
        }
        
        response = requests.post(url, headers=headers, json=payload,
                               timeout=config.get('timeout', 60))
        response.raise_for_status()
        
        data = response.json()
        return data['choices'][0]['message']['content']
    
    def _call_huggingface(self, model: str, prompt: str, temperature: float, max_tokens: int) -> str:
        """Call HuggingFace Inference API"""
        api_key = self.api_keys.get('huggingface', '')
        if not api_key:
            return "Error: HF_TOKEN not set in .env file"
        
        config = self.providers_config.get('huggingface', {})
        url = f"{config.get('base_url')}/{model}"
        
        headers = {
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json"
        }
        
        payload = {
            "inputs": prompt,
            "parameters": {
                "temperature": temperature,
                "max_new_tokens": max_tokens
            }
        }
        
        response = requests.post(url, headers=headers, json=payload,
                               timeout=config.get('timeout', 90))
        response.raise_for_status()
        
        data = response.json()
        if isinstance(data, list) and len(data) > 0:
            return data[0].get('generated_text', '')
        return str(data)
    
    def _call_openrouter(self, model: str, prompt: str, temperature: float, max_tokens: int) -> str:
        """Call OpenRouter API"""
        api_key = self.api_keys.get('openrouter', '')
        if not api_key:
            return "Error: OPENROUTER_API_KEY not set in .env file"
        
        config = self.providers_config.get('openrouter', {})
        url = f"{config.get('base_url')}/chat/completions"
        
        headers = {
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json"
        }
        
        payload = {
            "model": model,
            "messages": [{"role": "user", "content": prompt}],
            "temperature": temperature,
            "max_tokens": max_tokens
        }
        
        response = requests.post(url, headers=headers, json=payload,
                               timeout=config.get('timeout', 60))
        response.raise_for_status()
        
        data = response.json()
        return data['choices'][0]['message']['content']
    
    def check_health(self, provider: str) -> bool:
        """Check if provider is available"""
        try:
            if provider == 'ollama':
                config = self.providers_config.get('ollama', {})
                response = requests.get(
                    f"{config.get('base_url')}/api/tags",
                    timeout=5
                )
                return response.status_code == 200
            
            # For API providers, just check if key exists
            return bool(self.api_keys.get(provider))
            
        except:
            return False


# Test function
if __name__ == "__main__":
    import yaml
    
    print("Testing Provider System...")
    print("=" * 60)
    
    # Load config
    with open('config.yaml', 'r') as f:
        config = yaml.safe_load(f)
    
    # Initialize provider
    provider = UnifiedProvider(config)
    
    # Test Ollama (local)
    print("\n🧪 Testing Ollama (local)...")
    result = provider.generate('ollama', 'qwen2.5:7b', 'Say hello in 5 words')
    print(f"Result: {result[:100]}...")
    
    # Test Google
    print("\n🧪 Testing Google Gemini...")
    result = provider.generate('google', 'gemini-2.0-flash-exp', 'Say hello in 5 words')
    print(f"Result: {result[:100]}...")
    
    # Test Groq
    print("\n🧪 Testing Groq...")
    result = provider.generate('groq', 'llama-3.3-70b-versatile', 'Say hello in 5 words')
    print(f"Result: {result[:100]}...")
    
    print("\n" + "=" * 60)
    print("✅ Provider tests complete!")