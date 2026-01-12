"""Configuration for the Thinker-Curator system"""
import os
from pathlib import Path
from typing import Dict
from dotenv import load_dotenv

# Load environment variables
ROOT_DIR = Path(__file__).parent.parent
load_dotenv(ROOT_DIR / '.env')

# MongoDB Configuration
MONGO_URL = os.environ.get('MONGO_URL', 'mongodb://localhost:27017')
DB_NAME = os.environ.get('DB_NAME', 'thinker_curator_db')

# Model Paths
MODELS_DIR = ROOT_DIR / 'app' / 'models'
MODELS_DIR.mkdir(exist_ok=True, parents=True)

CLASSICAL_MODELS = {
    'logistic': MODELS_DIR / 'logistic.pkl',
    'random_forest': MODELS_DIR / 'random_forest.pkl'
}

TRANSFORMER_MODELS = {
    'deberta': MODELS_DIR / 'deberta',
    'roberta': MODELS_DIR / 'roberta'
}

# Data Paths
DATA_DIR = ROOT_DIR / 'app' / 'ml' / 'data'
DATA_DIR.mkdir(exist_ok=True, parents=True)

# Agent Configuration
# Lowered thresholds to improve recall and reduce false negatives:
# - STORE_THRESHOLD lowered to 0.5 to store important items like names, facts
# - SUMMARIZE_THRESHOLD_LOW lowered to 0.3 to capture borderline cases
# - SUMMARIZE_THRESHOLD_HIGH lowered to 0.5 to align with new STORE_THRESHOLD
STORE_THRESHOLD = float(os.environ.get('STORE_THRESHOLD', '0.5'))  # Lowered from 0.6 to capture names/facts
SUMMARIZE_THRESHOLD_LOW = float(os.environ.get('SUMMARIZE_THRESHOLD_LOW', '0.3'))  # Lowered from 0.35
SUMMARIZE_THRESHOLD_HIGH = float(os.environ.get('SUMMARIZE_THRESHOLD_HIGH', '0.5'))  # Lowered from 0.6

# Negotiation Weights (default weighted average)
THINKER_WEIGHT = float(os.environ.get('THINKER_WEIGHT', '0.6'))
CURATOR_WEIGHT = float(os.environ.get('CURATOR_WEIGHT', '0.4'))

# Confidence arbitration threshold
CONFIDENCE_MARGIN_THRESHOLD = float(os.environ.get('CONFIDENCE_MARGIN_THRESHOLD', '0.3'))

# LLM Configuration for debate
EMERGENT_LLM_KEY = os.environ.get('EMERGENT_LLM_KEY', '')
LLM_MODEL = os.environ.get('LLM_MODEL', 'gpt-5.1')
LLM_PROVIDER = os.environ.get('LLM_PROVIDER', 'openai')

# LLM API Configuration (for proxy endpoints)
# Default provider and model
DEFAULT_LLM_PROVIDER = os.environ.get('DEFAULT_LLM_PROVIDER', 'mistral')
DEFAULT_LLM_MODEL = os.environ.get('DEFAULT_LLM_MODEL', 'mistral-small-latest')

# API Keys for cloud providers
GROQ_API_KEY = os.environ.get('GROQ_API_KEY', '')
GEMINI_API_KEY = os.environ.get('GEMINI_API_KEY', '')
OPENROUTER_API_KEY = os.environ.get('OPENROUTER_API_KEY', '')
MISTRAL_API_KEY = os.environ.get('MISTRAL_API_KEY', '')

# Available models per provider (for frontend selection)
AVAILABLE_MODELS = {
    'ollama': [
        {'value': 'llama3.2', 'label': 'Llama 3.2'},
        {'value': 'llama3', 'label': 'Llama 3'},
        {'value': 'mistral', 'label': 'Mistral'},
    ],
    'groq': [
        {'value': 'llama-3.1-8b-instant', 'label': 'Llama 3.1 8B (Fastest)'},
        {'value': 'llama-3.1-70b-versatile', 'label': 'Llama 3.1 70B'},
        {'value': 'mixtral-8x7b-32768', 'label': 'Mixtral 8x7B'},
        {'value': 'gemma-7b-it', 'label': 'Gemma 7B'},
    ],
    'gemini': [
        {'value': 'gemini-2.5-flash', 'label': 'Gemini 2.5 Flash (Fast)'},
      
    ],
    'openrouter': [
        {'value': 'arcee-ai/trinity-mini:free', 'label': 'Trinity Mini (Free) - Arcee AI'},
        {'value': 'meta-llama/llama-3.1-8b-instruct:free', 'label': 'Llama 3.1 8B (Free)'},
        {'value': 'mistralai/mistral-7b-instruct:free', 'label': 'Mistral 7B (Free)'},
        {'value': 'google/gemma-7b-it:free', 'label': 'Gemma 7B (Free)'},
        {'value': 'meta-llama/llama-3.1-70b-instruct', 'label': 'Llama 3.1 70B'},
    ],
    'mistral': [
        {'value': 'mistral-small-latest', 'label': 'Mistral Small (Latest)'},
        {'value': 'mistral-medium-latest', 'label': 'Mistral Medium (Latest)'},
        {'value': 'mistral-large-latest', 'label': 'Mistral Large (Latest)'},
        {'value': 'pixtral-12b-2409', 'label': 'Pixtral 12B (Multimodal)'},
        {'value': 'mistral-tiny', 'label': 'Mistral Tiny (Fast)'},
    ]
}

# Logging
LOG_LEVEL = os.environ.get('LOG_LEVEL', 'INFO')
LOG_FILE = ROOT_DIR / 'logs' / 'app.log'
LOG_FILE.parent.mkdir(exist_ok=True, parents=True)

# CORS
CORS_ORIGINS = os.environ.get('CORS_ORIGINS', '*').split(',')
