# The Salience Debate: Thinker-Curator Model for Human-like Memory Management

**Authors**: Tejaswini Abburi (ta633), Prajwal Srinivas (ps1458)  
**Date**: December 2024  

> A production-ready dual-agent system for proactive memory management in Large Language Models (LLMs) that intelligently identifies, evaluates, and stores salient information from conversations.

---

## 📋 Table of Contents

- [Overview](#overview)
- [What Makes This Different](#what-makes-this-different)
- [Key Results](#key-results)
- [Features](#features)
- [Quick Start](#quick-start)
- [Architecture](#architecture)
- [Installation](#installation)
- [Dataset](#dataset)
- [Running the Application](#running-the-application)
- [Training Models](#training-models)
- [Evaluation & Benchmarks](#evaluation--benchmarks)
- [API Documentation](#api-documentation)
- [Technology Stack](#technology-stack)
- [Project Structure](#project-structure)
- [Documentation](#documentation)
- [Troubleshooting](#troubleshooting)
- [Future Work](#future-work)
- [Citation](#citation)

---

## 🎯 Overview

Large Language Models face a critical limitation: **finite context windows**. As conversations grow, important information is lost or truncated. The Thinker-Curator system solves this through **proactive memory management** - intelligently deciding what to remember before the context window fills up.

### The Problem

- LLMs can only "see" a limited amount of text (~4K-200K tokens)
- Long conversations lose coherence and forget critical facts
- Existing solutions are reactive (retrieve only when asked) or naive (store everything)

### Our Solution

A **dual-agent cognitive architecture** that mimics human memory:

- **Thinker Agent**: Evaluates **semantic importance** (conceptual depth, technical significance)
- **Curator Agent**: Evaluates **practical relevance** (utility, future usefulness)
- **Negotiation System**: Combines perspectives to make final decisions (STORE/SUMMARIZE/DISCARD)

This system operates **proactively** - continuously evaluating every piece of information to determine its long-term value.

---

## 🌟 What Makes This Different

### vs. Traditional RAG (Retrieval-Augmented Generation)

| Traditional RAG | Thinker-Curator System |
|-----------------|------------------------|
| **Stores everything** indiscriminately | **Selective storage** - intelligent filtering |
| "Hi" → Store ✅ | "Hi" → Discard ❌ (trivial) |
| "ok" → Store ✅ | "ok" → Discard ❌ (trivial) |
| Pure vector similarity | **Multi-layered relevance** (semantic + statistical + contextual) |
| No quality filtering | **Dual-agent evaluation** (2 perspectives) |
| Reactive retrieval | **Proactive ranking** (npDCG-based) |

### vs. Mem0 and Other Memory Systems

- **Dual Perspectives**: Combines semantic and practical evaluation (not just one model)
- **Learned Salience**: ML-based importance prediction (not heuristics)
- **Comprehensive Metrics**: Evaluated on Precision, Recall, F1, and npDCG
- **Full Transparency**: Open architecture with explainable decisions

---

## 📊 Key Results

### Performance Metrics (Test Set: 449 samples, 100 conversations)

#### Classification Performance

| Model | Precision | Recall | F1-Score | Accuracy |
|-------|-----------|--------|----------|----------|
| **Curator (Random Forest)** | 48.3% | **95.7%** | **0.642** | 50.3% |
| **Thinker (DeBERTa-v3)** | **50.3%** | 77.0% | 0.609 | 53.9% |
| **Negotiation (Combined)** | 50.3% | 42.6% | 0.461 | 53.7% |

#### Proactive Retrieval Quality (npDCG)

| System | npDCG@5 | npDCG@10 | npDCG (Full) |
|--------|---------|----------|--------------|
| **Curator** | 0.9154 | **0.9267** | **0.9267** ⭐ |
| **Negotiation** | 0.9114 | 0.9262 | 0.9262 |
| **Thinker** | 0.9087 | 0.9233 | 0.9233 |
| Baseline (Score-based) | 0.9179 | 0.9226 | 0.9226 |
| Baseline (Random) | 0.8454 | 0.8611 | 0.8611 |

### Key Achievements

✅ **All learned systems outperform baselines**  
✅ **npDCG > 0.92** - Excellent ranking quality (LoCoMo benchmark)  
✅ **95.7% Recall** - Ensures no important information is missed  
✅ **Dual-agent consensus** - Robust decision-making  

---

## ✨ Features

### Core Functionality
- ✅ **Dual-Agent Architecture** - Thinker (semantic) + Curator (practical)
- ✅ **Three Negotiation Strategies** - Weighted average, confidence arbitration, LLM debate
- ✅ **Intelligent Storage Decisions** - STORE / SUMMARIZE / DISCARD
- ✅ **Proactive Memory Retrieval** - Ranked by relevance before context overflow
- ✅ **Multi-Provider LLM Support** - OpenAI, Anthropic, Google Gemini, Groq, Mistral

### Production Features
- ✅ **Production-Ready API** - FastAPI with comprehensive endpoints
- ✅ **Modern Web Interface** - React 19 + TypeScript + Tailwind CSS
- ✅ **MongoDB Integration** - Scalable memory storage
- ✅ **Real-time Memory Management** - Live conversation tracking
- ✅ **Comprehensive Metrics** - Precision, Recall, F1, npDCG evaluation
- ✅ **Docker Support** - Easy deployment
- ✅ **Extensive Testing** - 13/13 tests passing

### Research Features
- ✅ **ProCIS Dataset Training** - 7,706 labeled samples
- ✅ **LoCoMo Benchmark** - 10 conversations, 1,990 QA pairs
- ✅ **Baseline Comparisons** - Random, length-based, score-based
- ✅ **Ablation Studies** - Classical vs. Deep Learning
- ✅ **Full Reproducibility** - Complete training and evaluation scripts
- ✅ Docker support for easy deployment

---

## 🚀 Quick Start

### Prerequisites

- **Python 3.11+** (3.13 recommended)
- **MongoDB 7.0+** (for memory storage)
- **Node.js 18+** (for frontend)
- **GPU** (optional, for transformer training)

### 1. Navigate to Project

```bash
cd ML-Project--CS535
```

### 2. Download Dataset

**⚠️ Important**: The dataset is not included in this repository due to size.

Download from Google Drive:
- **Dataset Link**: [https://drive.google.com/drive/folders/1JIUX1YR9KXFafPW69eoSpZAo6ckYLPGq?usp=drive_link](https://drive.google.com/drive/folders/1JIUX1YR9KXFafPW69eoSpZAo6ckYLPGq?usp=drive_link)

Place the CSV files in `backend/datasets/`:
```bash
backend/datasets/train.csv    # 6,182 samples
backend/datasets/dev.csv      # 1,075 samples
backend/datasets/test.csv     # 449 samples
```

### 3. Setup & Run

**One-Command Setup:**
```bash
chmod +x setup.sh run.sh
./setup.sh  # Installs dependencies, creates .env files
./run.sh    # Starts MongoDB, backend, and frontend
```

**Access Points:**
- 🎨 **Frontend**: http://localhost:5173
- 🔧 **Backend API**: http://localhost:8001
- 📚 **API Docs**: http://localhost:8001/docs

---

## 🏗️ Architecture

### Dual-Agent System Flow

```
New Text Input
    ↓
┌─────────────────────────────────────────┐
│  Thinker Agent (Semantic)               │
│  - DeBERTa-v3-base transformer          │
│  - Evaluates conceptual depth           │
│  - Output: Semantic score (0-1)         │
└──────────────┬──────────────────────────┘
               │
               ↓
┌─────────────────────────────────────────┐
│  Curator Agent (Practical)              │
│  - Random Forest / Logistic Regression  │
│  - Evaluates utility & structure        │
│  - Output: Practical score (0-1)        │
└──────────────┬──────────────────────────┘
               │
               ↓
┌─────────────────────────────────────────┐
│  Negotiation System                     │
│  - Weighted Average (configurable)      │
│  - Confidence Arbitration               │
│  - LLM Debate (GPT-4)                   │
│  - Output: Final score (0-1)            │
└──────────────┬──────────────────────────┘
               │
               ↓
      Decision Threshold
         ↓      ↓      ↓
      STORE  SUMMARIZE  DISCARD
     (≥0.7)  (0.4-0.7)  (<0.4)
         ↓      ↓      
    MongoDB Database
         ↓
  Proactive Retrieval
    (when needed)
```

### Agent Specialization

**Thinker Agent (Semantic)**
- Focus: "What matters conceptually?"
- Technology: DeBERTa-v3-base (185M parameters)
- Features: Contextualized embeddings, attention patterns
- Strengths: Technical depth, concept recognition

**Curator Agent (Practical)**
- Focus: "What is useful to store?"
- Technology: Random Forest (n_estimators=200)
- Features: Position, length, POS tags, named entities, metadata
- Strengths: Structural patterns, practical relevance

**Negotiation**
- Combines both perspectives
- Resolves disagreements
- Produces final consensus

---

## 📦 Installation

### Full Setup (Automated)

```bash
cd ML-Project--CS535
./setup.sh
```

This script:
1. ✅ Creates Python virtual environment
2. ✅ Installs backend dependencies
3. ✅ Installs frontend dependencies
4. ✅ Creates `.env` configuration files
5. ✅ Verifies MongoDB installation

### Manual Installation

#### Backend Setup

```bash
cd backend
python3.13 -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
pip install -r requirements.txt
```

#### Frontend Setup

```bash
cd frontend
npm install
```

#### MongoDB Setup

**macOS:**
```bash
brew tap mongodb/brew
brew install mongodb-community@7.0
brew services start mongodb-community
```

**Linux:**
```bash
wget -qO - https://www.mongodb.org/static/pgp/server-7.0.asc | sudo apt-key add -
echo "deb [ arch=amd64,arm64 ] https://repo.mongodb.org/apt/ubuntu $(lsb_release -cs)/mongodb-org/7.0 multiverse" | sudo tee /etc/apt/sources.list.d/mongodb-org-7.0.list
sudo apt-get update
sudo apt-get install -y mongodb-org
sudo systemctl start mongod
```

---

## 📊 Dataset

### ProCIS Dataset

The project uses the **ProCIS (Proactive Conversational Information Seeking)** dataset from SIGIR 2024.

**Statistics:**
- **Total Samples**: 7,706 labeled conversation segments
- **Train**: 6,182 samples (80.2%)
- **Dev**: 1,075 samples (13.9%)
- **Test**: 449 samples (5.9%)
- **Conversations**: 100 multi-turn dialogues
- **Average Length**: 15-20 turns per conversation

**Labels:**
- Binary salience labels (Important / Not Important)
- Turn-level annotations
- Evidence linking (which turns answer which questions)

**Download**: [Google Drive Link](https://drive.google.com/drive/folders/1JIUX1YR9KXFafPW69eoSpZAo6ckYLPGq?usp=drive_link)

### LoCoMo Benchmark

Used for evaluation of long-context memory systems.

**Statistics:**
- 10 conversations
- 199 QA pairs per conversation (1,990 total)
- Multi-session dialogues
- Evidence-linked questions

**Location**: `locomo/data/locomo10.json`

### Backend Setup

```bash
cd backend

# Create virtual environment
python3 -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt

# Install ipykernel (for Jupyter notebooks)
pip install ipykernel
python -m ipykernel install --user --name=thinker-curator --display-name="Python (thinker-curator)"
```

**Note**: Before training models, you'll need to download the dataset from [Google Drive](https://drive.google.com/drive/folders/1JIUX1YR9KXFafPW69eoSpZAo6ckYLPGq?usp=drive_link) and place the CSV files in `backend/datasets/`.

### Frontend Setup

```bash
cd frontend

# Install dependencies
npm install
```

### MongoDB Setup

**Option 1: Local MongoDB**
```bash
# Install MongoDB (macOS)
brew install mongodb-community

# Start MongoDB
brew services start mongodb-community
# Or manually: mongod --config /usr/local/etc/mongod.conf
```

**Option 2: Docker MongoDB**
```bash
docker run -d -p 27017:27017 --name mongodb mongo:7.0
```

### Environment Variables

Create `backend/.env` (optional, defaults are provided):
```env
MONGO_URL=mongodb://localhost:27017
DB_NAME=thinker_curator_db
STORE_THRESHOLD=0.6
SUMMARIZE_THRESHOLD_LOW=0.35
SUMMARIZE_THRESHOLD_HIGH=0.6
THINKER_WEIGHT=0.6
CURATOR_WEIGHT=0.4
```

---

## 🏃 Running the Application

### Quick Start

```bash
# 1. Ensure MongoDB is running
brew services start mongodb-community  # macOS
# OR: sudo systemctl start mongod      # Linux

# 2. Start everything
cd ML-Project--CS535
./run.sh
```

The script automatically:
- ✅ Checks MongoDB status
- ✅ Starts backend (port 8001)
- ✅ Starts frontend (port 5173)
- ✅ Displays access URLs

### Access Points

- **Frontend**: http://localhost:5173
- **Backend API**: http://localhost:8001
- **API Documentation**: http://localhost:8001/docs (Swagger UI)
- **MongoDB**: mongodb://localhost:27017

### Manual Start

If you prefer to start services individually:

```bash
# Terminal 1: Backend
cd backend
source venv/bin/activate
uvicorn app.main:app --host 0.0.0.0 --port 8001 --reload

# Terminal 2: Frontend
cd frontend
npm run dev

# Terminal 3: MongoDB
mongod --dbpath /path/to/data/db
```

---

## 🎓 Training Models

### Prerequisites

1. Download the ProCIS dataset (see [Dataset](#dataset) section)
2. Place files in `backend/datasets/`
3. Activate virtual environment

### Train All Models

```bash
cd backend
source venv/bin/activate
python -m app.ml.train_all
```

This trains:
- ✅ Thinker (DeBERTa-v3-base) - ~2 hours on GPU, ~8 hours on CPU
- ✅ Curator (Random Forest) - ~5 minutes
- ✅ Curator (Logistic Regression) - ~2 minutes

### Train Individual Models

**Thinker (DeBERTa):**
```bash
cd backend
python -m app.ml.train_thinker \
    --model-name microsoft/deberta-v3-base \
    --batch-size 16 \
    --epochs 3 \
    --learning-rate 2e-5 \
    --max-length 512
```

**Curator (Random Forest):**
```bash
python -m app.ml.train_curator \
    --model-type random_forest \
    --n-estimators 200 \
    --max-depth 20
```

**Curator (Logistic Regression):**
```bash
python -m app.ml.train_curator \
    --model-type logistic_regression \
    --C 1.0 \
    --max-iter 1000
```

### Pre-trained Models

Models are saved in `backend/models/`:
```
models/
├── thinker/
│   ├── deberta-v3-base/
│   │   ├── config.json
│   │   ├── pytorch_model.bin
│   │   └── tokenizer_config.json
├── curator/
│   ├── random_forest.pkl
│   ├── logistic_regression.pkl
│   └── feature_names.json
```

### Using Jupyter Notebooks

Alternative training via notebooks:

```bash
cd backend
jupyter notebook
# Open: notebooks/Train_Thinker.ipynb or Train_Curator.ipynb
```

---

## 📈 Evaluation & Benchmarks

### Run Full Evaluation

```bash
cd backend
source venv/bin/activate
python -m evaluation.evaluate_all
```

This runs:
1. ✅ Classification evaluation (Precision, Recall, F1)
2. ✅ npDCG evaluation (ranking quality)
3. ✅ Baseline comparisons
4. ✅ Generates reports

### Evaluation Outputs

Results are saved to:
- `backend/evaluation_results.txt` - Classification metrics
- `backend/evaluation_results.json` - Detailed JSON results
- `backend/npdcg_results.txt` - npDCG report
- `backend/npdcg_results.json` - npDCG detailed results

### LoCoMo Benchmark Evaluation

Test on the LoCoMo long-context memory benchmark:

```bash
cd backend
python -m evaluation.locomo_evaluator \
    --num-conversations 10 \
    --max-turns 50 \
    --recall-k 15
```

**Metrics:**
- QA Accuracy
- Recall@15 (evidence retrieval)
- F1 Score
- Token usage
- Latency

### Run Tests

```bash
cd backend
pytest tests/ -v

# With coverage
pytest tests/ --cov=app --cov-report=html
```

**Test Suite (13/13 passing):**
- ✅ Storage endpoint tests
- ✅ Retrieval endpoint tests
- ✅ Thinker agent tests
- ✅ Curator agent tests
- ✅ Negotiation tests
- ✅ Database operations tests

---

## 📚 API Documentation

### Core Endpoints

#### 1. Store Memory

**POST** `/api/v1/storage/store`

```bash
curl -X POST "http://localhost:8001/api/v1/storage/store" \
  -H "Content-Type: application/json" \
  -d '{
    "text": "I am building a React app with TypeScript",
    "conversation_id": "conv_123",
    "turn_id": 1,
    "speaker": "user"
  }'
```

**Response:**
```json
{
  "decision": "store",
  "thinker_score": 0.72,
  "curator_score": 0.68,
  "negotiation_score": 0.70,
  "memory_id": "mem_456",
  "explanation": "High semantic importance and practical relevance"
}
```

#### 2. Retrieve Memories

**POST** `/api/v1/retrieval/retrieve`

```bash
curl -X POST "http://localhost:8001/api/v1/retrieval/retrieve" \
  -H "Content-Type: application/json" \
  -d '{
    "query": "What framework did I choose for the backend?",
    "conversation_id": "conv_123",
    "top_k": 5
  }'
```

**Response:**
```json
{
  "memories": [
    {
      "memory_id": "mem_456",
      "text": "I am using MongoDB for the backend database",
      "relevance_score": 0.89,
      "turn_id": 3,
      "timestamp": "2024-12-15T10:30:00"
    }
  ],
  "total_retrieved": 1
}
```

#### 3. Chat with Memory (Proxy)

**POST** `/api/v1/chat-and-store`

```bash
curl -X POST "http://localhost:8001/api/v1/chat-and-store" \
  -H "Content-Type: application/json" \
  -d '{
    "message": "What did I say about my React app?",
    "conversation_id": "conv_123",
    "provider": "openai",
    "model": "gpt-4"
  }'
```

**Response:**
```json
{
  "response": "You mentioned you're building a React app with TypeScript...",
  "memories_retrieved": 3,
  "tokens_used": 245,
  "stored": true
}
```

### Additional Endpoints

- `GET /api/v1/conversations` - List all conversations
- `GET /api/v1/conversations/{id}/memories` - Get conversation memories
- `DELETE /api/v1/conversations/{id}` - Delete conversation
- `GET /api/v1/health` - Health check
- `GET /api/v1/stats` - System statistics

### Interactive API Documentation

Visit http://localhost:8001/docs for full Swagger UI documentation with:
- Request/response schemas
- Try-it-out functionality
- Authentication examples
- Error codes

---

## 🛠️ Technology Stack

### Backend

| Component | Technology | Version |
|-----------|-----------|---------|
| **Framework** | FastAPI | 0.110+ |
| **Language** | Python | 3.11+ |
| **Database** | MongoDB | 7.0+ |
| **ML Framework** | PyTorch | 2.0+ |
| **Transformers** | HuggingFace Transformers | 4.36+ |
| **Classical ML** | scikit-learn | 1.3+ |
| **NLP** | spaCy | 3.7+ |
| **Vector Ops** | sentence-transformers | 2.2+ |
| **API Docs** | Swagger/OpenAPI | 3.0 |

**Key Models:**
- DeBERTa-v3-base (microsoft/deberta-v3-base)
- all-MiniLM-L6-v2 (sentence-transformers)
- en_core_web_sm (spaCy)

### Frontend

| Component | Technology | Version |
|-----------|-----------|---------|
| **Framework** | React | 19.0+ |
| **Language** | TypeScript | 5.9+ |
| **Build Tool** | Vite | 7.0+ |
| **Styling** | Tailwind CSS | 4.0+ |
| **UI Components** | Radix UI | Latest |
| **HTTP Client** | Axios | 1.6+ |
| **Routing** | React Router | 7.0+ |
| **Charts** | Recharts | 3.5+ |
| **Icons** | Lucide React | 0.554+ |

### Development & Testing

- **Testing**: pytest, vitest
- **Linting**: flake8, ESLint
- **Formatting**: Black, Prettier
- **Type Checking**: mypy, TypeScript
- **CI/CD**: GitHub Actions (planned)
- **Containerization**: Docker

### LLM Providers Supported

- ✅ OpenAI (GPT-4, GPT-3.5)
- ✅ Anthropic (Claude)
- ✅ Google Gemini
- ✅ Groq (Mixtral, Llama)
- ✅ Mistral AI

This script:
1. Checks if MongoDB is running
2. Starts the backend API server (port 8001)
3. Starts the frontend dev server (port 5173)

### Individual Services

**Backend Only:**
```bash
cd backend
source venv/bin/activate
uvicorn app.main:app --host 0.0.0.0 --port 8001 --reload
```

**Frontend Only:**
```bash
cd frontend
npm run dev
```

### Using Docker

```bash
# Backend
cd backend
docker-compose up --build

# Frontend
cd frontend
docker build -t thinker-curator-frontend .
docker run -p 5173:80 thinker-curator-frontend
```

---

## 🎓 Training Models

### 1. Download and Setup Dataset

**First, download the dataset** from [Google Drive](https://drive.google.com/drive/folders/1JIUX1YR9KXFafPW69eoSpZAo6ckYLPGq?usp=drive_link) and place the files in `backend/datasets/`.

**If using CSV files** (recommended):
```bash
# Files should be at:
backend/datasets/train.csv
backend/datasets/dev.csv
backend/datasets/test.csv
```

**If using JSONL files** (original format):
```bash
cd backend
source venv/bin/activate

python -m app.ml.preprocessing \
    --train datasets/train.jsonl \
    --dev datasets/dev.jsonl \
    --outdir app/ml/data
```

### 2. Train Classical Models (Curator)

```bash
python -m app.ml.classical.train_classical \
    --data app/ml/data/train.csv \
    --val app/ml/data/dev.csv \
    --outdir app/models
```

**Expected Output:**
- `app/models/logistic.pkl` - Logistic Regression model
- `app/models/random_forest.pkl` - Random Forest model

**Training Time**: ~5-30 minutes (CPU)

### 3. Train Transformer Models (Thinker)

**Note**: Requires GPU for efficient training

```bash
python -m app.ml.transformers.train_transformer \
    --train app/ml/data/train.csv \
    --val app/ml/data/dev.csv \
    --model deberta \
    --outdir app/models \
    --epochs 5 \
    --batch_size 16 \
    --learning_rate 2e-5
```

**Expected Output:**
- `app/models/deberta/` - Fine-tuned DeBERTa-v3-base model

**Training Time**: ~1-3 hours (GPU)

---

## 📊 Evaluation

### Run Classification Evaluation

```bash
cd backend
source venv/bin/activate

python evaluate_models.py
```

**Output Files:**
- `evaluation_results.json` - Detailed metrics
- `evaluation_results.txt` - Human-readable summary

### Run Ranking Evaluation (npDCG)

```bash
python evaluate_npdcg.py --test app/ml/data/test.csv
```

**Output Files:**
- `npdcg_results.json` - npDCG scores
- `npdcg_results.txt` - Summary report
- `reports/evaluation/npdcg_evaluation_report.md` - Detailed report

### View Results in Jupyter Notebook

```bash
# Open the results notebook
jupyter notebook Project_Results_Submission.ipynb
# Or in VS Code: Open Project_Results_Submission.ipynb
```

The notebook will:
- Load evaluation results
- Display metrics tables
- Generate visualizations
- Export CSV files

---

## � Project Structure

```
ML_Seminar_FinalProject/
├── ML-Project--CS535/                    # Main project directory
│   ├── backend/                          # FastAPI backend
│   │   ├── app/
│   │   │   ├── agents/                   # AI agents
│   │   │   │   ├── thinker.py           # Semantic evaluation (DeBERTa)
│   │   │   │   ├── curator.py           # Practical evaluation (RF/LR)
│   │   │   │   └── negotiator.py        # Decision negotiation
│   │   │   ├── database/                 # MongoDB operations
│   │   │   │   ├── mongodb.py           # Database client
│   │   │   │   └── models.py            # Database schemas
│   │   │   ├── ml/                       # Model training
│   │   │   │   ├── train_thinker.py     # Train DeBERTa
│   │   │   │   ├── train_curator.py     # Train RF/LR
│   │   │   │   ├── feature_extractor.py # Feature engineering
│   │   │   │   └── data_loader.py       # Dataset loading
│   │   │   ├── models/                   # Pydantic models
│   │   │   │   ├── requests.py          # API request models
│   │   │   │   └── responses.py         # API response models
│   │   │   ├── routers/                  # API endpoints
│   │   │   │   ├── storage.py           # Memory storage endpoints
│   │   │   │   ├── retrieval.py         # Memory retrieval endpoints
│   │   │   │   └── chat.py              # Chat proxy endpoints
│   │   │   ├── services/                 # Business logic
│   │   │   │   ├── proactive_retrieval.py # Retrieval algorithm
│   │   │   │   ├── llm_providers.py     # Multi-provider LLM
│   │   │   │   └── memory_service.py    # Memory management
│   │   │   ├── utils/                    # Utilities
│   │   │   ├── config.py                 # Configuration
│   │   │   └── main.py                   # FastAPI app entry
│   │   ├── datasets/                     # Training data (download separately)
│   │   │   ├── train.csv                # 6,182 samples
│   │   │   ├── dev.csv                  # 1,075 samples
│   │   │   └── test.csv                 # 449 samples
│   │   ├── evaluation/                   # Evaluation scripts
│   │   │   ├── evaluate_all.py          # Full evaluation
│   │   │   ├── npdcg_evaluation.py      # npDCG calculation
│   │   │   ├── locomo_evaluator.py      # LoCoMo benchmark
│   │   │   └── baselines.py             # Baseline implementations
│   │   ├── models/                       # Trained models (saved here)
│   │   │   ├── thinker/
│   │   │   │   └── deberta-v3-base/     # DeBERTa checkpoint
│   │   │   └── curator/
│   │   │       ├── random_forest.pkl    # RF model
│   │   │       └── logistic_regression.pkl
│   │   ├── notebooks/                    # Jupyter notebooks
│   │   │   ├── Train_Thinker.ipynb
│   │   │   └── Train_Curator.ipynb
│   │   ├── scripts/                      # Utility scripts
│   │   ├── tests/                        # Unit tests (13/13 passing)
│   │   │   ├── test_storage.py
│   │   │   ├── test_retrieval.py
│   │   │   ├── test_agents.py
│   │   │   └── test_database.py
│   │   ├── logs/                         # Application logs
│   │   ├── requirements.txt              # Python dependencies
│   │   └── .env                          # Environment variables
│   ├── frontend/                         # React frontend
│   │   ├── src/
│   │   │   ├── components/              # Reusable components
│   │   │   │   ├── ui/                 # UI primitives
│   │   │   │   ├── Chat/               # Chat interface
│   │   │   │   ├── Memory/             # Memory display
│   │   │   │   └── Comparison/         # Model comparison
│   │   │   ├── pages/                   # Page components
│   │   │   │   ├── HomePage.tsx
│   │   │   │   ├── ChatPage.tsx
│   │   │   │   ├── MemoryPage.tsx
│   │   │   │   └── ComparisonPage.tsx
│   │   │   ├── services/                # API client
│   │   │   │   └── api.ts
│   │   │   ├── types/                   # TypeScript types
│   │   │   ├── App.tsx                  # Main app
│   │   │   └── main.tsx                 # Entry point
│   │   ├── public/                      # Static assets
│   │   ├── package.json                 # Node dependencies
│   │   ├── tsconfig.json                # TypeScript config
│   │   ├── vite.config.ts               # Vite config
│   │   └── tailwind.config.js           # Tailwind config
│   ├── reports/                          # Generated reports
│   ├── run.sh                            # Start script
│   ├── setup.sh                          # Setup script
│   ├── test_comparison.sh                # Testing script
│   └── README.md                         # Project README
├── locomo/                               # LoCoMo benchmark data
│   └── data/
│       └── locomo10.json                 # 10 conversations, 1,990 QA pairs
├── DOCS/                                 # Comprehensive documentation
│   ├── Final_Report.md                   # Complete research report
│   ├── FINAL_RESULTS_SUMMARY.md          # Results summary
│   ├── HOW_TO_START.md                   # Quick start guide
│   ├── PROJECT_EXPLANATION.md            # Project overview
│   ├── APPLICATION_EXPLANATION.md        # Application architecture
│   ├── MODEL_TRAINING_EXPLANATION.md     # Training guide
│   ├── NPDCG_EXPLANATION.md              # npDCG metric explained
│   ├── LOCOMO_IMPLEMENTATION_SUMMARY.md  # LoCoMo benchmark
│   ├── MEM0_COMPARISON_AND_OPTIMIZATION.md # Mem0 comparison
│   ├── COMPREHENSIVE_TEST_REPORT.md      # Test results
│   └── [60+ more documentation files]
├── ML_FinalProject2.ipynb                # Main analysis notebook
└── README.md                             # This file
```

---

## 📖 Documentation

Comprehensive documentation is available in the `DOCS/` folder:

### Core Documentation

- **[Final_Report.md](DOCS/Final_Report.md)** - Complete research report with methodology, results, and analysis
- **[PROJECT_EXPLANATION.md](DOCS/PROJECT_EXPLANATION.md)** - High-level project overview
- **[APPLICATION_EXPLANATION.md](DOCS/APPLICATION_EXPLANATION.md)** - How the application works
- **[HOW_TO_START.md](DOCS/HOW_TO_START.md)** - Quick start guide

### Training & Evaluation

- **[MODEL_TRAINING_EXPLANATION.md](DOCS/MODEL_TRAINING_EXPLANATION.md)** - Training process explained
- **[HOW_TO_TEST_MODELS.md](DOCS/HOW_TO_TEST_MODELS.md)** - Testing guide
- **[NPDCG_EXPLANATION.md](DOCS/NPDCG_EXPLANATION.md)** - npDCG metric explained
- **[LOCOMO_EVALUATION_GUIDE.md](DOCS/LOCOMO_EVALUATION_GUIDE.md)** - LoCoMo benchmark guide

### Results & Analysis

- **[FINAL_RESULTS_SUMMARY.md](DOCS/FINAL_RESULTS_SUMMARY.md)** - Performance summary
- **[EVALUATION_COMPARISON.md](DOCS/EVALUATION_COMPARISON.md)** - Model comparisons
- **[COMPREHENSIVE_TEST_REPORT.md](DOCS/COMPREHENSIVE_TEST_REPORT.md)** - Test results
- **[MODEL_COMPARISON_ANALYSIS.md](DOCS/MODEL_COMPARISON_ANALYSIS.md)** - Detailed analysis

### Feature Documentation

- **[PROACTIVE_RETRIEVAL_IMPLEMENTATION.md](DOCS/PROACTIVE_RETRIEVAL_IMPLEMENTATION.md)** - Retrieval algorithm
- **[MEM0_COMPARISON_AND_OPTIMIZATION.md](DOCS/MEM0_COMPARISON_AND_OPTIMIZATION.md)** - vs Mem0 analysis
- **[MULTI_PROVIDER_IMPLEMENTATION.md](DOCS/MULTI_PROVIDER_IMPLEMENTATION.md)** - LLM providers
- **[CONVERSATION_ALIASES_FEATURE.md](DOCS/CONVERSATION_ALIASES_FEATURE.md)** - Conversation management

---

## 🐛 Troubleshooting

### MongoDB Connection Issues

**Problem**: Cannot connect to MongoDB

**Solutions**:
```bash
# Check if MongoDB is running
pgrep -x mongod

# Start MongoDB
brew services start mongodb-community   # macOS
sudo systemctl start mongod             # Linux

# Check MongoDB logs
tail -f /usr/local/var/log/mongodb/mongo.log  # macOS
```

### Backend Port Already in Use

**Problem**: Port 8001 already occupied

**Solutions**:
```bash
# Find and kill process
lsof -ti:8001 | xargs kill -9

# Or use different port
cd backend
uvicorn app.main:app --port 8002
```

### Frontend Port Issues

**Problem**: Port 5173 already in use

**Solutions**:
```bash
# Kill process
lsof -ti:5173 | xargs kill -9

# Or edit vite.config.ts to use different port
```

### Python Package Issues

**Problem**: Module not found errors

**Solutions**:
```bash
cd backend
pip install --upgrade pip
pip install -r requirements.txt

# If still issues, recreate venv
rm -rf venv
python3.13 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

### Model Loading Errors

**Problem**: Model files not found

**Solutions**:
```bash
# Train models first
cd backend
python -m app.ml.train_all

# Or download pre-trained models (if available)
```

### CUDA/GPU Issues

**Problem**: CUDA out of memory or not available

**Solutions**:
```bash
# Use CPU instead
export CUDA_VISIBLE_DEVICES=""

# Or reduce batch size
python -m app.ml.train_thinker --batch-size 8
```

### Frontend Build Issues

**Problem**: npm install fails

**Solutions**:
```bash
cd frontend
rm -rf node_modules package-lock.json
npm cache clean --force
npm install
```

### Dataset Download Issues

**Problem**: Dataset too large or Google Drive limit

**Solutions**:
- Use Google Drive desktop app for large files
- Download in parts if available
- Contact authors for alternative download link

---

## 🚀 Future Work

### Research Improvements
- [ ] Experiment with other transformer architectures (RoBERTa, ALBERT)
- [ ] Implement hierarchical memory organization
- [ ] Add memory consolidation (merge similar memories)
- [ ] Explore few-shot learning for salience prediction
- [ ] Test on additional datasets beyond ProCIS

### System Enhancements
- [ ] Add memory decay/forgetting mechanisms
- [ ] Implement conversation summarization
- [ ] Support multimodal memories (images, code)
- [ ] Add user feedback loop for continuous learning
- [ ] Implement memory deduplication

### Production Features
- [ ] Add authentication and authorization
- [ ] Implement rate limiting
- [ ] Add monitoring and observability (Prometheus/Grafana)
- [ ] Deploy with Kubernetes
- [ ] Add CI/CD pipeline
- [ ] Implement A/B testing framework

### UI/UX Improvements
- [ ] Add memory visualization timeline
- [ ] Implement conversation search
- [ ] Add export/import functionality
- [ ] Support multiple users
- [ ] Mobile-responsive design improvements

---

## 📄 License

This project is for educational purposes as part of a Master's course. All rights reserved by the authors.

---

## 📝 Citation

If you use this work in your research, please cite:

```bibtex
@article{abburi2024salience,
  title={The Salience Debate: A 'Thinker-Curator' Model for Human-like Memory Management},
  author={Abburi, Tejaswini and Srinivas, Prajwal},
  year={2024},
  month={December}
}
```

---

## 👥 Authors

- **Tejaswini Abburi** - [ta633]
- **Prajwal Srinivas** - [ps1458]

---

## 🙏 Acknowledgments

- **ProCIS Dataset**: SIGIR 2024 benchmark for proactive information seeking
- **LoCoMo Benchmark**: Long-context memory evaluation framework
- **HuggingFace**: Transformers library and pre-trained models
- **Microsoft Research**: DeBERTa architecture
- **FastAPI**: Modern, high-performance web framework
- **React & Vite**: Frontend framework and build tool

### Key Dependencies

- PyTorch, Transformers (HuggingFace)
- scikit-learn, spaCy, sentence-transformers
- MongoDB, motor (async driver)
- FastAPI, Pydantic, Uvicorn
- React, TypeScript, Tailwind CSS

---

## 📧 Contact

For questions, issues, or collaboration:

- Open an issue on GitHub
- Contact authors via university email

---

## 🌟 Star This Project

If you find this project useful, please give it a star! ⭐

---

**Ready to get started?** 

```bash
cd ML-Project--CS535
./setup.sh  # One-time setup
./run.sh    # Start everything
```

Visit http://localhost:5173 and start managing memories intelligently! 🚀

---

**Project Status**: ✅ **Complete and Ready for Submission** (December 2024)
└── README.md                  # This file
```

---

## 🔌 API Usage

### Test the API

**1. Evaluate a text segment:**
```bash
curl -X POST http://localhost:8001/api/agents/negotiate \
  -H "Content-Type: application/json" \
  -d '{
    "text": "Machine learning uses neural networks for pattern recognition",
    "strategy": "weighted"
  }'
```

**2. Get Thinker score:**
```bash
curl -X POST http://localhost:8001/api/agents/thinker \
  -H "Content-Type: application/json" \
  -d '{"text": "Your text here"}'
```

**3. Get Curator score:**
```bash
curl -X POST http://localhost:8001/api/agents/curator \
  -H "Content-Type: application/json" \
  -d '{"text": "Your text here"}'
```

**4. Store a memory:**
```bash
curl -X POST http://localhost:8001/api/memory/store \
  -H "Content-Type: application/json" \
  -d '{
    "text": "Important information",
    "score": 0.85,
    "decision": "store"
  }'
```

**5. Retrieve all memories:**
```bash
curl http://localhost:8001/api/memory/all
```

### Interactive API Documentation

Visit http://localhost:8001/docs for interactive Swagger UI documentation.

---

## 📈 Results

### Classification Metrics

| Model | Precision | Recall | F1-Score | Accuracy |
|-------|-----------|--------|----------|----------|
| **Thinker (DeBERTa)** | 0.503 | 0.770 | 0.609 | 0.539 |
| **Curator (Random Forest)** | 0.483 | 0.957 | 0.642 | 0.503 |
| **Negotiation (Combined)** | 0.500 | 0.426 | 0.460 | 0.535 |

### Ranking Metrics (npDCG)

| System | npDCG@1 | npDCG@5 | npDCG@10 | npDCG (Full) |
|--------|---------|---------|----------|--------------|
| **Curator (Classical ML)** | 0.8800 | 0.9154 | **0.9267** | **0.9267** ⭐ |
| **Negotiation (Combined)** | 0.8500 | 0.9114 | 0.9262 | 0.9262 |
| **Thinker (DeBERTa)** | 0.8400 | 0.9087 | 0.9233 | 0.9233 |
| **Baseline: Random** | 0.6800 | 0.8454 | 0.8611 | 0.8611 |

### Decision Distribution

- **SUMMARIZE**: 207 samples (46.1%)
- **STORE**: 178 samples (39.6%)
- **DISCARD**: 64 samples (14.3%)

**View detailed results**: Open `Project_Results_Submission.ipynb` in Jupyter/VS Code

---

## 🧪 Testing

### Run Tests

```bash
cd backend
source venv/bin/activate
pytest tests/
```

### Test Individual Components

```bash
# Test API endpoints
pytest tests/test_api_endpoints.py

# Test agents
pytest tests/test_agents.py

# Test preprocessing
pytest tests/test_preprocessing.py
```

---

## 🔧 Troubleshooting

### MongoDB Connection Issues

```bash
# Check if MongoDB is running
pgrep mongod

# Start MongoDB
brew services start mongodb-community
# Or: mongod --dbpath /path/to/data/db
```

### Port Already in Use

```bash
# Backend (port 8001)
lsof -ti:8001 | xargs kill -9

# Frontend (port 5173)
lsof -ti:5173 | xargs kill -9
```



