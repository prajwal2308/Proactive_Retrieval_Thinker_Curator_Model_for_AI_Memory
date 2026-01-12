#!/bin/bash

# Setup script for Thinker-Curator Proactive Memory System

set -e

echo "🚀 Setting up Thinker-Curator Proactive Memory System..."
echo ""

# Colors for output
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
NC='\033[0m' # No Color

# Check if MongoDB is running
echo "📦 Checking MongoDB..."
if ! pgrep -x "mongod" > /dev/null; then
    echo -e "${YELLOW}⚠️  MongoDB doesn't appear to be running.${NC}"
    echo "   Please start MongoDB with: mongod --dbpath /path/to/data/db"
    echo "   Or install MongoDB if not installed."
    echo ""
else
    echo -e "${GREEN}✅ MongoDB is running${NC}"
    echo ""
fi

# Backend setup
echo "🔧 Setting up backend..."
cd backend

# Create virtual environment if it doesn't exist
if [ ! -d "venv" ]; then
    echo "   Creating Python virtual environment..."
    python3 -m venv venv
fi

# Activate virtual environment
echo "   Activating virtual environment..."
source venv/bin/activate

# Install dependencies
echo "   Installing Python dependencies (this may take a few minutes)..."
pip install --upgrade pip
pip install -r requirements.txt

# Create .env file if it doesn't exist
if [ ! -f ".env" ]; then
    echo "   Creating .env file..."
    cat > .env << EOF
# MongoDB Configuration
MONGO_URL=mongodb://localhost:27017
DB_NAME=thinker_curator_db

# LLM Configuration (optional - only needed for LLM debate strategy)
# EMERGENT_LLM_KEY=your-key-here
LLM_MODEL=gpt-5.1
LLM_PROVIDER=openai

# Agent Configuration
STORE_THRESHOLD=0.7
SUMMARIZE_THRESHOLD_LOW=0.4
SUMMARIZE_THRESHOLD_HIGH=0.7

# Negotiation Weights
THINKER_WEIGHT=0.6
CURATOR_WEIGHT=0.4
CONFIDENCE_MARGIN_THRESHOLD=0.3

# CORS
CORS_ORIGINS=*

# Logging
LOG_LEVEL=INFO
EOF
    echo -e "${GREEN}✅ Created backend/.env${NC}"
else
    echo -e "${GREEN}✅ Backend .env already exists${NC}"
fi

cd ..

# Frontend setup
echo ""
echo "🎨 Setting up frontend..."
cd frontend

# Install dependencies
if [ ! -d "node_modules" ]; then
    echo "   Installing Node.js dependencies (this may take a few minutes)..."
    npm install
else
    echo "   Node modules already installed, skipping..."
fi

# Create .env file if it doesn't exist
if [ ! -f ".env" ]; then
    echo "   Creating .env file..."
    echo "VITE_API_BASE_URL=http://localhost:8001/api" > .env
    echo -e "${GREEN}✅ Created frontend/.env${NC}"
else
    echo -e "${GREEN}✅ Frontend .env already exists${NC}"
fi

cd ..

echo ""
echo -e "${GREEN}✅ Setup complete!${NC}"
echo ""
echo "📝 Next steps:"
echo "   1. Make sure MongoDB is running"
echo "   2. Run './run.sh' to start both backend and frontend"
echo "   Or run them separately:"
echo "      - Backend: cd backend && source venv/bin/activate && uvicorn app.main:app --host 0.0.0.0 --port 8001 --reload"
echo "      - Frontend: cd frontend && npm run dev"
echo ""

