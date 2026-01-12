"""Main FastAPI application for Thinker-Curator system"""
from fastapi import FastAPI, APIRouter
from fastapi.middleware.cors import CORSMiddleware
import logging
from pathlib import Path

from app.config import CORS_ORIGINS, LOG_LEVEL, LOG_FILE
from app.database.mongo import db_instance
from app.routers import salience, agents, memory, proactive_retrieval, llm_proxy, summaries, conversations

# Configure logging
logging.basicConfig(
    level=getattr(logging, LOG_LEVEL),
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler(LOG_FILE),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)

# Create FastAPI app
app = FastAPI(
    title="Thinker-Curator Proactive Memory System",
    description="Production-ready backend for ML-driven proactive memory management",
    version="1.0.0",
    docs_url="/docs",
    redoc_url="/redoc"
)

# Create API router with /api prefix
api_router = APIRouter(prefix="/api")

# Add CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=CORS_ORIGINS,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# Startup and shutdown events
@app.on_event("startup")
async def startup_event():
    """Initialize services on startup"""
    logger.info("Starting Thinker-Curator system...")
    try:
        await db_instance.connect()
        logger.info("Database connected")
    except Exception as e:
        logger.error(f"Failed to connect to database: {e}")
        # Continue without database - some endpoints will fail gracefully
    
    logger.info("System started successfully")


@app.on_event("shutdown")
async def shutdown_event():
    """Cleanup on shutdown"""
    logger.info("Shutting down Thinker-Curator system...")
    try:
        await db_instance.close()
        logger.info("Database connection closed")
    except Exception as e:
        logger.error(f"Error closing database: {e}")
    
    logger.info("System shut down")


# Root endpoint
@api_router.get("/")
async def root():
    """Root endpoint with system info"""
    return {
        "message": "Thinker-Curator Proactive Memory System",
        "version": "1.0.0",
        "status": "operational",
        "docs": "/docs",
        "endpoints": {
            "salience": "/api/salience",
            "agents": "/api/agents",
            "memory": "/api/memory",
            "proactive_retrieval": "/api/proactive",
            "llm_proxy": "/api/llm-proxy",
            "summaries": "/api/summaries",
            "conversations": "/api/conversations"
        }
    }


@api_router.get("/health")
async def health_check():
    """Health check endpoint"""
    try:
        # Check database
        if db_instance.client:
            await db_instance.client.admin.command('ping')
            db_status = "connected"
        else:
            db_status = "disconnected"
    except Exception as e:
        db_status = f"error: {str(e)}"
    
    return {
        "status": "healthy",
        "database": db_status
    }


# Include routers
api_router.include_router(salience.router)
api_router.include_router(agents.router)
api_router.include_router(memory.router)
api_router.include_router(proactive_retrieval.router)
api_router.include_router(llm_proxy.router)
api_router.include_router(summaries.router)
api_router.include_router(conversations.router)

# Mount API router
app.include_router(api_router)


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(
        "app.main:app",
        host="0.0.0.0",
        port=8001,
        reload=True,
        log_level="info"
    )
