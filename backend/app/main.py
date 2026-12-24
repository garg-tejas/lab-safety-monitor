import asyncio
import logging
import sys
from contextlib import asynccontextmanager

from fastapi import Depends, FastAPI
from fastapi.middleware.cors import CORSMiddleware


def configure_logging() -> None:
    """
    Set up logging for the application.

    Strategy:
    - Root logger: WARNING (keeps third-party noise quiet)
    - app.*        : INFO  (our own code is fully visible)
    - sqlalchemy.engine: WARNING — suppresses the per-query flood that
      comes from echo=True in DEBUG mode; real DB errors still surface
    - uvicorn.*    : leave at their own defaults
    """
    fmt = "%(asctime)s  %(levelname)-8s  %(name)s: %(message)s"
    handler = logging.StreamHandler(sys.stdout)
    handler.setFormatter(logging.Formatter(fmt, datefmt="%H:%M:%S"))

    root = logging.getLogger()
    root.setLevel(logging.WARNING)
    # Avoid duplicate handlers if uvicorn already added one
    if not any(isinstance(h, logging.StreamHandler) for h in root.handlers):
        root.addHandler(handler)

    # Our application code — fully visible
    logging.getLogger("app").setLevel(logging.INFO)

    # Silence SQLAlchemy per-query echo (errors/warnings still come through)
    logging.getLogger("sqlalchemy.engine").setLevel(logging.WARNING)
    logging.getLogger("sqlalchemy.pool").setLevel(logging.WARNING)

    # Keep uvicorn access / error logs at their natural level
    logging.getLogger("uvicorn.error").setLevel(logging.INFO)
    logging.getLogger("uvicorn.access").setLevel(logging.INFO)


# Configure logging before any application imports so that loggers
# created during module-level initialisation pick up the right level.
configure_logging()

from .api.routes import (
    events_router,
    persons_router,
    stats_router,
    stream_router,
    ws_router,
)
from .core.config import settings
from .core import database
from .core.database import init_db
from .core.security import require_access
from .ml.pipeline import get_pipeline
from .services.person_service import PersonService


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Startup and shutdown events."""
    # Startup
    print(f"Starting {settings.APP_NAME}...")
    await init_db()
    print("Database initialized")

    # Ensure directories exist
    settings.VIDEOS_DIR.mkdir(parents=True, exist_ok=True)
    settings.WEIGHTS_DIR.mkdir(parents=True, exist_ok=True)
    settings.SNAPSHOTS_DIR.mkdir(parents=True, exist_ok=True)

    try:
        pipeline = get_pipeline()
        async with database.async_session() as session:
            pipeline.load_known_persons(await PersonService(session).get_all_embeddings())
        await asyncio.to_thread(pipeline.initialize)
    except RuntimeError as exc:
        # Keep diagnostics/API available while inference is explicitly unavailable.
        logging.getLogger(__name__).error("Detection pipeline unavailable: %s", exc)

    yield

    # Shutdown
    print("Shutting down...")


app = FastAPI(
    title=settings.APP_NAME,
    description="AI-powered laboratory safety compliance monitoring system",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.CORS_ORIGINS,
    allow_methods=["GET", "POST", "PATCH", "DELETE"],
    allow_headers=["Content-Type", "X-API-Key"],
)

for router in (events_router, persons_router, stats_router, stream_router, ws_router):
    app.include_router(router, prefix="/api", dependencies=[Depends(require_access)])


@app.get("/")
async def root():
    """Root endpoint."""
    return {"name": settings.APP_NAME, "version": "1.0.0", "status": "running"}


@app.get("/health")
async def health_check():
    """Health check endpoint."""
    inference = get_pipeline().status()
    return {"status": "healthy" if inference["ready"] else "degraded", "inference": inference}
