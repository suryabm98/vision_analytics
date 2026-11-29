import os
import sys
import asyncio

# Fix Windows "too many file descriptors in select()" limitation by using IOCP Proactor loop
if sys.platform == "win32":
    asyncio.set_event_loop_policy(asyncio.WindowsProactorEventLoopPolicy())
from contextlib import asynccontextmanager
from dotenv import load_dotenv, find_dotenv
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from starlette.middleware.trustedhost import TrustedHostMiddleware
from fastapi.responses import FileResponse
from colorama import init, Fore, Style

# 1. Database & Models
from app.database.database import Base, engine
import app.model.models  # SQLAlchemy discovers all model classes
from app.database.tenant_manager import init_common_db

# 2. Core Face Engine & Routers
from app.core.face_engine import face_engine
from app.router.stream_router import router as stream_router

init(autoreset=True)
load_dotenv(find_dotenv())


@asynccontextmanager
async def lifespan(app: FastAPI):
    # -------------------------------------------------------------
    # STEP 1: Auto-create new tables in DB without touching existing data
    # -------------------------------------------------------------
    try:
        Base.metadata.create_all(bind=engine)
        print(Fore.GREEN + Style.BRIGHT + "[DATABASE] Model tables checked & synced safely (IF NOT EXISTS)!")
    except Exception as e:
        print(Fore.YELLOW + f"[DATABASE WARN] Auto-create check: {e}")

    # -------------------------------------------------------------
    # STEP 2: Connect to Common DB and prepare 'tenant' table
    # -------------------------------------------------------------
    try:
        init_common_db()
        print(Fore.GREEN + Style.BRIGHT + "\n" + "=" * 60)
        print(Fore.GREEN + Style.BRIGHT + " COMMON DATABASE CONNECTED SUCCESSFULLY")
        print(Fore.GREEN + Style.BRIGHT + "=" * 60 + "\n")
    except Exception as e:
        print(Fore.RED + Style.BRIGHT + f"[CRITICAL] Common Database connection failed: {e}")
        raise e

    # -------------------------------------------------------------
    # STEP 3: Load InsightFace Model (Lazy-Loading: Tenants load on-demand)
    # -------------------------------------------------------------
    face_engine.load_model()
    try:
        # Background sync will only sync actively connected tenants in memory
        face_engine.start_background_sync(interval=10)
        print(Fore.GREEN + Style.BRIGHT + "[FACE ENGINE] Lazy-Loading Enabled: Only requested tenants will load into memory.")
    except Exception as e:
        print(Fore.YELLOW + f"[WARN] Background sync deferred: {e}")

    yield

    print(Fore.YELLOW + "[SHUTDOWN] Application shutting down cleanly.")


app = FastAPI(
    title="Vision Attend - Multi-Tenant Face Recognition Streaming Service",
    description="Multi-tenant face recognition attendance and streaming platform backed by Central Common DB.",
    version="2.1.0",
    lifespan=lifespan
)

# Middlewares
allowed_hosts = os.getenv("ALLOWED_HOSTS", "*").split(",")
app.add_middleware(TrustedHostMiddleware, allowed_hosts=allowed_hosts)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Include Stream Router
app.include_router(stream_router)

# Health Check Endpoint
@app.get("/health")
def health_check():
    return {"status": "ok", "service": "Vision Attend Multi-Tenant FastAPI"}

# Serve Frontend Portal directly to any connected Wi-Fi system
@app.get("/")
def home():
    html_path = os.path.abspath(os.path.join(os.path.dirname(__file__), "../../Frontend/index.html"))
    return FileResponse(html_path)


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("app.main:app", host="0.0.0.0", port=8002, reload=False)
