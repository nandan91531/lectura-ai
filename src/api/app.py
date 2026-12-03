import logging

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles

from src import config
from src.api.routes import router


def create_app() -> FastAPI:
    logging.basicConfig(
        level=getattr(logging, config.LOG_LEVEL.upper(), logging.INFO),
        format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )
    config.ensure_dirs()

    app = FastAPI(title=f"{config.APP_NAME} API", version=config.APP_VERSION)

    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    app.mount("/downloads", StaticFiles(directory=config.DOWNLOADS_DIR), name="downloads")
    app.include_router(router)
    return app


app = create_app()
