from routers.projects import router as projects_router
from routers.datasets import router as datasets_router
from routers.training import router as training_router
from routers.inference import router as inference_router
from routers.export import router as export_router
from routers.governance import router as governance_router
from routers.bi import router as bi_router
from routers.vision import router as vision_router
from routers.sdk import router as sdk_router

__all__ = [
    "projects_router",
    "datasets_router",
    "training_router",
    "inference_router",
    "export_router",
    "governance_router",
    "bi_router",
    "vision_router",
    "sdk_router",
]
