import logging
import time
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, ConfigDict, Field

from api.app.predict import SpamPredictor
from api.app.config import LOG_LEVEL, MAX_TEXT_LENGTH
from starlette.responses import JSONResponse


from fastapi import Request
from slowapi import Limiter
from slowapi.errors import RateLimitExceeded
from slowapi.util import get_remote_address
from slowapi import _rate_limit_exceeded_handler


# Configure application logging
logging.basicConfig(
    level=getattr(logging, LOG_LEVEL, logging.INFO),
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)

logger = logging.getLogger(__name__)


def get_client_ip(request: Request) -> str:
    return request.headers.get(
        "X-Client-IP",
        get_remote_address(request),
    )


limiter = Limiter(key_func=get_client_ip)

predictor = SpamPredictor()


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load the model once when the API starts."""
    predictor.load()
    logger.info("model_loaded model=%s", predictor.model_name)
    yield
    logger.info("application_shutdown")


class RequestSizeLimitMiddleware:
    def __init__(self, app, max_body_size: int):
        self.app = app
        self.max_body_size = max_body_size

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        if scope["method"] != "POST" or scope["path"] != "/predict":
            await self.app(scope, receive, send)
            return

        headers = dict(scope.get("headers", []))
        content_length = headers.get(b"content-length")

        if content_length:
            try:
                if int(content_length) > self.max_body_size:
                    response = JSONResponse(
                        status_code=413,
                        content={"detail": "Request body too large."},
                    )
                    await response(scope, receive, send)
                    return
            except ValueError:
                response = JSONResponse(
                    status_code=400,
                    content={"detail": "Invalid Content-Length header."},
                )
                await response(scope, receive, send)
                return

        received_bytes = 0

        async def limited_receive():
            nonlocal received_bytes

            message = await receive()

            if message["type"] == "http.request":
                received_bytes += len(message.get("body", b""))

                if received_bytes > self.max_body_size:
                    raise RequestBodyTooLarge()

            return message

        try:
            await self.app(scope, limited_receive, send)

        except RequestBodyTooLarge:
            response = JSONResponse(
                status_code=413,
                content={"detail": "Request body too large."},
            )
            await response(scope, receive, send)


class RequestBodyTooLarge(Exception):
    pass


app = FastAPI(
    title="SMS Spam Classifier API",
    description="An ML-powered API for SMS spam detection.",
    version="1.0.0",
    lifespan=lifespan,
)

app.state.limiter = limiter

app.add_exception_handler(
    RateLimitExceeded,
    _rate_limit_exceeded_handler,
)

app.add_middleware(
    RequestSizeLimitMiddleware,
    max_body_size=16 * 1024,
)


class PredictionRequest(BaseModel):
    model_config = ConfigDict(
        extra="forbid",
        str_strip_whitespace=True,
    )

    message: str = Field(
        ...,
        min_length=1,
        max_length=MAX_TEXT_LENGTH,
        description="SMS message to classify",
    )


class PredictionResponse(BaseModel):
    prediction: str
    is_spam: bool
    decision_score: float


@app.get("/")
def root():
    return {
        "message": "SMS Spam Classifier API is running",
        "version": "1.0.0",
    }


@app.get("/health")
def health():
    return {
        "status": "healthy",
        "model_loaded": predictor.pipeline is not None,
    }


@app.post("/predict", response_model=PredictionResponse)
@limiter.limit("10/minute")
def predict_sms(
    request: Request,
    payload: PredictionRequest,
):
    start_time = time.perf_counter()

    try:
        result = predictor.predict(payload.message)

        duration_ms = (time.perf_counter() - start_time) * 1000

        logger.info(
            "prediction_completed prediction=%s decision_score=%.4f duration_ms=%.2f",
            result["prediction"],
            result["decision_score"],
            duration_ms,
        )

        return result

    except ValueError as error:
        logger.warning("prediction_rejected reason=%s", str(error))

        raise HTTPException(
            status_code=400,
            detail=str(error),
        ) from error

    except Exception:
        logger.exception("prediction_failed")

        raise HTTPException(
            status_code=500,
            detail="An internal prediction error occurred.",
        )
