import logging

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from starlette.exceptions import HTTPException as StarletteHTTPException

log = logging.getLogger(__name__)


class AppError(Exception):
    """Error that maps to the SPEC section 5 error format."""

    def __init__(self, code: str, message: str, status: int) -> None:
        super().__init__(message)
        self.code = code
        self.message = message
        self.status = status


def unauthorized(message: str = "Please log in again.") -> AppError:
    return AppError("unauthorized", message, 401)


def not_found(message: str = "We couldn't find that.") -> AppError:
    return AppError("not_found", message, 404)


def file_too_large() -> AppError:
    return AppError("file_too_large", "That file is larger than 5 MB.", 413)


def unsupported_file_type() -> AppError:
    return AppError("unsupported_file_type", "Please upload a PDF or a .txt file.", 415)


def document_unreadable() -> AppError:
    return AppError(
        "document_unreadable",
        "We couldn't find any text in this PDF. It may be a scanned image.",
        422,
    )


def document_too_long(message: str = "This document is longer than 20 pages.") -> AppError:
    return AppError("document_too_long", message, 422)


def answer_too_long() -> AppError:
    return AppError("answer_too_long", "The answer is longer than 600 words.", 422)


def validation_error(message: str) -> AppError:
    return AppError("validation_error", message, 422)


def _body(code: str, message: str, status: int) -> JSONResponse:
    return JSONResponse(status_code=status, content={"error": {"code": code, "message": message}})


def register_error_handlers(app: FastAPI) -> None:
    @app.exception_handler(AppError)
    async def _app_error(_: Request, exc: AppError) -> JSONResponse:
        return _body(exc.code, exc.message, exc.status)

    @app.exception_handler(RequestValidationError)
    async def _validation(_: Request, exc: RequestValidationError) -> JSONResponse:
        first = exc.errors()[0] if exc.errors() else {}
        loc = ".".join(str(p) for p in first.get("loc", []) if p != "body")
        msg = f"{loc}: {first.get('msg', 'invalid input')}" if loc else "Invalid request."
        return _body("validation_error", msg, 422)

    @app.exception_handler(StarletteHTTPException)
    async def _http(_: Request, exc: StarletteHTTPException) -> JSONResponse:
        if exc.status_code == 404:
            return _body("not_found", "We couldn't find that.", 404)
        if exc.status_code == 401:
            return _body("unauthorized", "Please log in again.", 401)
        return _body("internal_error", "Something went wrong on our side.", exc.status_code)

    @app.exception_handler(Exception)
    async def _unhandled(_: Request, exc: Exception) -> JSONResponse:
        log.exception("unhandled error", exc_info=exc)
        return _body("internal_error", "Something went wrong on our side.", 500)
