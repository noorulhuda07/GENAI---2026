from __future__ import annotations

import logging
import os
import time
from datetime import datetime, timezone
from typing import Any
from uuid import uuid4

from pymongo import MongoClient
from pymongo.errors import PyMongoError


_logger = logging.getLogger(__name__)
_MAX_WRITE_ATTEMPTS = 3


class UsageLoggerError(RuntimeError):
    """Raised when the MongoDB usage logger cannot be initialized."""


class UsageLogger:
    def __init__(self) -> None:
        mongo_uri = os.getenv("MONGODB_URI", "").strip()
        if not mongo_uri:
            raise UsageLoggerError("MONGODB_URI is missing from .env.")

        self.client: MongoClient[dict[str, Any]] | None = MongoClient(
            mongo_uri,
            serverSelectionTimeoutMS=5000,
            connectTimeoutMS=5000,
            socketTimeoutMS=10000,
            retryWrites=True,
        )
        try:
            self.client.admin.command("ping")
        except PyMongoError as error:
            self.client.close()
            self.client = None
            raise UsageLoggerError(
                "Could not connect to MongoDB Atlas. Check the URI, database "
                "user permissions, network access list, and internet connection."
            ) from error

        self.collection = self.client["llm_monitoring"]["api_usage"]

    def log_call(self, record: dict[str, object]) -> bool:
        document = dict(record)
        request_id = str(document.get("request_id") or uuid4())
        document["request_id"] = request_id
        document["_id"] = request_id
        document["timestamp"] = datetime.now(timezone.utc)

        for attempt in range(_MAX_WRITE_ATTEMPTS):
            try:
                # The stable _id makes an uncertain write outcome safe to retry:
                # the same request replaces/upserts its one usage document.
                self.collection.replace_one(
                    {"_id": request_id},
                    document,
                    upsert=True,
                )
                return True
            except PyMongoError as error:
                _logger.warning(
                    "MongoDB usage write attempt %s/%s failed (%s).",
                    attempt + 1,
                    _MAX_WRITE_ATTEMPTS,
                    type(error).__name__,
                )
                if attempt + 1 < _MAX_WRITE_ATTEMPTS:
                    time.sleep(2**attempt)

        _logger.error(
            "Usage record %s could not be saved after %s attempts.",
            request_id,
            _MAX_WRITE_ATTEMPTS,
        )
        return False

    def close(self) -> None:
        if self.client is not None:
            self.client.close()
            self.client = None
