from __future__ import annotations


class ApiFault(Exception):
    def __init__(self, code: str, message: str, status: int = 400, retryable: bool = False) -> None:
        self.code, self.message, self.status, self.retryable = code, message, status, retryable
