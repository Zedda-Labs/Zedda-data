class AutoSageError(Exception):
    """Base exception for AutoSage Python SDK."""


class AutoSageAPIError(AutoSageError):
    """Raised when the AutoSage Core Engine returns an error HTTP status."""

    def __init__(self, status_code: int, detail: object):
        self.status_code = status_code
        self.detail = detail
        super().__init__(f"AutoSage API {status_code}: {detail}")


class GovernanceGateError(AutoSageAPIError):
    """Raised when a model promotion is blocked by Production governance gates (HTTP 422)."""
