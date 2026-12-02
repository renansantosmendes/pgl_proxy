"""Domain errors raised by policies, services and repositories.

The error classes know nothing about HTTP. The controller layer maps each one
to a status code in ``app.api.error_handlers``.
"""


class ProxyError(Exception):
    """Base class of every error the proxy raises on purpose.

    Parameters
    ----------
    detail : str
        Human-readable message returned to the student.
    """


class InvalidRequestError(ProxyError):
    """The request body is malformed or breaks a field limit.

    Parameters
    ----------
    detail : str
        Human-readable message describing the invalid field.
    """


class RequestTooLargeError(ProxyError):
    """The request body is larger than the allowed size.

    Parameters
    ----------
    detail : str
        Human-readable message with the size limit.
    """


class AuthenticationError(ProxyError):
    """The bearer token is missing, malformed, invalid or expired.

    Parameters
    ----------
    detail : str
        Human-readable message telling the student how to fix the token.
    """


class AccessDeniedError(ProxyError):
    """The student is authenticated but may not use the requested resource.

    Parameters
    ----------
    detail : str
        Human-readable message explaining the denial, such as an inactive
        registration number or a model that is not on the allowlist.
    """


class QuotaExceededError(ProxyError):
    """The student has used up the request budget of the current window.

    Parameters
    ----------
    detail : str
        Human-readable message with the limit and the window length.
    """
