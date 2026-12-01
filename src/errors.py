"""The errors whose message a client may read (no dependencies: the gateway, the
workers and the bundled client all import it)."""


class InputError(ValueError):
    """An uploaded file or request value that cannot be used (malformed or unsupported).

    Its message is written for the client: the server returns it as it is and
    logs the request as a warning, without a failure dump. Raise it for any new
    rejection of a user's input; every other exception, a plain ``ValueError``
    included, is a failure of the server.

    It is a ``ValueError``, so existing handlers of that type still catch it.
    """


class GenerationError(RuntimeError):
    """The model produced no usable rig for a valid request.

    A failure of the server (logged as an error, with a dump), but one whose
    message is written for the client, so it must not carry paths or internals.
    """
