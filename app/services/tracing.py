"""Send the Langfuse traces queued by the proxy before the function ends.

On a serverless platform the process can stop soon after the response, and
traces still waiting in the background queue would be lost. `flush_traces`
sends them. It blocks until they are delivered, so the routes call it after
the response is sent (as a background task), and the error paths call it in
a worker thread.
"""

from langfuse import get_client


def flush_traces() -> None:
    """Send every queued Langfuse trace and wait until the API accepts them.

    Example
    -------
    >>> flush_traces()  # no traces queued, so it returns at once
    """
    get_client().flush()
