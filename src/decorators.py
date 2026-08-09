"""Small reusable decorators for logging."""

import logging
from functools import wraps


def log_function(function):
    """Log when a function starts, completes, or fails."""
    @wraps(function)
    def wrapper(*args, **kwargs):
        logger = logging.getLogger(function.__module__)
        logger.info("Starting %s", function.__name__)
        try:
            result = function(*args, **kwargs)
        except Exception:
            logger.exception("Error in %s", function.__name__)
            raise
        logger.info("Completed %s", function.__name__)
        return result

    return wrapper
