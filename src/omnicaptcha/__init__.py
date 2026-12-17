"""Research toolkit for training and evaluating text-CAPTCHA recognizers."""

from omnicaptcha.families import FAMILIES, SECURIMAGE, CaptchaFamily, get_family
from omnicaptcha.metrics import Metrics, compute_metrics
from omnicaptcha.router import Detection, Router
from omnicaptcha.solver import CaptchaSolver, Prediction

__version__ = "0.1.0"

__all__ = [
    "FAMILIES",
    "SECURIMAGE",
    "CaptchaFamily",
    "CaptchaSolver",
    "Detection",
    "Metrics",
    "Prediction",
    "Router",
    "__version__",
    "compute_metrics",
    "get_family",
]
