"""rumi: a cognitive architecture modeled on how humans think.

See docs/ARCHITECTURE.md for how each module maps onto human cognition.
"""

from .mind import Mind, Response
from .backends import Backend, AnthropicBackend, ScriptedBackend

__all__ = ["Mind", "Response", "Backend", "AnthropicBackend", "ScriptedBackend"]
__version__ = "0.1.0"
