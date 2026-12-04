"""rumi: a cognitive architecture modeled on how humans think.

See docs/ARCHITECTURE.md for how each module maps onto human cognition.
"""

from .mind import Mind, Response
from .backends import Backend, AnthropicBackend, OllamaBackend, OpenAICompatibleBackend, ScriptedBackend
from .stream import Stream, Thought

__all__ = ["Mind", "Response", "Backend", "AnthropicBackend", "OllamaBackend", "OpenAICompatibleBackend", "ScriptedBackend", "Stream", "Thought"]
__version__ = "0.2.0"
