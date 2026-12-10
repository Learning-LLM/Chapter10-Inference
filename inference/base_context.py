"""What the model sees of an inference step (Megatron's ``BaseInferenceContext``).

The model takes ``inference_context=None`` in ``forward`` and hands it down to
every attention layer, as Megatron does. ``None`` is training, and every path
is unchanged. A context is the state of one inference step: where each token's
keys and values go in the KV cache, and which cached keys each query attends
to. The dynamic context of phase 2 subclasses this.

This module imports nothing from ``model``, so the model can import it.
"""

from __future__ import annotations


class BaseInferenceContext:
    """Base class of the inference contexts passed through the model."""

    def is_static_batching(self) -> bool:
        return False

    def is_dynamic_batching(self) -> bool:
        return False
