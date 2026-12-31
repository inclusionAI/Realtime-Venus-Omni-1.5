"""Load the OmniInteract speech scorer with the shared Transformers release."""
from inspect import Parameter, signature

from transformers.utils import generic

decorator = generic.check_model_inputs
parameter = signature(decorator).parameters.get("func")

if parameter is not None and parameter.default is Parameter.empty:
    # Qwen-ASR uses @check_model_inputs(). Transformers 4.57.1 implements
    # its default behavior as a direct decorator.
    def check_model_inputs(func=None):
        return decorator if func is None else decorator(func)

    generic.check_model_inputs = check_model_inputs
    try:
        from qwen_asr import Qwen3ASRModel, Qwen3ForcedAligner
    finally:
        generic.check_model_inputs = decorator
else:
    from qwen_asr import Qwen3ASRModel, Qwen3ForcedAligner

__all__ = ["Qwen3ASRModel", "Qwen3ForcedAligner"]
