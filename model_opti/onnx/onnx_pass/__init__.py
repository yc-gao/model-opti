from .pass_registry import add_optimizer, find_optimizer, list_optimizers, apply_optimizers

from . import infer_shape
from . import convert_shape_to_initializer
from . import eliminate_cast
from . import eliminate_tensor_quantize
