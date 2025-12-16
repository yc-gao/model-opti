from .pass_registry import add_optimizer, find_optimizer, list_optimizers, apply_optimizers

from . import infer_shape
from . import eliminate_cast
from . import eliminate_tensor_quantize
from . import eliminate_identity
from . import eliminate_shape
from . import eliminate_deadend
from . import fuse_conv_constmul