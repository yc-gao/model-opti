from .pass_registry import add_optimizer, find_optimizer, list_optimizers, apply_optimizers

from . import fix_empty_name
from . import infer_shape
from . import eliminate_cast
from . import eliminate_tensor_quantize
from . import eliminate_identity
from . import eliminate_shape
from . import eliminate_deadend
from . import fuse_conv_constmul
from . import fuse_bn_into_conv
from . import fuse_matmul_add_into_gemm
from . import convert_1x1conv_to_matmul
from . import topo_sort
