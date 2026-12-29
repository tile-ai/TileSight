from typing import Optional
from typing import Sequence
from typing import Tuple
from typing import Union
import torch


class Tensor_Loc:
    def __init__(self, dtype: torch.dtype, loc: str, shape: Optional[Union[Sequence[int], torch.Size]] = None):
        self.dtype = dtype
        self.num_bytes = torch.empty((), dtype=dtype).element_size()
        self.loc = loc  # 'ddr' | 'smem' | 'reg'
        self.shape: Optional[Tuple[int, ...]] = tuple(shape) if shape is not None else None


class OpBytes:
    def __init__(self, input1: Tensor_Loc, input2: Optional[Tensor_Loc], output: Tensor_Loc):
        self.input1 = input1
        self.input2 = input2
        self.output = output

    def to_mem_levels(self):
        def encode(io: Tensor_Loc):
            if io.loc == 'ddr':
                code = [1, 1, 1]
            elif io.loc == 'smem':
                code = [0, 1, 1]
            elif io.loc == 'reg':
                code = [0, 0, 1]
            else:
                raise ValueError("loc must be one of 'ddr', 'smem', 'reg'")
            return code + [io.num_bytes]

        result = {
            'in1': encode(self.input1),
        }
        if self.input2 is not None:
            result['in2'] = encode(self.input2)
        result['out1'] = encode(self.output)
        return result
    
    def get_dtype_bytes(self):
        input2_bytes = self.input2.num_bytes if self.input2 is not None else None
        return self.input1.num_bytes, input2_bytes, self.output.num_bytes

    def get_shapes(self) -> Tuple[Optional[Tuple[int, ...]], Optional[Tuple[int, ...]], Optional[Tuple[int, ...]]]:
        input2_shape = self.input2.shape if self.input2 is not None else None
        return self.input1.shape, input2_shape, self.output.shape
