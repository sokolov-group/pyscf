# Copyright 2014-2022 The PySCF Developers. All Rights Reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
#

"""Contraction backends for batched periodic ADC kernels.

The scheduler and HDF5 readers own host arrays. A backend receives explicit
einsum labels and arrays and returns a host array in the requested order.
Keeping that boundary separate allows later device-specific implementations.
"""

from functools import lru_cache

import numpy as np


def _numpy(equation, *arrays):
    """Contract host arrays, planning the path for three or more operands.
    """
    return np.einsum(equation, *arrays, optimize=len(arrays) > 2)


@lru_cache(maxsize=2)
def get_contract(name):
    """Select a contraction callable and cache it by backend name.

    Args:
        name (str): 'numpy' or 'opt_einsum'. The latter is imported on use.

    Returns:
        callable: Accepts an einsum equation followed by host arrays.

    Raises:
        ValueError: The backend name is unknown.
        ImportError: The selected optional package is unavailable.
    """
    if name == 'numpy':
        return _numpy
    if name == 'opt_einsum':
        from opt_einsum import contract
        return contract
    raise ValueError("tensor_backend must be 'numpy' or 'opt_einsum'.")
