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

"""Contraction backends and two-block vector views for periodic ADC.

The scheduler and HDF5 readers own host arrays. A backend receives explicit
einsum labels and arrays and returns a host array in the requested order.
Keeping that boundary separate allows later device-specific implementations.
"""

from functools import lru_cache

import numpy as np

from pyscf import lib


def einsum(subscripts, *operands, **kwargs):
    """Use PySCF's optimized path unless the caller supplies one."""
    kwargs.setdefault('optimize', True)
    return lib.einsum(subscripts, *operands, **kwargs)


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


def start_sigma(singles, trial, singles_shape, doubles_shape, dtype,
                *, zero_doubles=False):
    """Apply the singles block and expose views of a two-block response.

    Args:
        singles (ndarray): Square singles block at one external momentum
            or transfer. Its row count determines the packing boundary.
        trial (ndarray): Flat Davidson trial vector in C order.
        singles_shape, doubles_shape (tuple): Sector-specific tensor axes.
        dtype: Output dtype, including any required complex promotion.
        zero_doubles (bool): Clear the doubles output before accumulation.
            Leave False only when the caller overwrites every doubles row.

    Returns:
        tuple: Flat sigma, trial singles and doubles, then sigma singles
        and doubles. The last two arrays share storage with sigma. Treat
        the trial views as read-only. The caller adds sector-specific
        couplings and applies any overall sign.
    """
    split = singles.shape[0]
    sigma = np.empty(trial.size, dtype=dtype)
    r1 = trial[:split].reshape(singles_shape)
    r2 = trial[split:].reshape(doubles_shape)
    sigma1 = sigma[:split].reshape(singles_shape)
    sigma2 = sigma[split:].reshape(doubles_shape)
    np.matmul(singles, trial[:split], out=sigma[:split])
    if zero_doubles:
        sigma2.fill(0)
    return sigma, r1, r2, sigma1, sigma2
