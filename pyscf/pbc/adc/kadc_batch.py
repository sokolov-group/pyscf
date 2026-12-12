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
# Author: Samragni Banerjee <samragnibanerjee4@gmail.com>
#         Alexander Sokolov <alexander.y.sokolov@gmail.com>
#

"""Memory-bounded contractions over batches of momentum assignments."""

from functools import lru_cache

import numpy as np

from pyscf import lib
from pyscf.pbc.adc.lib import _conjugations, _constraints, _SIGNATURES


def gather(context, name, indices):
    """Read a batch from memory, a disk dataset or lazy DF blocks.

    Args:
        context: MomentumContractions holding amplitudes and MO integrals.
        name (str): Tensor key such as 'ovov'.
        indices (tuple): One index array per independent momentum axis.
            Entries at the same position select one block together.

    Returns:
        ndarray: Blocks in request order with a leading batch axis.
    """
    if name in context.data:
        array = context.data[name]
    else:
        array = getattr(context.eris, name, None)
    if array is not None:
        if isinstance(array, np.ndarray):
            return array[indices]
        if array.nbytes <= context._cache_limit // 3:
            dense = context._cached(('dense', name), lambda: np.asarray(array))
            return dense[indices]
    return np.stack([context._block(name, k) for k in zip(*indices)])


@lru_cache(maxsize=1024)
def _plan(equation, names, shift):
    """Eliminate unit coefficients, branching only on free mesh indices.

    Args:
        equation (str): Orbital contraction with explicit output labels.
        names (tuple): Operand names used to assign momentum signs.
        shift (int): External transfer index.

    Returns:
        tuple: Free labels, substitutions for dependent labels and
        residual conservation checks, in evaluation order.
    """
    inputs, output = equation.split('->')
    constraints = _constraints(equation, names, shift)
    unknown = set(inputs.replace(',', '')) - set(output)
    # The third-order singles matrix has two independent particle-hole
    # pairs. Its two-index terms are diagonal in the spectator momentum.
    free = list('IL' if output == 'IDLA' else output[:-1])
    steps = []
    checks = list(constraints)
    while unknown:
        for coeff, rhs in checks:
            missing = unknown.intersection(coeff)
            if len(missing) != 1:
                continue
            label, = missing
            if abs(coeff[label]) == 1:
                terms = [(k, c) for k, c in coeff.items() if k != label]
                steps.append((label, coeff[label], rhs, terms))
                checks.remove((coeff, rhs))
                break
        else:
            label = max(sorted(unknown),
                        key=lambda x: sum(x in c for c, _ in checks))
            free.append(label)
        unknown.remove(label)
    return free, steps, checks


def _assignments(context, equation, names, chunk, matrix):
    """Evaluate a symbolic plan on bounded slices of the free-index grid.

    Args:
        context: Mesh addition and inverse tables for one transfer.
        equation (str): Orbital contraction in einsum notation.
        names (tuple): Operand keys in contraction order.
        chunk (int): Maximum number of candidate assignments per batch.
        matrix (bool): Select singles matrix axes instead of response axes.

    Yields:
        tuple: Output row indices and a mapping from orbital labels to
        momentum arrays. Different internal sums can target the same row.
    """
    free, steps, checks = _plan(equation, names, context.kshift)
    output = equation.split('->')[1]
    ka_by_ki, _, fourth = context.adc._momentum_maps(context.kshift)
    nkpts = context.nkpts
    size = nkpts**len(free)
    for start in range(0, size, chunk):
        flat = np.arange(start, min(start + chunk, size))
        grid = np.unravel_index(flat, (nkpts,) * len(free))
        mesh = dict(zip(free, grid))
        if matrix:
            # IL and DA use the same external momentum on both sides.
            if output == 'IDLA':
                mesh['D'], mesh['A'] = ka_by_ki[grid[0]], ka_by_ki[grid[1]]
            else:
                index = ka_by_ki[grid[0]] if output == 'DA' else grid[0]
                mesh[output[0]] = mesh[output[1]] = index
        elif len(output) == 2:
            mesh[output[-1]] = ka_by_ki[grid[0]]
        else:
            mesh[output[-1]] = fourth[grid[0], grid[2], grid[1]]
        for label, sign, rhs, terms in steps:
            total = context._sum((mesh[x], c) for x, c in terms)
            value = context.add[rhs, context.neg[total]]
            mesh[label] = value if sign > 0 else context.neg[value]
        valid = np.ones(len(flat), dtype=bool)
        for coeff, rhs in checks:
            total = context._sum((mesh[x], c) for x, c in coeff.items())
            valid &= total == rhs
        if valid.any():
            axes = len(output) - 1
            if matrix:
                axes = 2 if output == 'IDLA' else 1
            rows = tuple(x[valid] for x in grid[:axes])
            momenta = {
                label: np.broadcast_to(values, valid.shape)[valid]
                for label, values in mesh.items()
            }
            yield rows, momenta


def _stream(context, term, target, signs):
    """Use the scalar momentum planner when a batch cannot fit."""
    ka_by_ki, _, fourth = context.adc._momentum_maps(context.kshift)
    output = term[1].split('->')[1]
    for indices in np.ndindex((context.nkpts,) * (len(output) - 1)):
        if len(indices) == 1:
            last = ka_by_ki[indices[0]]
        else:
            ki, kj, kc = indices
            last = fourth[ki, kc, kj]
        fixed = dict(zip(output, (*indices, last)))
        value = context.contract(term, fixed, signs)
        if value is not None:
            target[indices] += value


def accumulate(context, terms, target, doubles=False):
    """Sum response terms, reducing repeated external momenta in place.

    Args:
        context: Tensor sources and momentum maps for one EE transfer.
        terms: Iterable of coefficient, equation and operand-name triples.
        target (ndarray): Singles or doubles sigma block updated in place.
        doubles (bool): Use two hole and two particle labels if True.
    """
    signs = (1, 1, -1, -1) if doubles else (1, -1)
    _accumulate(context, terms, target, signs, matrix=False)


def singles_matrix(context, terms, matrix):
    """Accumulate the full and spectator-diagonal ADC(3) singles terms.

    Args:
        context: MomentumContractions for the selected transfer.
        terms: Reusable collection of ADC(3) singles contractions.
        matrix (ndarray): Output with axes (ki, kl, i, d, l, a).

    Notes:
        IDLA couples two particle-hole pairs. IL leaves the particle
        unchanged and DA leaves the hole unchanged. Those contributions
        enter diagonal slices of the corresponding spectator orbital.
    """
    adc = context.adc
    nkpts, nocc, nvir = adc.nkpts, adc.nocc, adc.nvir
    occupied = np.zeros((nkpts, nocc, nocc), dtype=matrix.dtype)
    virtual = np.zeros((nkpts, nvir, nvir), dtype=matrix.dtype)
    for output, dest, signs in (
            ('IDLA', matrix, (1, -1, -1, 1)),
            ('IL', occupied, (1, -1)), ('DA', virtual, (-1, 1))):
        group = (t for t in terms if t[1].endswith('->' + output))
        _accumulate(context, group, dest, signs, matrix=True)
    for ki in range(nkpts):
        block = matrix[ki, ki]
        occ_view = np.einsum('IDLD->ILD', block)
        vir_view = np.einsum('IDIA->IDA', block)
        occ_view += occupied[ki, :, :, None]
        vir_view += virtual[ki]


def _accumulate(context, terms, target, signs, matrix):
    """Contract momentum batches and scatter their contributions in place.

    The leading einsum label Z keeps momentum assignments independent.
    Repeated rows arise when several internal momenta give the same
    external indices. Using add.at preserves every contribution.

    Args:
        context: Tensor sources, backend and mesh arithmetic.
        terms: Coefficient, equation and operand-name triples.
        target (ndarray): Accumulator for matrix or response terms.
        signs (tuple): Momentum signs in output-label order.
        matrix (bool): Select the singles matrix momentum layout.
    """
    adc = context.adc
    contract = context.contract_batch
    available = min(64e6, (adc.max_memory - lib.current_memory()[0]) * 1e5)
    for term in terms:
        coefficient, equation, names = term
        if any(context.data.get(name, True) is None for name in names):
            continue
        # Allow for complex conjugates, intermediates and mesh indices.
        rank = max(len(_SIGNATURES[name]) for name in names)
        cost = 512 + 16 * (2 * len(names) + 4) * max(adc.nocc, adc.nvir)**rank
        chunk = int(available // cost)
        if chunk < 1 and not matrix:
            _stream(context, term, target, signs)
            continue
        chunk = max(1, min(chunk, adc.momentum_chunk_size or chunk))
        conjugate = _conjugations(equation, names, signs)
        inputs, output = equation.split('->')
        batched = 'Z' + inputs.replace(',', ',Z') + '->Z' + output
        batches = _assignments(context, equation, names, chunk, matrix)
        for rows, momenta in batches:
            operands = []
            for name, labels, conj in zip(names, inputs.split(','), conjugate):
                axes = 3 if len(labels) == 4 else 1
                indices = tuple(momenta[x] for x in labels[:axes])
                value = gather(context, name, indices)
                operands.append(value.conj() if conj else value)
            values = contract(batched, *operands)
            np.add.at(target, rows, coefficient * values)
