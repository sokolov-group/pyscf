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
# Author: Terrence Stahl <terrencestahl@gmail.com>
#         Ning-Yuan Chen <cny003@outlook.com>
#         Alexander Sokolov <alexander.y.sokolov@gmail.com>
#

"""Momentum conservation, orbital phases and cached ADC contractions."""

from collections import Counter, OrderedDict
from functools import lru_cache, partial
from itertools import product

import numpy as np

from pyscf import lib
from pyscf.pbc.adc.kadc_ao2mo import _ChemistsERIs


# Explicit optimize= arguments override the default for individual calls.
einsum = partial(lib.einsum, optimize=True)


def _numpy_einsum(equation, *arrays):
    """Plan NumPy contractions with three or more operands."""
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
        return _numpy_einsum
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
        singles_shape, doubles_shape (tuple): ADC-type-specific tensor axes.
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


def iter_kpoint_batches(nkpts, nindices, batch_size):
    """Enumerate independent k-point indices without building a full mesh.

    Yield one integer array per index. Entries at the same position form
    one assignment in C order. The contraction supplies any remaining
    momenta from momentum conservation. For example, two free indices on
    two k points give four pairs split across these two batches.

    >>> from pyscf.pbc.adc.kadc_momentum import iter_kpoint_batches
    >>> for ki, ka in iter_kpoint_batches(2, 2, 3):
    ...     print(ki.tolist(), ka.tolist())
    [0, 0, 1] [0, 1, 0]
    [1] [1]
    """
    shape = (nkpts,) * nindices
    size = nkpts ** nindices
    for start in range(0, size, batch_size):
        flat = np.arange(start, min(start + batch_size, size))
        yield np.unravel_index(flat, shape)


def build_sigma_contraction(adc, eris, shift, singles):
    """Prepare repeated IP or EA contractions at one external momentum.

    Reserve up to 20% of free memory for batches and 10% for cached
    integrals. Stream individual blocks if even one assignment exceeds
    the batch budget. The solver supplies the actual contraction kernels.

    The returned callable takes a packed trial vector. It returns the
    uncorrected product and views of the trial and result doubles so
    each ADC type can apply its finite-size correction and energy sign.
    """
    nkpts, nocc, nvir = adc.nkpts, adc.nocc, adc.nvir
    method = adc.method
    # Budget gathered orbital blocks, exchange partners and intermediates.
    block_size = adc.n_singles**2 * nocc * nvir
    if method != 'adc(2)':
        ladder_size = adc.n_singles**4
        block_size = max(block_size, nocc**2 * nvir**2, ladder_size)
    if method == 'adc(3)':
        block_size = max(block_size, nocc**3 * nvir, nocc * nvir**3)
    available = (adc.max_memory - lib.current_memory()[0]) * 1e6
    bytes_per_assignment = 512 + 16 * 24 * block_size
    batch_size = int(min(128e6, available * 0.2) // bytes_per_assignment)
    streaming = batch_size < 1
    if streaming:
        stream = adc._stream
    else:
        batch_size = min(batch_size, adc.momentum_chunk_size or batch_size)
        context = MomentumContractions(
            adc, eris, shift, t1=adc.t1 or (None, None),
            t2=adc.t2 or (None, None), cache_bytes=int(available * 0.1))
    singles_shape = adc.singles_shape
    doubles_shape = adc.doubles_shape

    def contract(trial):
        dtype = np.result_type(singles, trial, complex)
        sigma_vector, r1, r2, sigma1, sigma2 = start_sigma(
            singles, trial, singles_shape, doubles_shape, dtype,
            zero_doubles=streaming)
        if streaming:
            stream.apply_adc2_terms(adc, eris, shift, r1, r2, sigma1, sigma2)
            if method != 'adc(2)':
                stream.apply_doubles_interaction(adc, eris, shift, r2, sigma2)
            if method == 'adc(3)':
                stream.apply_third_order_coupling(
                    adc, eris, shift, r1, r2, sigma1, sigma2)
        else:
            for pair in iter_kpoint_batches(nkpts, 2, batch_size):
                adc._apply_adc2_terms(context, *pair, r1, r2, sigma1, sigma2)
            if method != 'adc(2)':
                for triple in iter_kpoint_batches(nkpts, 3, batch_size):
                    adc._apply_doubles_interaction(
                        context, *triple, r2, sigma2)
                    if method == 'adc(3)':
                        adc._apply_third_order_coupling(
                            context, *triple, r1, r2, sigma1, sigma2)
        return sigma_vector, r2, sigma2

    return contract


class MomentumContractions:
    r"""Evaluate spin-free tensor contractions while keeping momentum axes
    independent.

    The context maps each orbital label to a k index, solves the conservation
    constraints of every operand, orients complex conjugations and contracts
    only the allowed orbital blocks. It also caches ground-only blocks and
    intermediates across repeated Davidson-vector applications.

    Args:
        adc (KRADCBase): Reference supplying the k mesh, active energies,
            amplitudes and max_memory. A mesh with origin at index zero is
            assumed by the addition/negation tables.
        eris (_ChemistsERIs, optional): Integral blocks or DF factors. It can
            be omitted for contractions involving amplitudes and energies only.
        kshift (int): External momentum sector, default zero.
        t1, t2 (tuple, optional): Amplitude overrides. None uses adc.t1/adc.t2.
        cache_bytes (int, optional): Upper bound on tensor cache bytes.
            Set to zero to disable caching of tensor blocks and plans.

    Attributes:
        signatures (dict): Signed orbital phases of ground-state tensors.
            Response contexts extend these for their own excitation layout.
        data (dict): eo/ev energies and t1_2/t1_3/t2_1/t2_2 amplitudes. Sigma
            callers add response tensors for the trial vector. Missing orders
            are represented by None.
        kconserv, add, neg (ndarray): Momentum conservation, addition and
            inversion lookup tables over mesh indices.
        eris: Shared integral container; this context does not own its files.
        kshift, nkpts (int): Momentum sector and mesh size.

    Tensor cache storage is bounded by min(128 MB, 10% of max_memory), with a
    1 MB floor. Momentum-plan storage has a separate quarter-sized budget.
    The context must be rebuilt after changing its reference orbitals or mesh.

    Methods:
        gather: Read a momentum batch from memory, disk or DF factors.
        contract: Evaluate a term with fixed external momenta and sum allowed
            internal k's.

    Examples:
        >>> import numpy as np
        >>> from pyscf.pbc import gto, scf
        >>> from pyscf.pbc.adc import KRADCBase
        >>> from pyscf.pbc.adc.kadc_momentum import MomentumContractions
        >>> cell = gto.M(
        ...     atom='He 0 0 0',
        ...     a=np.eye(3) * 3,
        ...     basis=[[0, (1.0, 1.0)], [0, (0.5, 1.0)]],
        ...     verbose=0)
        >>> kmf = scf.KRHF(
        ...     cell, cell.make_kpts([1, 1, 2]),
        ...     exxdiv=None).density_fit().run()
        >>> mykradcbase = KRADCBase(kmf).run(0)
        >>> context = MomentumContractions(mykradcbase)
        >>> term = (1., 'I->I', ('eo',))
        >>> value = context.contract(term, {'I': 0}, (0,))
        >>> value.shape, bool(np.allclose(value, mykradcbase.e_occ[0]))
        ((1,), True)
    """

    signatures = {
        't2_1': (1, 1, -1, -1), 't2_2': (1, 1, -1, -1),
        't1_2': (1, -1), 't1_3': (1, -1),
        'eo': (0,), 'ev': (0,),
        'oooo': (-1, 1, -1, 1), 'oovv': (-1, 1, -1, 1),
        'ovov': (-1, 1, -1, 1),
        'ovoo': (-1, 1, -1, 1), 'ovvo': (-1, 1, -1, 1),
        'ovvv': (-1, 1, -1, 1), 'vvvv': (-1, -1, 1, 1),
    }

    @classmethod
    @lru_cache(maxsize=1024)
    def momentum_constraints(cls, equation, names, shift):
        """Collect signed momentum coefficients and sector offsets."""
        # Combine repeated orbital labels into one mesh equation per operand.
        inputs = equation.split('->')[0].split(',')
        equations = []
        for indices, name in zip(inputs, names):
            coefficients = Counter()
            for label, sign in zip(indices, cls.signatures[name]):
                coefficients[label] += sign
            coefficients = {x: n for x, n in coefficients.items() if n}
            if coefficients:
                rhs = shift if name.startswith('r') else 0
                equations.append((coefficients, rhs))
        return equations

    @classmethod
    @lru_cache(maxsize=None)
    def conjugation_flags(cls, equation, names, output_signs):
        r"""Choose operand conjugations consistent with the desired external
        phases.

        Each tensor has signed orbital phases in signatures. Enumerate
        conjugations of ground tensors until every internal label has net phase
        zero and each output label has its requested sign. Response tensors and
        orbital energies retain their orientation. Cache successful results.

        Args:
            equation (str): Explicit-output orbital einsum equation, with one
                input string per operand and unique external labels.
            names (tuple[str]): Tensor names represented by those inputs.
            output_signs (tuple[int]): Phase sign for each output label.
                Inputs must be hashable because this function uses lru_cache.

        Returns:
            tuple[bool]: True for each operand requiring conjugation.
            The first valid orientation is returned when several are possible.

        Raises:
            ValueError: No conjugation pattern satisfies phase balance.

        Examples:
            >>> from pyscf.pbc.adc import kadc_momentum
            >>> context = kadc_momentum.MomentumContractions
            >>> context.conjugation_flags(
            ...     'Ia,La->IL', ('t1_2', 't1_2'), (1, -1))
            (False, True)
        """
        inputs, output = equation.split('->')
        inputs = inputs.split(',')
        labels = set(''.join(inputs))
        choices = [(1,) if name.startswith('r') or name in ('eo', 'ev')
                   else (1, -1) for name in names]
        # Internal orbital phases must cancel in a valid contraction.
        for flips in product(*choices):
            weights = Counter()
            for indices, name, flip in zip(inputs, names, flips):
                for label, sign in zip(indices, cls.signatures[name]):
                    weights[label] += flip * sign
            expected = dict(zip(output, output_signs))
            if all(weights[x] == expected.get(x, 0) for x in labels):
                return tuple(flip < 0 for flip in flips)
        raise ValueError(f'Cannot orient contraction {equation}: {names}')

    def __init__(self, adc, eris=None, kshift=0, t1=None, t2=None,
                 *, cache_bytes=None):
        """Bind the reference and start empty momentum and tensor caches."""
        self.adc = adc
        backend = getattr(adc, 'tensor_backend', 'numpy')
        self.contract_batch = get_contract(backend)
        # A caller may supply only DF factors and a subset of stored
        # integrals. Give these the same lazy readers as a worker uses.
        if eris is not None and not isinstance(eris, _ChemistsERIs):
            blocks = {key: getattr(eris, key, None)
                      for key in _ChemistsERIs.block_names}
            eris = _ChemistsERIs(adc, blocks)
        self.eris = eris
        self.kshift = kshift
        self.nkpts = adc.nkpts
        # Use the zero k index as the origin for mesh addition and inversion.
        self.kconserv = adc.khelper.kconserv
        self.add = self.kconserv[:, 0, :]
        self.neg = self.kconserv[0, :, 0]
        # Use the same padded orbital axes for energies and amplitudes.
        eo, ev = adc.e_occ, adc.e_vir
        t1 = adc.t1 if t1 is None else t1
        t2 = adc.t2 if t2 is None else t2
        self.data = {'eo': eo, 'ev': ev, 't2_1': t2[0],
                     't2_2': t2[1], 't1_2': t1[0],
                     't1_3': t1[1] if len(t1) > 1 else None}
        # Budget k-point assignments separately from cached orbital tensors.
        self._plans = OrderedDict()
        self._plans_bytes = 0
        self._cache = OrderedDict()
        self._cache_bytes = 0
        budget_mb = min(128, max(1, adc.max_memory * 0.1))
        self._cache_limit = int(budget_mb * 1e6)
        if cache_bytes is not None:
            if cache_bytes < 0:
                raise ValueError('cache_bytes must be nonnegative.')
            self._cache_limit = min(self._cache_limit, cache_bytes)

    def gather(self, name, indices):
        """Read a batch from memory, a disk dataset or lazy DF blocks.

        Args:
            name (str): Tensor key such as 'ovov'.
            indices (tuple): One index array per independent momentum axis.
                Entries at the same position select one block together.

        Returns:
            ndarray: Blocks in request order with a leading batch axis.
        """
        if name in self.data:
            array = self.data[name]
        else:
            array = getattr(self.eris, name, None)
        if array is not None:
            if isinstance(array, np.ndarray):
                return array[indices]
            if array.nbytes <= self._cache_limit // 3:
                dense = self._get_or_build(
                    ('dense', name), lambda: np.asarray(array))
                return dense[indices]
        return np.stack([self.get_block(name, k) for k in zip(*indices)])

    def sum_momenta(self, terms):
        """Sum (k index, integer coefficient) pairs on the mesh.

        Indices may be scalars or arrays. Negative coefficients use the
        inversion table, and repeated additions handle larger magnitudes.
        """
        value = 0
        for index, coefficient in terms:
            for _ in range(abs(coefficient)):
                value = self.add[value, index if coefficient > 0
                                 else self.neg[index]]
        return value

    def _plan_momenta(self, equation, names, fixed):
        """Enumerate allowed momenta given fixed external orbital labels.

        The signed sum is zero for ground tensors and kshift for responses.
        Solve single unknowns first, then branch over the remaining mesh
        indices. Each plan contains one k tuple per operand in input order.
        Inconsistent assignments give an empty list.
        """
        key = equation, names, tuple(sorted(fixed.items()))
        if key in self._plans:
            plans, cost = self._plans.pop(key)
            self._plans[key] = plans, cost
            return plans
        inputs = equation.split('->')[0].split(',')
        equations = self.momentum_constraints(equation, names, self.kshift)
        labels = set(''.join(inputs))
        plans = []

        def solve(known):
            """Append consistent completions, copying known at each branch."""
            # Solve single unknowns before branching over coupled indices.
            while True:
                changed = False
                for coefficients, rhs in equations:
                    missing = [x for x in coefficients if x not in known]
                    total = self.sum_momenta(
                        (known[x], n) for x, n in coefficients.items()
                        if x in known)
                    if not missing:
                        if total != rhs:
                            return
                    elif len(missing) == 1:
                        label = missing[0]
                        sign = coefficients[label]
                        if abs(sign) != 1:
                            continue
                        value = self.add[rhs, self.neg[total]]
                        known[label] = value if sign > 0 else self.neg[value]
                        changed = True
                if not changed:
                    break
            # Branch first on the unknown appearing in the most constraints.
            missing = labels - known.keys()
            if missing:
                label = max(sorted(missing), key=lambda x: sum(
                    x in coefficients for coefficients, _ in equations))
                for kpt in range(self.nkpts):
                    solve(dict(known, **{label: kpt}))
            else:
                plans.append(tuple(
                    tuple((known[x] for x in indices)) for indices in inputs))

        solve(dict(fixed))
        # Retain small plans, evicting the least recently used ones first.
        cost = sum(
            80 + sum((80 + 8 * len(ks) for ks in plan)) for plan in plans)
        limit = self._cache_limit // 4
        if limit > 0 and cost <= limit:
            while self._plans and self._plans_bytes + cost > limit:
                _, (_, old_cost) = self._plans.popitem(last=False)
                self._plans_bytes -= old_cost
            self._plans[key] = plans, cost
            self._plans_bytes += cost
        return plans

    def _get_or_build(self, key, build):
        """Cache tensors by recency, skipping missing and oversized values.

        The caller must treat cached arrays as read-only. Evict the least
        recently used entries until the new array fits.
        """
        if key in self._cache:
            value = self._cache.pop(key)
            self._cache[key] = value
            return value
        value = build()
        if not self._cache_limit or value is None:
            return value
        if value.nbytes > self._cache_limit:
            return value
        # Release older blocks until the new tensor fits the memory budget.
        while (self._cache and
               self._cache_bytes + value.nbytes > self._cache_limit):
            _, old = self._cache.popitem(last=False)
            self._cache_bytes -= old.nbytes
        self._cache[key] = value
        self._cache_bytes += value.nbytes
        return value

    def get_block(self, name, kpts):
        """Read one orbital block for the given tuple of k indices.

        Cache reference data only. Each Davidson iteration replaces the
        response tensors, so r1 and r2 must be read from the current vector.
        A missing perturbative amplitude returns None.
        """
        if name.startswith('r'):
            return self._read_block(name, kpts)
        key = ('block', name, kpts)
        return self._get_or_build(key, lambda: self._read_block(name, kpts))

    def _read_block(self, name, kpts):
        """Read an uncached block from the reference or the current trial.

        Energies and singles have one independent momentum. Doubles and
        integrals have three. The integral container handles normalization
        and reconstructs missing virtual blocks from DF factors.
        """
        if name in self.data:
            tensor = self.data[name]
            if tensor is None:
                return None
            # A rank-four tensor has three independent momentum axes.
            if len(self.signatures[name]) == 4:
                return tensor[kpts[:3]]
            return tensor[kpts[0]]
        # These virtual blocks may need reconstruction from DF factors.
        if name == 'ovvv':
            return self.eris.ovvv_kpoint_normalized[kpts[:3]]
        if name == 'vvvv':
            return self.eris.vvvv_kpoint_normalized[kpts[:3]]
        return getattr(self.eris, name)[kpts[:3]]

    def contract(self, term, fixed, output_signs):
        r"""Evaluate a term with fixed external momenta and sum allowed
        internal k's.

        Args:
            term (tuple): (coefficient, equation, names), as in kadc_ee_terms.
                equation uses orbital labels only; names is a tuple of tensor
                keys.
            fixed (dict[str, int]): K indices for external labels in the term.
            output_signs (sequence[int]): Desired orbital phase signs, in the
                equation's output order. These select complex conjugations.

        Returns:
            ndarray, scalar or None: Weighted sum over the allowed internal
            momenta in output-label order. Return None if no assignment
            contributes. Terms linear in a response tensor reuse cached
            ground-state intermediates.

        Examples:
            >>> import numpy as np
            >>> from pyscf.pbc import gto, scf
            >>> from pyscf.pbc.adc import KRADCBase
            >>> from pyscf.pbc.adc.kadc_momentum import MomentumContractions
            >>> cell = gto.M(
            ...     atom='He 0 0 0',
            ...     a=np.eye(3) * 3,
            ...     basis=[[0, (1.0, 1.0)], [0, (0.5, 1.0)]],
            ...     verbose=0)
            >>> kmf = scf.KRHF(
            ...     cell, cell.make_kpts([1, 1, 2]),
            ...     exxdiv=None).density_fit().run()
            >>> mykradcbase = KRADCBase(kmf).run(0)
            >>> context = MomentumContractions(mykradcbase)
            >>> context.contract((2.0, 'I->I', ('eo',)), {'I': 0}, (0,)).shape
            (1,)
        """
        coefficient, equation, names = term
        conjugate = self.conjugation_flags(
            equation, names, tuple(output_signs))
        plans = self._plan_momenta(equation, names, fixed)
        response = [i for i, name in enumerate(names) if name.startswith('r')]
        # Factor linear terms so Davidson vectors can share ground tensors.
        if len(response) == 1 and len(names) > 1:
            return self._contract_linear_response(
                term, fixed, conjugate, plans, response[0])
        # Sum weighted orbital contractions over allowed k-point assignments.
        value = None
        for momenta in plans:
            operands = [self.get_block(name, ks)
                        for name, ks in zip(names, momenta)]
            if any(operand is None for operand in operands):
                continue
            operands = [x.conj() if conj else x for x, conj in
                        zip(operands, conjugate)]
            block = einsum(equation, *operands)
            if value is None:
                value = coefficient * block
            else:
                value += coefficient * block
        return value

    def _contract_linear_response(self, term, fixed, conjugate, plans,
                                  response):
        """Contract a trial block with the cached ground-state intermediate.

        Group assignments by the momenta of the sole response operand.
        Sum internal ground momenta once per group. Cache the result using
        the equation, operand names, phases and external momenta so that
        subsequent Davidson vectors reuse only response-independent data.
        """
        coefficient, equation, names = term
        inputs, output = equation.split('->')
        inputs = inputs.split(',')
        ground = [i for i in range(len(names)) if i != response]
        # Keep the ground indices needed by the response or final result.
        external = set(inputs[response] + output)
        labels = ''.join(dict.fromkeys(''.join((inputs[i] for i in ground))))
        labels = ''.join(x for x in labels if x in external)
        ground_eq = ','.join(inputs[i] for i in ground) + '->' + labels
        final_eq = inputs[response] + ',' + labels + '->' + output
        # Sum internal momenta once for each distinct response block.
        groups = {}
        for momenta in plans:
            groups.setdefault(momenta[response], []).append(momenta)
        value = None
        for response_kpts, assignments in groups.items():
            key = ('intermediate', equation, names, tuple(conjugate),
                   tuple(sorted(fixed.items())), response_kpts)

            def build():
                """Sum ground factors for one response momentum tuple."""
                intermediate = None
                for momenta in assignments:
                    operands = [self.get_block(
                        names[i], momenta[i]) for i in ground]
                    if any(x is None for x in operands):
                        continue
                    operands = [x.conj() if conjugate[i] else x for i, x in
                                zip(ground, operands)]
                    block = einsum(ground_eq, *operands)
                    if intermediate is None:
                        intermediate = block.copy()
                    else:
                        intermediate += block
                return intermediate

            # Apply the trial vector to the cached ground intermediate.
            intermediate = self._get_or_build(key, build)
            if intermediate is None:
                continue
            vector = self.get_block(names[response], response_kpts)
            block = einsum(final_eq, vector, intermediate)
            if value is None:
                value = coefficient * block
            else:
                value += coefficient * block
        return value
