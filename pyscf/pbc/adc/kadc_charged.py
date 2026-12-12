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

"""Batched matrix actions for periodic electron removal and attachment.

IP removes an electron (1h and 2h1p). EA adds one (1p and 2p1h).
Both actions split one Davidson vector into r1 and r2, form sigma1 and
sigma2, then return a flat vector. The IP sign is applied once at the end.

Index conventions:
    In einsum strings i,j,k,h,m are holes and a,b,d,w,x,y,z are particles.
    The leading t enumerates momentum assignments. In Python, kj and ka
    are arrays of mesh indices for orbitals j and a. The t in t2_1 denotes
    a ground-state amplitude; the suffix 1 denotes perturbation order.
    r1 and r2 are blocks of one trial column of Y. The numbers label
    configuration classes, not perturbation orders.

References:
    Banerjee and Sokolov, J. Chem. Phys. 154, 074105 (2021), Sec. III A-B,
    doi:10.1063/5.0040317. See the precomputed singles blocks and sigma
    algorithm in steps 3-4.
    Banerjee and Sokolov, J. Chem. Theory Comput. 18, 5337 (2022),
    Eqs. (4)-(8), doi:10.1021/acs.jctc.2c00565. Plus denotes EA and minus
    denotes IP. The periodic driver stores the eigenvectors Y as U.
"""

import numpy as np

from pyscf import lib
from pyscf.lib import logger
from pyscf.pbc.adc.kadc_batch import gather
from pyscf.pbc.adc.lib import MomentumContractions


def _grids(n, rank, chunk):
    """Enumerate the free momentum axes without allocating a full mesh.

    Args:
        n (int): Number of points on each momentum axis.
        rank (int): Two for the base action, three for higher orders.
        chunk (int): Maximum assignments yielded together.

    Yields:
        tuple: One integer vector per free axis in C order.

    Examples:
        >>> from pyscf.pbc.adc.kadc_charged import _grids
        >>> [k.tolist() for k in next(_grids(2, 2, 3))]
        [[0, 0, 1], [0, 1, 0]]
    """
    size = n**rank
    for start in range(0, size, chunk):
        flat = np.arange(start, min(start + chunk, size))
        yield np.unravel_index(flat, (n,) * rank)


def make_action(adc, eris, shift, singles, madelung, *, ip):
    """Prepare the restricted charged ADC action at one momentum.

    Args:
        adc (KRADCIP or KRADCEA): Driver with reference amplitudes.
        eris: Active MO integrals or density-fitting factors. Keep their
            owner open for the lifetime of the returned callable.
        shift (int): Index of the external hole or particle momentum.
        singles (ndarray): Selected 1h-1h or 1p-1p block of M, already
            sliced at shift. Its dimension is nocc for IP and nvir for EA.
        madelung (float or None): Finite-size correction in Hartree for
            the doubles block of ADC(2)-x and ADC(3).
        ip (bool): Select ionization if True, attachment otherwise.

    Returns:
        callable or None: Apply M to a flat trial vector. None asks the
        driver to stream orbital slices when a batch would exceed memory.

    Notes:
        Pairs of free momenta identify unique doubles rows. The third
        momentum in higher-order terms is summed into those rows. The
        context caches ground tensors across Davidson calls. Each call
        allocates its own output and leaves the input unchanged.

    Examples:
        >>> import numpy as np
        >>> from pyscf.pbc import adc, gto
        >>> cell = gto.M(atom='He 0 0 0', a=3*np.eye(3), verbose=0,
        ...              basis=[[0, (1., 1.)], [0, (.5, 1.)]])
        >>> model = adc.KRADCIP(cell).run(0)
        >>> with model.ao2mo() as eris:
        ...     action, diag = model.gen_matvec(0, eris=eris)
        ...     action(np.ones_like(diag)).shape == diag.shape
        True
    """
    nkpts, nocc, nvir = adc.nkpts, adc.nocc, adc.nvir
    method = adc.method
    # Budget gathered orbital blocks, exchange partners and intermediates.
    block_size = nocc**3 * nvir if ip else nocc * nvir**3
    if method != 'adc(2)':
        ladder_size = nocc**4 if ip else nvir**4
        block_size = max(block_size, nocc**2 * nvir**2, ladder_size)
    if method == 'adc(3)':
        block_size = max(block_size, nocc**3 * nvir, nocc * nvir**3)
    available = (adc.max_memory - lib.current_memory()[0]) * 1e6
    bytes_per_assignment = 512 + 16 * 24 * block_size
    batch_size = int(min(128e6, available * 0.2) // bytes_per_assignment)
    if batch_size < 1:
        return None
    batch_size = min(batch_size, adc.momentum_chunk_size or batch_size)
    ctx = MomentumContractions(adc, eris, shift, t1=adc.t1 or (None, None),
                               t2=adc.t2 or (None, None))
    ctx._cache_limit = min(ctx._cache_limit, int(available * 0.1))
    apply_base = _ip_base if ip else _ea_base
    apply_doubles = _ip_doubles if ip else _ea_doubles
    apply_coupling = _ip_third if ip else _ea_third
    n_singles = adc.n_singles
    doubles_shape = adc.doubles_shape
    log = logger.new_logger(adc)

    def sigma(r):
        """Apply all terms selected by the ADC order to one trial vector.

        Returns:
            ndarray: Complex singles followed by C-flattened doubles.
            The IP sign converts removal poles to ionization energies.
        """
        trial = r
        start = logger.process_clock(), logger.perf_counter()
        dtype = np.result_type(singles, trial, complex)
        sigma_vector = np.empty(trial.size, dtype=dtype)
        r1, r2 = trial[:n_singles], trial[n_singles:].reshape(doubles_shape)
        sigma1 = sigma_vector[:n_singles]
        sigma2 = sigma_vector[n_singles:].reshape(doubles_shape)
        np.matmul(singles, r1, out=sigma1)
        for first, second in _grids(nkpts, 2, batch_size):
            apply_base(ctx, first, second, r1, r2, sigma1, sigma2)
        if method != 'adc(2)':
            for indices in _grids(nkpts, 3, batch_size):
                apply_doubles(ctx, *indices, r2, sigma2)
                if method == 'adc(3)':
                    apply_coupling(ctx, *indices, r1, r2, sigma1, sigma2)
            if madelung is not None:
                sigma2 += (madelung if ip else -madelung) * r2
        if ip:
            sigma_vector *= -1
        log.timer_debug1('completed sigma vector calculation', *start)
        return sigma_vector

    return sigma


def _ip_base(ctx, kj, kk, r1, r2, sigma1, sigma2):
    """Couple a hole to two holes and one particle.

    Args:
        ctx (MomentumContractions): Integrals, energies and mesh maps.
        kj, kk (ndarray): Equal-length vectors of free mesh indices.
        r1 (ndarray): Trial singles of length nocc.
        r2 (ndarray): Trial doubles of shape (nkpts, nkpts, nvir, nocc, nocc).
        sigma1 (ndarray): Writable singles, accumulated in place.
        sigma2 (ndarray): Writable doubles with the same axes as r2.

    Returns:
        None: Initialize each selected doubles row exactly once.
    """
    contract = ctx.contract_batch
    ka = ctx.kconserv[kk, ctx.kshift, kj]
    direct = gather(ctx, 'ovoo', (kj, ka, kk))
    exchange = gather(ctx, 'ovoo', (kk, ka, kj)).swapaxes(1, 3)
    sigma1 += contract(
        'tjaki,tajk->i', (2 * direct - exchange).conj(), r2[ka, kj])
    e_occ, e_vir = ctx.data['eo'], ctx.data['ev']
    energy_gap = (e_occ[kj, None, :, None] + e_occ[kk, None, None, :]
            - e_vir[ka, :, None, None])
    sigma2[ka, kj] = energy_gap * r2[ka, kj] + contract(
        'tjaki,i->tajk', direct, r1)


def _ea_base(ctx, kb, kd, r1, r2, sigma1, sigma2):
    """Couple a particle to two particles and one hole.

    Args:
        ctx (MomentumContractions): Integrals, energies and mesh maps.
        kb, kd (ndarray): Equal-length vectors of free mesh indices.
        r1 (ndarray): Trial singles of length nvir.
        r2 (ndarray): Trial doubles of shape (nkpts, nkpts, nocc, nvir, nvir).
        sigma1 (ndarray): Writable singles, accumulated in place.
        sigma2 (ndarray): Writable doubles with the same axes as r2.

    Returns:
        None: Initialize each selected doubles row exactly once.
    """
    contract = ctx.contract_batch
    ka = np.full_like(kb, ctx.kshift)
    ki = ctx.kconserv[kb, ka, kd]
    direct = gather(ctx, 'ovvv', (ki, kd, ka))
    exchange = gather(ctx, 'ovvv', (ki, kb, ka)).swapaxes(2, 4)
    sigma1 += contract(
        'tidab,tibd->a', (2 * direct - exchange).conj(), r2[ki, kb])
    e_occ, e_vir = ctx.data['eo'], ctx.data['ev']
    energy_gap = (e_vir[kb, None, :, None] + e_vir[kd, None, None, :]
            - e_occ[ki, :, None, None])
    sigma2[ki, kb] = energy_gap * r2[ki, kb] + contract(
        'tidab,a->tibd', direct, r1)


def _ip_doubles(ctx, kj, kk, kh, r2, sigma2):
    """First-order doubles interaction shared by IP-ADC(2)-x and IP-ADC(3).

    Args:
        ctx (MomentumContractions): Integrals, energies and mesh maps.
        kj, kk, kh (ndarray): Equal-length vectors of free mesh indices.
        r2 (ndarray): Trial doubles of shape (nkpts, nkpts, nvir, nocc, nocc).
        sigma2 (ndarray): Writable doubles with the same axes as r2.

    Returns:
        None: Sum repeated rows over the internal momentum.
    """
    contract, conserve = ctx.contract_batch, ctx.kconserv
    ka = conserve[kk, ctx.kshift, kj]
    ki = conserve[kj, kh, kk]
    block = -0.5 * contract(
        'tkijh,tahi->tajk', gather(ctx, 'oooo', (kk, ki, kj)), r2[ka, kh])
    block -= 0.5 * contract(
        'tkhji,taih->tajk', gather(ctx, 'oooo', (kk, kh, kj)), r2[ka, ki])
    # The two equivalent internal-hole sums have identical dummy indices.
    kb = conserve[ka, kk, kh]
    block += contract(
        'tkhba,tbjh->tajk', gather(ctx, 'oovv', (kk, kh, kb)), r2[kb, kj])
    kb = conserve[ka, kj, kh]
    block += contract(
        'tjhba,tbhk->tajk', gather(ctx, 'oovv', (kj, kh, kb)), r2[kb, kh])
    ovvo = gather(ctx, 'ovvo', (kj, ka, kb))
    block += contract('tjabh,tbkh->tajk', ovvo, r2[kb, kk])
    block -= 2 * contract('tjabh,tbhk->tajk', ovvo, r2[kb, kh])
    np.add.at(sigma2, (ka, kj), block)


def _ea_doubles(ctx, kx, ky, kj, r2, sigma2):
    """Particle ladder and particle-hole terms of the EA doubles action.

    Args:
        ctx (MomentumContractions): Integrals, energies and mesh maps.
        kx, ky, kj (ndarray): Equal-length vectors of free mesh indices.
        r2 (ndarray): Trial doubles of shape (nkpts, nkpts, nocc, nvir, nvir).
        sigma2 (ndarray): Writable doubles with the same axes as r2.

    Returns:
        None: Sum repeated rows over the internal momentum.
    """
    contract, conserve = ctx.contract_batch, ctx.kconserv
    ki = conserve[ky, ctx.kshift, kx]
    kw = conserve[kx, kj, ky]
    ladder = gather(ctx, 'vvvv', (kx, ky, kw))
    block = contract('txywz,tiwz->tixy', ladder.conj(), r2[ki, kw])
    kz = conserve[ky, ki, kj]
    ovvo = gather(ctx, 'ovvo', (ki, ky, kz))
    block -= contract('tiyzj,tjzx->tixy', ovvo, r2[kj, kz])
    block += 2 * contract('tiyzj,tjxz->tixy', ovvo, r2[kj, kx])
    block -= contract(
        'tijzy,tjxz->tixy', gather(ctx, 'oovv', (ki, kj, kz)), r2[kj, kx])
    kz = conserve[kj, ki, kx]
    block -= contract(
        'tijzx,tjzy->tixy', gather(ctx, 'oovv', (ki, kj, kz)), r2[kj, kz])
    np.add.at(sigma2, (ki, kx), block)


def _ip_third(ctx, kj, kk, kb, r1, r2, sigma1, sigma2):
    """Second-order singles-doubles couplings for IP-ADC(3).

    Args:
        ctx (MomentumContractions): Integrals, energies and mesh maps.
        kj, kk, kb (ndarray): Equal-length vectors of free mesh indices.
        r1 (ndarray): Trial singles of length nocc.
        r2 (ndarray): Trial doubles of shape (nkpts, nkpts, nvir, nocc, nocc).
        sigma1 (ndarray): Writable singles, accumulated in place.
        sigma2 (ndarray): Writable doubles with the same axes as r2.

    Returns:
        None: Add both directions of the dressed coupling.
    """
    contract, conserve = ctx.contract_batch, ctx.kconserv
    ka = conserve[kj, ctx.kshift, kk]
    kd = conserve[kj, kb, kk]
    ki = conserve[kd, ka, kb]
    direct = gather(ctx, 't2_1', (kj, kk, kb))
    exchange = gather(ctx, 't2_1', (kk, kj, kb)).swapaxes(1, 2)
    r2_diff = r2[ka, kj] - r2[ka, kk].swapaxes(2, 3)
    pair = contract('tjkbd,tajk->tabd', direct, r2[ka, kj])
    antisym = 0.25 * contract('tjkbd,tajk->tabd', direct - exchange, r2_diff)
    ovvv = gather(ctx, 'ovvv', (ki, kd, ka))
    sigma1 += contract('tabd,tidab->i', pair + antisym, ovvv)
    sigma1 -= contract(
        'tabd,tibad->i', antisym, gather(ctx, 'ovvv', (ki, kb, ka)))
    virtual = contract('i,tidab->tdba', r1, ovvv.conj())
    block = contract('tdba,tjkbd->tajk', virtual, direct.conj())

    # The two occupied contractions coincide after interchanging j and k.
    kh = conserve[ka, kj, kb]
    ki = conserve[kk, kh, kb]
    t2_block = gather(ctx, 't2_1', (kj, kh, ka))
    t2_diff = t2_block - gather(ctx, 't2_1', (kh, kj, ka)).swapaxes(1, 2)
    mixed = contract(
        'thjba,tajk->tbhk', gather(ctx, 't2_1', (kh, kj, kb)), r2[ka, kj])
    mixed += contract('tjhab,tajk->tbhk', t2_diff, r2_diff)
    forward = contract('tjhab,tajk->tbhk', t2_diff, r2[ka, kj])
    forward += contract('tjhab,tajk->tbhk', t2_block, r2_diff)
    reverse = contract(
        'tjhba,takj->tbhk', gather(ctx, 't2_1', (kj, kh, kb)), r2[ka, kk])
    sigma1 += contract(
        'tbhk,thbik->i', mixed + forward, gather(ctx, 'ovoo', (kh, kb, ki)))
    sigma1 -= contract(
        'tbhk,tibhk->i', mixed + reverse, gather(ctx, 'ovoo', (ki, kb, kh)))

    # Reverse coupling. Here the third free momentum is an occupied line.
    kh = kb
    kb = conserve[kj, ka, kh]
    ki = conserve[kk, kh, kb]
    left = contract(
        'i,thbik->tkbh', r1, gather(ctx, 'ovoo', (kh, kb, ki)).conj())
    right = contract(
        'i,tibhk->tkbh', r1, gather(ctx, 'ovoo', (ki, kb, kh)).conj())
    t2_block = gather(ctx, 't2_1', (kh, kj, kb))
    block += contract('tkbh,thjba->tajk', left - right, t2_block.conj())
    t2_diff = (gather(ctx, 't2_1', (kj, kh, ka))
            - gather(ctx, 't2_1', (kh, kj, ka)).swapaxes(1, 2))
    block += contract('tkbh,tjhab->tajk', left, t2_diff.conj())
    kb = conserve[kk, ka, kh]
    ki = conserve[kj, kh, kb]
    right = contract(
        'i,tibhj->tjbh', r1, gather(ctx, 'ovoo', (ki, kb, kh)).conj())
    t2_block = gather(ctx, 't2_1', (kk, kh, kb))
    block -= contract('tjbh,tkhba->tajk', right, t2_block.conj())
    np.add.at(sigma2, (ka, kj), block)


def _ea_third(ctx, kx, ky, kh, r1, r2, sigma1, sigma2):
    """Second-order singles-doubles couplings for EA-ADC(3).

    Args:
        ctx (MomentumContractions): Integrals, energies and mesh maps.
        kx, ky, kh (ndarray): Equal-length vectors of free mesh indices.
        r1 (ndarray): Trial singles of length nvir.
        r2 (ndarray): Trial doubles of shape (nkpts, nkpts, nocc, nvir, nvir).
        sigma1 (ndarray): Writable singles, accumulated in place.
        sigma2 (ndarray): Writable doubles with the same axes as r2.

    Returns:
        None: Add both directions of the dressed coupling.
    """
    contract, conserve = ctx.contract_batch, ctx.kconserv
    ki = conserve[ky, ctx.kshift, kx]
    km = conserve[kx, kh, ky]
    ka = conserve[km, ki, kh]
    direct = gather(ctx, 't2_1', (kh, km, kx))
    exchange = gather(ctx, 't2_1', (km, kh, kx)).swapaxes(1, 2)
    r2_diff = r2[ki, kx] - r2[ki, ky].swapaxes(2, 3)
    pair = contract('thmxy,tixy->tihm', direct, r2[ki, kx])
    antisym = 0.25 * contract('thmxy,tixy->tihm', direct - exchange, r2_diff)
    ovoo = gather(ctx, 'ovoo', (kh, ka, km))
    sigma1 += contract('tihm,thami->a', pair + antisym, ovoo)
    sigma1 -= contract(
        'tihm,tmahi->a', antisym, gather(ctx, 'ovoo', (km, ka, kh)))
    occupied = contract('a,thami->thmi', r1, ovoo.conj())
    block = contract('thmi,thmxy->tixy', occupied, direct.conj())

    # Group contributions with the same virtual pair after relabeling x,y.
    kd = conserve[ki, ky, kh]
    ka = conserve[kx, kd, kh]
    t2_block = gather(ctx, 't2_1', (ki, kh, ky))
    swapped = gather(ctx, 't2_1', (kh, ki, ky))
    t2_diff = t2_block - swapped.swapaxes(1, 2)
    mixed = contract('tihyd,tixy->thxd', t2_diff, r2_diff)
    mixed += contract(
        'thidy,tixy->thxd', gather(ctx, 't2_1', (kh, ki, kd)), r2[ki, kx])
    forward = contract('tihyd,tixy->thxd', t2_diff, r2[ki, kx])
    forward += contract('tihyd,tixy->thxd', t2_block, r2_diff)
    reverse = contract(
        'tihdy,tiyx->thxd', gather(ctx, 't2_1', (ki, kh, kd)), r2[ki, ky])
    reverse += contract('thiyd,tiyx->thxd', swapped, r2[ki, ky])
    ovvv = gather(ctx, 'ovvv', (kh, kd, kx))
    exchange = gather(ctx, 'ovvv', (kh, ka, kx))
    sigma1 += contract('thxd,thdxa->a', mixed + forward, ovvv)
    sigma1 -= contract('thxd,thaxd->a', mixed + 0.5 * reverse, exchange)

    # Conjugate ground tensors only. The action is linear in r1.
    left = contract('thdxa,a->thxd', ovvv.conj(), r1)
    right = contract('thaxd,a->thxd', exchange.conj(), r1)
    t2_block = gather(ctx, 't2_1', (kh, ki, kd))
    block += contract('thxd,thidy->tixy', left - right, t2_block.conj())
    t2_diff = (gather(ctx, 't2_1', (ki, kh, ky))
            - gather(ctx, 't2_1', (ki, kh, kd)).swapaxes(3, 4))
    block += contract('thxd,tihyd->tixy', left, t2_diff.conj())
    kd = conserve[kh, ctx.kshift, ky]
    ka = conserve[ky, kd, kh]
    other = gather(ctx, 'ovvv', (kh, ka, ky))
    right = contract('thayd,a->thyd', other.conj(), r1)
    t2_block = gather(ctx, 't2_1', (kh, ki, kx))
    block -= contract('thyd,thixd->tixy', right, t2_block.conj())
    np.add.at(sigma2, (ki, kx), block)
