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

A leading t in an einsum denotes independent momentum assignments. A repeated
output momentum is reduced with add.at, including across chunk boundaries.
The driver retains its streaming implementation for large orbital blocks.
"""

import numpy as np

from pyscf import lib
from pyscf.lib import logger
from pyscf.pbc.adc.kadc_batch import gather
from pyscf.pbc.adc.lib import MomentumContractions


def _grids(n, rank, chunk):
    size = n**rank
    for start in range(0, size, chunk):
        flat = np.arange(start, min(start + chunk, size))
        yield np.unravel_index(flat, (n,) * rank)


def make_action(adc, eris, shift, singles, madelung, *, ip):
    """Prepare a bounded charged-sector action or request orbital streaming."""
    n, o, v = adc.nkpts, adc.nocc, adc.nvir
    method = adc.method
    # Budget gathered orbital blocks, exchange partners and intermediates.
    largest = o**3 * v if ip else o * v**3
    if method != 'adc(2)':
        largest = max(largest, o**2 * v**2, o**4 if ip else v**4)
    if method == 'adc(3)':
        largest = max(largest, o**3 * v, o * v**3)
    available = (adc.max_memory - lib.current_memory()[0]) * 1e6
    chunk = int(min(128e6, available * 0.2) // (512 + 16 * 24 * largest))
    if chunk < 1:
        return None
    chunk = min(chunk, adc.momentum_chunk_size or chunk)
    ctx = MomentumContractions(adc, eris, shift, t1=adc.t1 or (None, None),
                               t2=adc.t2 or (None, None))
    ctx._cache_limit = min(ctx._cache_limit, int(available * 0.1))
    base = _ip_base if ip else _ea_base
    doubles = _ip_doubles if ip else _ea_doubles
    coupling = _ip_third if ip else _ea_third
    split = adc.n_singles
    shape = adc.doubles_shape
    log = logger.new_logger(adc)

    def sigma(r):
        start = logger.process_clock(), logger.perf_counter()
        result = np.empty(r.size, dtype=np.result_type(singles, r, complex))
        r1, r2 = r[:split], r[split:].reshape(shape)
        s1, s2 = result[:split], result[split:].reshape(shape)
        np.matmul(singles, r1, out=s1)
        for first, second in _grids(n, 2, chunk):
            base(ctx, first, second, r1, r2, s1, s2)
        if method != 'adc(2)':
            for indices in _grids(n, 3, chunk):
                doubles(ctx, *indices, r2, s2)
                if method == 'adc(3)':
                    coupling(ctx, *indices, r1, r2, s1, s2)
            if madelung is not None:
                s2 += (madelung if ip else -madelung) * r2
        if ip:
            result *= -1
        log.timer_debug1('completed sigma vector calculation', *start)
        return result

    return sigma


def _ip_base(ctx, j, k, r1, r2, s1, s2):
    """Couple a hole to two holes and one particle."""
    c = ctx.contract_batch
    a = ctx.kconserv[k, ctx.kshift, j]
    direct = gather(ctx, 'ovoo', (j, a, k))
    exchange = gather(ctx, 'ovoo', (k, a, j)).swapaxes(1, 3)
    s1 += c('tjaki,tajk->i', (2 * direct - exchange).conj(), r2[a, j])
    eo, ev = ctx.data['eo'], ctx.data['ev']
    diag = (eo[j, None, :, None] + eo[k, None, None, :]
            - ev[a, :, None, None])
    s2[a, j] = diag * r2[a, j] + c('tjaki,i->tajk', direct, r1)


def _ea_base(ctx, b, d, r1, r2, s1, s2):
    """Couple a particle to two particles and one hole."""
    c = ctx.contract_batch
    a = np.full_like(b, ctx.kshift)
    i = ctx.kconserv[b, a, d]
    direct = gather(ctx, 'ovvv', (i, d, a))
    exchange = gather(ctx, 'ovvv', (i, b, a)).swapaxes(2, 4)
    s1 += c('tidab,tibd->a', (2 * direct - exchange).conj(), r2[i, b])
    eo, ev = ctx.data['eo'], ctx.data['ev']
    diag = (ev[b, None, :, None] + ev[d, None, None, :]
            - eo[i, :, None, None])
    s2[i, b] = diag * r2[i, b] + c('tidab,a->tibd', direct, r1)


def _ip_doubles(ctx, j, k, h, r2, s2):
    """First-order doubles interaction shared by IP-ADC(2)-x and IP-ADC(3)."""
    c, conserve = ctx.contract_batch, ctx.kconserv
    a = conserve[k, ctx.kshift, j]
    i = conserve[j, h, k]
    block = -0.5 * c('tkijh,tahi->tajk', gather(ctx, 'oooo', (k, i, j)),
                     r2[a, h])
    block -= 0.5 * c('tkhji,taih->tajk', gather(ctx, 'oooo', (k, h, j)),
                     r2[a, i])
    # The two equivalent internal-hole sums have identical dummy indices.
    b = conserve[a, k, h]
    block += c('tkhba,tbjh->tajk', gather(ctx, 'oovv', (k, h, b)), r2[b, j])
    b = conserve[a, j, h]
    block += c('tjhba,tbhk->tajk', gather(ctx, 'oovv', (j, h, b)), r2[b, h])
    ovvo = gather(ctx, 'ovvo', (j, a, b))
    block += c('tjabh,tbkh->tajk', ovvo, r2[b, k])
    block -= 2 * c('tjabh,tbhk->tajk', ovvo, r2[b, h])
    np.add.at(s2, (a, j), block)


def _ea_doubles(ctx, x, y, j, r2, s2):
    """Particle ladder and particle-hole terms of the EA doubles action."""
    c, conserve = ctx.contract_batch, ctx.kconserv
    i = conserve[y, ctx.kshift, x]
    w = conserve[x, j, y]
    ladder = gather(ctx, 'vvvv', (x, y, w))
    block = c('txywz,tiwz->tixy', ladder.conj(), r2[i, w])
    z = conserve[y, i, j]
    ovvo = gather(ctx, 'ovvo', (i, y, z))
    block -= c('tiyzj,tjzx->tixy', ovvo, r2[j, z])
    block += 2 * c('tiyzj,tjxz->tixy', ovvo, r2[j, x])
    block -= c('tijzy,tjxz->tixy', gather(ctx, 'oovv', (i, j, z)), r2[j, x])
    z = conserve[j, i, x]
    block -= c('tijzx,tjzy->tixy', gather(ctx, 'oovv', (i, j, z)), r2[j, z])
    np.add.at(s2, (i, x), block)


def _ip_third(ctx, j, k, b, r1, r2, s1, s2):
    """Second-order singles-doubles couplings for IP-ADC(3)."""
    c, conserve = ctx.contract_batch, ctx.kconserv
    a = conserve[j, ctx.kshift, k]
    d = conserve[j, b, k]
    i = conserve[d, a, b]
    direct = gather(ctx, 't2_1', (j, k, b))
    exchange = gather(ctx, 't2_1', (k, j, b)).swapaxes(1, 2)
    delta = r2[a, j] - r2[a, k].swapaxes(2, 3)
    pair = c('tjkbd,tajk->tabd', direct, r2[a, j])
    anti = 0.25 * c('tjkbd,tajk->tabd', direct - exchange, delta)
    ovvv = gather(ctx, 'ovvv', (i, d, a))
    s1 += c('tabd,tidab->i', pair + anti, ovvv)
    s1 -= c('tabd,tibad->i', anti, gather(ctx, 'ovvv', (i, b, a)))
    virtual = c('i,tidab->tdba', r1, ovvv.conj())
    block = c('tdba,tjkbd->tajk', virtual, direct.conj())

    # The two occupied contractions coincide after interchanging j and k.
    h = conserve[a, j, b]
    i = conserve[k, h, b]
    amp = gather(ctx, 't2_1', (j, h, a))
    diff = amp - gather(ctx, 't2_1', (h, j, a)).swapaxes(1, 2)
    mixed = c('thjba,tajk->tbhk', gather(ctx, 't2_1', (h, j, b)), r2[a, j])
    mixed += c('tjhab,tajk->tbhk', diff, delta)
    forward = c('tjhab,tajk->tbhk', diff, r2[a, j])
    forward += c('tjhab,tajk->tbhk', amp, delta)
    reverse = c('tjhba,takj->tbhk', gather(ctx, 't2_1', (j, h, b)), r2[a, k])
    s1 += c('tbhk,thbik->i', mixed + forward, gather(ctx, 'ovoo', (h, b, i)))
    s1 -= c('tbhk,tibhk->i', mixed + reverse, gather(ctx, 'ovoo', (i, b, h)))

    # Reverse coupling. Here the third free momentum is an occupied line.
    h = b
    b = conserve[j, a, h]
    i = conserve[k, h, b]
    left = c('i,thbik->tkbh', r1, gather(ctx, 'ovoo', (h, b, i)).conj())
    right = c('i,tibhk->tkbh', r1, gather(ctx, 'ovoo', (i, b, h)).conj())
    amp = gather(ctx, 't2_1', (h, j, b))
    block += c('tkbh,thjba->tajk', left - right, amp.conj())
    diff = (gather(ctx, 't2_1', (j, h, a))
            - gather(ctx, 't2_1', (h, j, a)).swapaxes(1, 2))
    block += c('tkbh,tjhab->tajk', left, diff.conj())
    b = conserve[k, a, h]
    i = conserve[j, h, b]
    right = c('i,tibhj->tjbh', r1, gather(ctx, 'ovoo', (i, b, h)).conj())
    amp = gather(ctx, 't2_1', (k, h, b))
    block -= c('tjbh,tkhba->tajk', right, amp.conj())
    np.add.at(s2, (a, j), block)


def _ea_third(ctx, x, y, h, r1, r2, s1, s2):
    """Second-order singles-doubles couplings for EA-ADC(3)."""
    c, conserve = ctx.contract_batch, ctx.kconserv
    i = conserve[y, ctx.kshift, x]
    m = conserve[x, h, y]
    a = conserve[m, i, h]
    direct = gather(ctx, 't2_1', (h, m, x))
    exchange = gather(ctx, 't2_1', (m, h, x)).swapaxes(1, 2)
    delta = r2[i, x] - r2[i, y].swapaxes(2, 3)
    pair = c('thmxy,tixy->tihm', direct, r2[i, x])
    anti = 0.25 * c('thmxy,tixy->tihm', direct - exchange, delta)
    ovoo = gather(ctx, 'ovoo', (h, a, m))
    s1 += c('tihm,thami->a', pair + anti, ovoo)
    s1 -= c('tihm,tmahi->a', anti, gather(ctx, 'ovoo', (m, a, h)))
    occupied = c('a,thami->thmi', r1, ovoo.conj())
    block = c('thmi,thmxy->tixy', occupied, direct.conj())

    # Group contributions with the same virtual pair after relabeling x,y.
    d = conserve[i, y, h]
    a = conserve[x, d, h]
    amp = gather(ctx, 't2_1', (i, h, y))
    swapped = gather(ctx, 't2_1', (h, i, y))
    diff = amp - swapped.swapaxes(1, 2)
    mixed = c('tihyd,tixy->thxd', diff, delta)
    mixed += c('thidy,tixy->thxd', gather(ctx, 't2_1', (h, i, d)), r2[i, x])
    forward = c('tihyd,tixy->thxd', diff, r2[i, x])
    forward += c('tihyd,tixy->thxd', amp, delta)
    reverse = c('tihdy,tiyx->thxd', gather(ctx, 't2_1', (i, h, d)), r2[i, y])
    reverse += c('thiyd,tiyx->thxd', swapped, r2[i, y])
    ovvv = gather(ctx, 'ovvv', (h, d, x))
    exchange = gather(ctx, 'ovvv', (h, a, x))
    s1 += c('thxd,thdxa->a', mixed + forward, ovvv)
    s1 -= c('thxd,thaxd->a', mixed + 0.5 * reverse, exchange)

    # Conjugate ground tensors only. The action is linear in r1.
    left = c('thdxa,a->thxd', ovvv.conj(), r1)
    right = c('thaxd,a->thxd', exchange.conj(), r1)
    amp = gather(ctx, 't2_1', (h, i, d))
    block += c('thxd,thidy->tixy', left - right, amp.conj())
    diff = (gather(ctx, 't2_1', (i, h, y))
            - gather(ctx, 't2_1', (i, h, d)).swapaxes(3, 4))
    block += c('thxd,tihyd->tixy', left, diff.conj())
    d = conserve[h, ctx.kshift, y]
    a = conserve[y, d, h]
    other = gather(ctx, 'ovvv', (h, a, y))
    right = c('thayd,a->thyd', other.conj(), r1)
    amp = gather(ctx, 't2_1', (h, i, x))
    block -= c('thyd,thixd->tixy', right, amp.conj())
    np.add.at(s2, (i, x), block)
