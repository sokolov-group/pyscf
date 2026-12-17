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

"""Process workers for independent restricted periodic ADC sectors.

Fresh interpreters avoid importing an unguarded input script or inheriting
HDF5 handles. Workers open the same immutable arrays and claim one job at
a time. Only child processes change their native thread settings.
"""

from concurrent.futures import ThreadPoolExecutor
from importlib import import_module
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

import numpy as np

from pyscf import lib
from pyscf.lib import logger
from pyscf.pbc import gto
from pyscf.pbc.adc import kadc_driver
from pyscf.pbc.adc.kadc_ao2mo import _ChemistsERIs
from pyscf.pbc.adc.kadc_rhf_lib import einsum

_ORBITALS = ('mo_coeff', 'mo_energy', 'mo_occ')
_THREADS = ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS',
            'BLIS_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS',
            'NUMEXPR_NUM_THREADS')


def _worker_class(name):
    """Rebuild only public restricted excitation drivers in a worker."""
    from pyscf.pbc import adc
    cls = vars(adc).get(name)
    drivers = (adc.KRADCIP, adc.KRADCEA, adc.KRADCEE)
    if isinstance(cls, type) and issubclass(cls, drivers):
        return cls
    return None


def _tensor_backend_ref(adc):
    """Identify the default or a module-level callable for fresh workers."""
    backend = adc.tensor_backend
    if backend is einsum:
        return ()
    module = getattr(backend, '__module__', None)
    name = getattr(backend, '__name__', None)
    owner = sys.modules.get(module)
    if (module != '__main__' and getattr(owner, '__spec__', None) is not None
            and name is not None and getattr(owner, name, None) is backend):
        return module, name
    return None


def worker_count(adc, shifts, nroots, guess, arrays=None):
    """Bound concurrency by PySCF threads, CPU affinity and working sets.

    Args:
        adc: Driver with a prepared reference and solver settings.
        shifts: Pending momentum sectors, excluding restored results.
        nroots (int): Requested roots per sector.
        guess: Initial vectors included in the shared storage estimate.
        arrays (dict or None): Preselected worker data, if available.

    Returns:
        int: Number of concurrent sectors. One selects the serial path.
        The estimate reserves shared arrays once and Davidson vectors
        per worker. Limited scratch space also forces serial execution.
    """
    limit = adc.nworkers
    if limit is not None and (
            not isinstance(limit, (int, np.integer)) or limit < 1):
        raise ValueError('nworkers must be a positive integer or None.')
    # Interpreter startup outweighs the work on small low-order meshes.
    small = adc.nkpts < 8 and adc.vector_size() < 10000
    if (len(shifts) < 2 or limit == 1 or
            _worker_class(type(adc).__name__) is not type(adc) or
            _tensor_backend_ref(adc) is None or
            any(callable(getattr(type(adc), k, None))
                for k in vars(adc) if k != 'tensor_backend') or
            (limit is None and small and adc.method != 'adc(3)')):
        return 1
    threads = lib.num_threads()
    if hasattr(os, 'sched_getaffinity'):
        threads = min(threads, len(os.sched_getaffinity(0)))
    count = min(threads, len(shifts), limit or threads)
    if count <= 1:
        return 1

    item = adc._result_dtype.itemsize
    vector = item * adc.vector_size()
    space = adc.max_space + 6 * (nroots - 1)
    private = 192_000_000 + (2 * space + 8 * nroots + 4) * vector
    private += adc._worker_workspace_bytes
    if arrays is None:
        data = reference_arrays(adc, getattr(adc, 'eris', None), guess)
        arrays = worker_arrays(adc, data, None)
    shared = sum(x.nbytes for x in arrays.values())
    output = len(shifts) * (nroots * vector +
                            item * np.prod(adc._transition_shape(nroots)))
    available = (adc.max_memory - lib.current_memory()[0]) * 1e6
    count = min(count, int((available - shared - 2 * output) // private))
    scratch = shared + output
    if count < 2 or 2 * scratch > shutil.disk_usage(lib.param.TMPDIR).free:
        logger.info(adc, 'Insufficient memory or scratch for parallel sectors')
        return 1
    logger.debug(adc, 'ADC scratch %.1f MB, private estimate %.1f MB/worker',
                 scratch / 1e6, private / 1e6)
    return int(count)


def reference_arrays(adc, eris, guess):
    """Name reference arrays without materializing disk-backed datasets."""
    data = dict(kpts=adc.kpts, guess=guess, t1_2=adc.t1[0], t1_3=adc.t1[1],
                t2_1=adc.t2[0], t2_2=adc.t2[1])
    for name in _ORBITALS:
        orbitals = getattr(adc, name)
        try:
            data[name] = np.asarray(orbitals)
        except ValueError:  # Unequal orbital counts across k-points
            for k, array in enumerate(orbitals):
                data[f'{name}-{k}'] = np.asarray(array)
    for key in _ChemistsERIs.block_names:
        data[key] = getattr(eris, key, None)
    return {key: x for key, x in data.items() if x is not None}


def worker_arrays(adc, reference, shared):
    """Skip integral blocks that only the parent needs to build IMDS."""
    blocks = adc._worker_eri_blocks()
    arrays = {key: value for key, value in reference.items()
              if key not in _ChemistsERIs.block_names or key in blocks}
    if isinstance(shared, tuple):
        for i, block in enumerate(shared):
            arrays[f'imds-{i}'] = block
    elif shared is not None:
        arrays['imds'] = shared
    return arrays


def _export(folder, arrays):
    """Stream HDF5 arrays by leading index to limit parent memory usage."""
    for key, array in arrays.items():
        path = folder / (key + '.npy')
        if isinstance(array, np.ndarray):
            np.save(path, array, allow_pickle=False)
        else:
            dest = np.lib.format.open_memmap(
                path, 'w+', dtype=array.dtype, shape=array.shape)
            for i in range(len(array)):
                dest[i] = array[i]
            del dest


def settings(adc):
    """Collect driver settings needed to reconstruct the sector action.

    Args:
        adc: Parent driver whose reference arrays are exported separately.

    Returns:
        dict or None: Serializable options for workers and checkpoints,
            or None for a callback local to the current process. Workers
            recompute automatic chunk sizes locally.
    """
    backend = _tensor_backend_ref(adc)
    if backend is None:
        return None
    keys = ('method', 'exxdiv', 'conv_tol', 'tol_residual', 'max_space',
            'max_cycle', 'compute_properties', 'approx_trans_moments',
            'momentum_chunk_size')
    options = {key: getattr(adc, key) for key in keys + adc._worker_options}
    options['tensor_backend'] = backend
    if adc._chunk_size_manual:
        options['chunk_size'] = adc.chunk_size
    return options


def solve(adc, arrays, jobs, nroots, workers, results):
    """Use atomic file removal to assign pending sectors to idle workers.

    Args:
        adc: Parent driver providing the cell and resource limits.
        arrays (dict): Named tensors exported to read-only memory maps.
            Packing small DF blocks can change this mapping in place.
        jobs: Triples of output position, mesh index and checkpoint path.
        nroots (int): Number of roots per sector.
        workers (int): Processes to launch with one numerical thread each.
        results (tuple): Parent arrays filled in request order.

    Raises:
        RuntimeError: A child process exited unsuccessfully.
    """
    env = os.environ.copy()
    env.update(dict.fromkeys(_THREADS, '1'))
    env['PYTHONPATH'] = os.pathsep.join(map(str, sys.path))
    options = settings(adc)
    options.update(max_memory=adc.max_memory / workers, verbose=adc.verbose)
    with tempfile.TemporaryDirectory(dir=lib.param.TMPDIR) as tmp:
        folder = Path(tmp)
        adc._prepare_worker_arrays(arrays)
        _export(folder, arrays)
        for i, _, _ in jobs:
            (folder / f'job-{i}').touch()
        request = json.dumps(
            [tmp, adc.cell.dumps(), type(adc).__name__, adc.frozen,
             options, jobs, nroots], default=lambda x: x.tolist())

        def run(rank):
            proc = subprocess.run(
                [sys.executable, '-m', 'pyscf.pbc.adc.kadc_parallel'],
                input=request, env=env, text=True, capture_output=True)
            if proc.returncode:
                raise RuntimeError(
                    f'ADC worker {rank} failed ({proc.returncode})\n'
                    + proc.stdout + proc.stderr)
            return proc.stdout + proc.stderr

        with ThreadPoolExecutor(max_workers=workers) as pool:
            for output in pool.map(run, range(workers)):
                if output:
                    adc.stdout.write(output)
        for i, _, _ in jobs:
            kadc_driver.read_result(folder / f'root-{i}.npz', results, i)


def _worker(folder, cell, driver, frozen, options, jobs, nroots):
    """Reopen shared data locally and use the serial single-sector path."""
    lib.num_threads(1)
    data = {}
    for p in folder.glob('*.npy'):
        data[p.stem] = np.asarray(np.load(p, mmap_mode='r'))
    kpts = data['kpts']
    orbitals = {}
    for key in _ORBITALS:
        orbitals[key] = (data[key] if key in data else
                         [data[f'{key}-{k}'] for k in range(len(kpts))])
    cls = _worker_class(driver)
    adc = cls(gto.Cell.loads(cell), kpts=kpts, frozen=frozen, **orbitals)
    backend = options.pop('tensor_backend')
    if backend:
        module, name = backend
        adc.tensor_backend = getattr(import_module(module), name)
    adc.set(**options)
    adc.t1 = data.get('t1_2'), data.get('t1_3')
    adc.t2 = data['t2_1'], data.get('t2_2')
    eris = _ChemistsERIs(adc, data)
    shared = data.get('imds')
    if 'imds-0' in data:
        count = sum(key.startswith('imds-') for key in data)
        shared = tuple(data[f'imds-{i}'] for i in range(count))
    for i, shift, checkpoint in jobs:
        try:
            (folder / f'job-{i}').unlink()
        except FileNotFoundError:
            continue
        guess = data['guess'][i] if 'guess' in data else None
        row = kadc_driver.solve_kpoint(adc, eris, shared, shift, nroots, guess)
        np.savez(folder / f'root-{i}.npz', *row)
        kadc_driver.save_result(checkpoint, row)
        del row
        adc._reset_momentum_cache()


if __name__ == '__main__':
    path, *args = json.load(sys.stdin)
    _worker(Path(path), *args)
