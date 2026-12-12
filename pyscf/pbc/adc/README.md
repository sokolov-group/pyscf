# Periodic ADC development guide

The public restricted drivers are `KRADCBase`, `KRADCIP`, `KRADCEA` and
`KRADCEE`. Import them from `pyscf.pbc.adc`. The abstract `KADCBase` drives
the calculation for any reference family. Periodic unrestricted ADC is
still to be implemented.

Choose the sector when constructing the solver. For example, given a
converged periodic KRHF reference `kmf`, solve for three ionization roots
at the first k point with

```python
from pyscf.pbc.adc import KRADCIP

model = KRADCIP(kmf)
energies, vectors, strengths, amplitudes = model.kernel(nroots=3, kptlist=[0])
```

Use `KRADCEA` for attachment or `KRADCEE` for neutral excitations. For EE,
`kptlist` selects momentum transfers and the last two results are oscillator
strengths and transition densities.

## Follow one Davidson iteration

1. `KADCBase.kernel` prepares the reference once. It validates the list of
   requested sectors and publishes the results in that order. Repeated
   sector indices can have different starting guesses.
2. `kadc_solver.solve_sectors` restores completed jobs and calls
   `_shared_imds(eris)` once if any sectors remain.
3. For each pending sector, `solve_one` calls `gen_matvec` once to obtain
   a callable and the diagonal. Davidson repeatedly calls the callable
   with a flat trial vector. No dense doubles matrix is required.
4. The restricted actions call `kadc_tensor.start_sigma` to apply the
   singles block and view the trial and output as shaped tensors.
   The caller must initialize every doubles row or use
   `zero_doubles=True` before accumulating into that block.
5. The driver applies its metric and evaluates any requested properties.
   Saved root vectors are rows. The property interface takes columns.

## Choose the right place for a change

| Responsibility | Files |
| --- | --- |
| Spin-independent kernel and initial guesses | `kadc_driver.py` |
| Formatted output and CSV table records | `kadc_logging.py` |
| Davidson, result allocation and checkpoint scheduling | `kadc_solver.py` |
| Tensor backend and two-block vector views | `kadc_tensor.py` |
| Restricted SCF handling and orbital padding | `kadc_base.py` |
| Restricted reference integrals and amplitudes | `kadc_ao2mo.py`, `kadc_amplitudes.py` |
| Restricted worker serialization and memory estimates | `kadc_parallel.py` |
| IP and EA singles builders, batched and streaming contractions | `kadc_rhf_ip.py`, `kadc_rhf_ea.py` |
| Charged batching, spin metric and degeneracy handling | `kadc_charged.py` |
| Singlet EE actions and transition densities | `kadc_rhf_ee.py`, `kadc_ee_terms.py` |
| Momentum planning and block access | `lib.py`, `kadc_batch.py` |

### Why separate charged and neutral actions?

A hole is an electron removed from an occupied orbital. A particle is an
electron placed in a virtual orbital. Each sector fixes one crystal
momentum modulo a reciprocal lattice vector. The following axes describe
the stored restricted tensors before C-order flattening.

| Sector | Fixed momentum | Singles axes | Doubles axes |
| --- | --- | --- | --- |
| IP | Removed electron | `i` | `ka, kj, a, j, k` |
| EA | Added electron | `a` | `ki, ka, i, a, b` |
| EE | Hole minus particle | `ki, i, a` | `ki, kj, ka, i, j, a, b` |

For IP and EA, the singles momentum is fixed. Build the one-hole or
one-particle matrices for the mesh once and select one block per sector.
The charged batched action enumerates two independent doubles momenta.
IP and EA use different contractions and exchange partners. Only IP
reverses the overall removal-pole sign.

For EE, fixing a transfer still leaves the hole momentum free. Two
different particle-hole pairs with the same transfer can couple, including
at zero transfer. The EE driver can reuse occupied and virtual corrections
across transfers when memory permits. It assembles the pair-space singles
matrix for each transfer. Its doubles have three independent momenta.
The charged loop bounds and the charged transition operator therefore do
not apply. EE uses its own singlet metric and transition densities.

For the charged conventions, see Banerjee and Sokolov
[2021, Sec. III](https://doi.org/10.1063/5.0040317) and
[2022, Eqs. (4)–(8)](https://doi.org/10.1021/acs.jctc.2c00565).
The EE tables follow the molecular implementation in
`pyscf.adc.radc_ee`. See `KRADCEE._momentum_maps` for the transfer sign.

## Charged poles and orbital phases

Rephasing an MO changes tensor components. A particle carries its MO phase
and a hole carries the conjugate phase. The Hamiltonian action must return
the same configuration phases as its trial vector. The transition matrix
maps these to orbital phases, which cancel in the squared amplitudes.

Right eigenvectors from nonsymmetric Davidson can be nonorthogonal at a
degenerate pole. With properties enabled, the charged solver normalizes
the stored roots in the spin metric. Within consecutive roots differing
from the first by at most `1e-10` Hartree, it solves the small generalized
eigenproblem for the transition overlap using the metric Gram matrix.
The resulting basis orders strengths from largest to smallest. The sum
over the complete degenerate space is independent of that basis. Request
enough roots to include the full multiplet. See `test/test_kadc_phases.py`.

The previous checkpoint format predates these corrections. Its files are
left intact and the new solver computes fresh results on the first run.

## Choose a log format

At PySCF INFO verbosity the default `table_format='aligned'` centers the
columns between title and footer lines. For unpadded, quoted CSV records
inside the same PySCF log, use

```python
model.set(verbose=4, table_format='csv')
```

This changes only table records. Other PySCF messages still use the
driver's output stream. To obtain just a table as a list of strings, use
`pyscf.pbc.adc.kadc_logging.table_lines(data, table_format='csv')`.
Short columns are padded with empty fields.

## Add a reference family

Start a future `KUADCBase` directly from `KADCBase` in a separate
`kadc_uhf.py` module. Keep the KUHF reference and spin labels intact.
`KRADCBase._init_from_scf` converts nonrestricted references with
`to_rhf()`. Its orbital dimensions, padding, and spin factors assume a
restricted reference.

1. Bind the reference, mesh, logging and memory settings. Call
   `_init_solver('adc_kadc_UADC_')` for a fresh object. Implement
   `_compute_reference(eris)` to populate amplitudes and `e_corr` and return
   the integral owner. Verify `kernel(0)` first.
2. Define a packing order for each sector, including mixed-spin blocks,
   and document the momentum implied by every omitted index. Implement
   `vector_size()`, `_result_dtype()` and `_transition_shape(nroots)`.
   The solver allocates one common vector length across requested sectors.
   Use `_project_guess(vector, kshift)` for inactive entries in padded
   layouts. The input is a private writable vector.
3. Set `_strength_label` on each concrete excitation driver. Implement
   `gen_matvec(kshift, imds, eris)` returning an action and diagonal in
   identical packing order. Override `_shared_imds` for reusable tensors
   and `_reset_sector_cache` for any cached maps. The two-block helper is
   optional. The molecular `pyscf.adc.uadc_ip` packs two singles and four
   doubles spin blocks, for example.
4. Validate the metric in `_prepare_root_vectors` and implement
   `get_properties(kshift, U, nroots, *, energies)`. Evaluate spin channels
   explicitly. The factor of two in restricted charged pole strengths
   assumes equivalent channels.
5. The default `_sector_backend()` selects serial execution. A family
   enabling workers or checkpoints must supply `settings`,
   `reference_arrays`, `worker_arrays`, `worker_count` and `solve`.
   Include every spin block and packing convention in the checkpoint
   identity. A worker must reconstruct the original spin-resolved reference.

Use `test/test_kadc_driver.py` for a small synthetic example of the driver
interface. For physical validation compare a Gamma-only open-shell case
with molecular UADC, the closed-shell limit with KRADC, and a nonzero
momentum sector with a commensurate supercell. Check energies, transition
properties, frozen orbitals and serial versus parallel results separately.

Run the package tests from the PySCF repository root with

```bash
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
    python -m unittest discover -s pyscf/pbc/adc/test -v
```
