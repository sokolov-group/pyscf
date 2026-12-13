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

## Read the package by responsibility

Start with [`__init__.py`](__init__.py) for public imports. Choose a sector
class first, then set `model.method` to `'adc(2)'`, `'adc(2)-x'` or
`'adc(3)'`. The first diagram shows inheritance, with each arrow pointing
from a base class to a more specialized class.

```mermaid
flowchart TD
    driver["KADCBase · kadc_driver.py"] --> base["KRADCBase · kadc_base.py"]
    base --> sector["_KRADCSector · kadc_sector.py"]
    sector --> charged["_KRADCCharged · kadc_charged.py"]
    sector --> ee["KRADCEE · kadc_rhf_ee.py"]
    charged --> ip["KRADCIP · kadc_rhf_ip.py"]
    charged --> ea["KRADCEA · kadc_rhf_ea.py"]
```

### Where a new operation belongs

| Who uses it? | Owner | Examples |
| --- | --- | --- |
| Any spin reference | `KADCBase` | Root requests, guesses and result order |
| Any KRHF calculation, including the ground state | `KRADCBase` | Orbital padding, integrals and amplitude storage |
| All restricted excitation sectors | `_KRADCSector` | Vector size, root shape checks and normalization with the sector metric |
| Both charged sectors | `_KRADCCharged` | Charged diagonal, padding, spin metric, pole strengths and state densities |
| One sector | `KRADCIP`, `KRADCEA` or `KRADCEE` | Orbital roles, contraction equations, worker inputs and memory requirements |

Each charged class supplies the pair and spectator orbital spaces. IP pairs
two holes with one particle. EA pairs two particles with one hole. The same
indexing loop can mask padding and build the diagonal in both layouts.
The two drivers still allocate their own blocks and use different
contractions. Only EE stores the flattened transition density `T`, the
momentum maps and optical settings. Converting an EE object to another EE
object copies the optical settings and starts with empty caches.

### Trace a calculation

For IP and EA, `get_imds` builds the singles blocks for all sectors
together. EE shares occupied and virtual corrections
when memory allows and calls `get_imds` for each momentum transfer.
Each pending sector builds its matrix action once. Davidson reuses it
to evaluate trial vectors. A reference-only call stops after the
correlation energy.

```mermaid
flowchart TD
    start["kadc_driver.py · kernel"] --> ref["kadc_base.py · _compute_reference"]
    ref --> eri["kadc_ao2mo.py · AO2MO"]
    eri --> amp["kadc_amplitudes.py · amplitudes and correlation_energy"]
    amp -->|positive root count| jobs["kadc_solver.py · solve_sectors"]
    jobs -->|pending sectors| common["Build shared intermediates"]
    common -->|serial| one["kadc_solver.py · solve_one"]
    common -->|parallel| workers["kadc_parallel.py · workers"]
    workers --> one
    one --> action["Sector driver · gen_matvec"]
    action --> davidson["kadc_solver.py · solve_sector"]
    davidson -->|trial vector| sigma["Sector action · matvec"]
    sigma -->|matrix product| davidson
    davidson --> roots["Normalize roots and evaluate requested properties"]
    roots --> output["kadc_driver.py · save results"]
    jobs -->|all rows restored| output
    output --> log["kadc_logging.py · log_roots"]
```

| File | Where to look |
| --- | --- |
| [kadc_driver.py](kadc_driver.py) | Validates method names on assignment. `kernel` controls the run. `_init_guess` builds unit vectors or projects supplied vectors into the active space. |
| [kadc_base.py](kadc_base.py) | `KRADCBase` prepares KRHF orbitals, frozen masks, padding and reference data. |
| [kadc_sector.py](kadc_sector.py) | `_KRADCSector` defines the restricted excitation layout, property checks and hooks for sector workers. |
| [kadc_ao2mo.py](kadc_ao2mo.py) | `AO2MO` transforms integrals in memory, on disk or by density fitting. `_ChemistsERIs` owns the resulting blocks. |
| [kadc_amplitudes.py](kadc_amplitudes.py) | Ground-state singles and doubles, including `SINGLES_AMPLITUDES_3`, the virtual ladder, scratch storage and correlation energy. |
| [kadc_solver.py](kadc_solver.py) | Restores checkpoint rows and schedules pending sectors. `solve_sector` needs only a prepared action, diagonal, guesses and solver options. |
| [kadc_parallel.py](kadc_parallel.py) | Estimates worker memory, shares arrays and launches independent sector jobs. A single sector runs in the main process. |
| [kadc_logging.py](kadc_logging.py) | Formats orbital information and root summaries as aligned tables or CSV. |

### Follow a tensor contraction

Arrows point from the code performing a calculation to the helpers or
data it uses. To trace a third-order EE term, start with `SIGMA_3`, find
`_add_sigma_terms` and follow the calls to `accumulate`.

```mermaid
flowchart TD
    ip["kadc_rhf_ip.py"] --> charged["kadc_charged.py"]
    ea["kadc_rhf_ea.py"] --> charged
    ip --> ipStream["kadc_rhf_ip_stream.py"]
    ea --> eaStream["kadc_rhf_ea_stream.py"]
    ee["kadc_rhf_ee.py"] --> batch["kadc_ee_batch.py · EEContractions"]
    ee --> terms["kadc_ee_terms.py"]
    charged --> tensor["kadc_tensor.py"]
    ee --> tensor
    charged --> context["kadc_momentum.py · MomentumContractions"]
    batch --> context
```

| File | Where to look |
| --- | --- |
| [kadc_charged.py](kadc_charged.py) | IP and EA share the diagonal, frozen-space mask, singles assembly, action loop, spin metric, state-density interface and treatment of degenerate poles. |
| [kadc_rhf_ip.py](kadc_rhf_ip.py) | Ionization blocks, hole exchange, removal sign, matrix contractions and orbital transition moments. |
| [kadc_rhf_ea.py](kadc_rhf_ea.py) | Attachment blocks, particle exchange, virtual ladders, matrix contractions and orbital transition moments. |
| [kadc_rhf_ip_stream.py](kadc_rhf_ip_stream.py) | Low-memory IP couplings and doubles interactions. |
| [kadc_rhf_ea_stream.py](kadc_rhf_ea_stream.py) | Low-memory EA couplings, doubles interactions and virtual ladder. |
| [kadc_rhf_ee.py](kadc_rhf_ee.py) | Neutral singlet momentum maps, particle–hole matrix, couplings, transition densities and oscillator strengths. |
| [kadc_ee_terms.py](kadc_ee_terms.py) | Coefficients, index strings and operand names for neutral singles, matrix products and transition densities. |
| [kadc_ee_batch.py](kadc_ee_batch.py) | Adds the neutral response momentum signs and evaluates EE terms in batches or by streaming. |
| [kadc_momentum.py](kadc_momentum.py) | `MomentumContractions` resolves momentum constraints and caches plans and tensor blocks. Its `gather` method reads batches for all sectors. |
| [kadc_tensor.py](kadc_tensor.py) | Provides optimized `einsum` and selects the batch backend. `start_sigma` forms shaped views of packed vectors and applies the singles block. |

### Trace a worker request

The driver declares its required integral blocks in `_worker_blocks` and
estimates extra memory in `_worker_extra_bytes`. The scheduler accounts
for the shared arrays and Davidson vectors separately. Only EE adds
`density_gv` and `oscillator_strength_mode` to `_worker_options` and may
pack small density-fitted `ovvv` blocks before export. The worker reopens
the arrays, reconstructs the public driver and calls `solve_one` directly.

For IP or EA, `make_action` in `kadc_charged.py` selects a momentum
batch size. If a single assignment exceeds the budget, the sector's
`_stream` module reads orbital slices. Both paths first apply the ADC(2)
terms, then the doubles interactions for ADC(2)-x and ADC(3), and
finally the ADC(3) corrections to the singles–doubles couplings.
The charged driver applies the finite-size correction and pole sign once.

### Follow the density and frozen natural orbital workflow

Frozen natural orbitals (FNOs) reduce the virtual space. Choose
`KRADCIPFNO`, `KRADCEAFNO` or `KRADCEEFNO` explicitly. Each combines the
shared FNO workflow with its sector class. Supply truncation controls as
keywords, for example `model.kernel(2, pct_occ=0.95, kptlist=[0])`.
FNO calculations rebuild integrals as the orbital space changes.

```mermaid
flowchart TD
    ref["kadc_fno.py · make_ss_rdm1"] -->|ground density| gs["kadc_rdm.py · make_ref_rdm1"]
    ref -->|selected charged roots| states["kadc_rdm.py · make_rdm1"]
    states --> ip["kadc_ip_rdm.py · IP density"]
    states --> ea["kadc_ea_rdm.py · EA density"]
    ip --> avg["Average selected densities"]
    ea --> avg
    gs --> fno["kadc_fno.py · make_fno"]
    avg --> fno
    fno --> solve["Solve in the retained space"]
    solve --> correction["Store canonical minus truncated energies"]
```

| File | Where to look |
| --- | --- |
| [kadc_rdm.py](kadc_rdm.py) | Shares doubles traces across reference and charged densities. Unpacks charged roots, restores frozen orbitals and optionally transforms to the AO basis. |
| [kadc_ip_rdm.py](kadc_ip_rdm.py) | Contracts IP eigenvectors in the one-hole and two-hole–one-particle spaces. |
| [kadc_ea_rdm.py](kadc_ea_rdm.py) | Contracts EA eigenvectors in the one-particle and two-particle–one-hole spaces. |
| [kadc_fno.py](kadc_fno.py) | Selects densities, diagonalizes the virtual density block, truncates and semicanonicalizes orbitals, and calls `compute_correction` for each cutoff. |

`_KRADCFNO._scan_thresholds` reuses a canonical density across cutoffs.
Only `_ChargedFNO` matches quasiparticle poles and stores `delta_e_qp`.
EE oscillator strengths do not enter the quasiparticle filter.

Use `ref_state=None` for a ground density, the only FNO density available
for EE. For IP or EA, `ref_state=([0], [1])` selects the first root in
sector 1. Include sector 1 in `kptlist`. With the default `if_ref_qp=True`,
root indices count only poles above `is_qp`. Set it to `False` to count all
roots. To average root 0 in sector 1 and root 2 in sector 0, use
`ref_state=([[0], [2]], [1, 0])` and request enough roots in each sector.

## Read the results

`kernel` on a conventional excitation driver returns four arrays in the
order below. A result row is a position in `kptlist`. For `kptlist=[1, 0]`,
row 0 represents sector 1. Check `model.converged` for each requested root.

| Attribute | IP and EA | EE |
| --- | --- | --- |
| `E` | Ionization or attachment energies in Hartree | Excitation energies in Hartree |
| `U` | Charged eigenvectors | Neutral eigenvectors |
| `P` | Pole strengths | Oscillator strengths |
| `X` | Spectroscopic amplitudes | Transition densities |

The charged notation follows Banerjee and Sokolov
[2022, Eqs. (4)–(8)](https://doi.org/10.1021/acs.jctc.2c00565).
Their `M` is the effective Hamiltonian and `Y` denotes eigenvectors
stored here as rows in `U`. For one result row, `U[row].T` gives the
column convention. For IP and EA, `get_trans_moments` returns the
transition matrix denoted by `T` in the paper. Only EE stores `model.T`,
a flattened view of the transition densities.

## Why separate charged and neutral actions?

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

Checkpoint entries are reused only when the reference, solver settings
and stored data match. Incompatible rows are recomputed.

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

## Calling the low-level interfaces

All sectors accept `imds=` in `get_diag` and `matvec`. For IP and EA,
pass all singles blocks from `get_imds`. For EE, supply the particle–hole
matrix for the selected momentum transfer. Use `gen_matvec` to prepare
both the callable and the diagonal from the same intermediates.

The charged `_mask_frozen` helper takes a replacement value through
`const`. Use zero for trial vectors and a large positive energy for a
Davidson diagonal. `make_ref_rdm1` is available on all KRHF drivers.
Only IP and EA expose `make_rdm1` for charged states.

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

## Find a regression test

| Question | Tests in [test/](test/) |
| --- | --- |
| Does the reference match MP2 or MP3? | [test_ground_state_energy.py](test/test_ground_state_energy.py), [test_kadc.py](test/test_kadc.py) |
| Are charged energies and strengths correct? | [test_k_ip.py](test/test_k_ip.py), [test_k_ea.py](test/test_k_ea.py), [test_kadc_phases.py](test/test_kadc_phases.py) |
| Do k-point and supercell results agree? | [IP](test/test_k_vs_supercell_ip.py), [EA](test/test_k_vs_supercell_ea.py), [larger IP](test/test_k_vs_supercell_ip_highcost.py), [larger EA](test/test_k_vs_supercell_ea_highcost.py) |
| Are neutral energies, properties and parallel results consistent? | [test_k_ee.py](test/test_k_ee.py), [test_k_ee_orders.py](test/test_k_ee_orders.py), [test_k_ee_parallel.py](test/test_k_ee_parallel.py) |
| Are APIs, examples and reference-independent hooks working? | [test_kadc_api.py](test/test_kadc_api.py), [test_kadc_driver.py](test/test_kadc_driver.py) |
| Do integral backends and contraction paths agree? | [test_kadc_integrals.py](test/test_kadc_integrals.py), [test_kadc_batch.py](test/test_kadc_batch.py) |
| Do FNO truncations and corrections agree with reference results? | [test_kadc_fno.py](test/test_kadc_fno.py) |

Run the package tests from the PySCF repository root with

```bash
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
    python -m unittest discover -s pyscf/pbc/adc/test -v
```
