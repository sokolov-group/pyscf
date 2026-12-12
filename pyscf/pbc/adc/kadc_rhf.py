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

"""Public imports for restricted periodic ADC.

KRADCBase prepares the reference. KRADCIP and KRADCEA solve the charged
problems, while KRADCEE handles neutral singlets. The concrete classes
live in their own modules. Importing them here preserves the original API.

Notation:
    In Banerjee and Sokolov (2022), doi:10.1021/acs.jctc.2c00565,
    Eqs. (4)-(8), M is the charged effective Hamiltonian, Y its eigenvectors,
    T the transition moments, X the spectroscopic amplitudes and P the
    pole strengths. The driver stores energies in E (Hartree) and Y in U.
    U has axes (sector, root, configuration). For one sector, U[k].T
    gives the column convention of the paper. The IP driver reports
    ionization energies after reversing the removal-pole sign.

    In EE calculations X stores transition densities, T is their flattened
    view and P contains oscillator strengths. The same attribute names
    therefore carry different physical quantities in the neutral sector.

Examples:
    >>> from pyscf.pbc.adc import kadc_rhf
    >>> issubclass(kadc_rhf.KRADCIP, kadc_rhf.KRADCBase)
    True
"""
from pyscf.pbc.adc.kadc_base import (
    KRADCBase, make_ref_rdm1, mo_splitter, orbital_number_lists,
)
from pyscf.pbc.adc.kadc_rhf_ip import KRADCIP
from pyscf.pbc.adc.kadc_rhf_ea import KRADCEA
from pyscf.pbc.adc.kadc_rhf_ee import KRADCEE

__all__ = ['KRADCBase', 'KRADCIP', 'KRADCEA', 'KRADCEE', 'make_ref_rdm1',
           'mo_splitter', 'orbital_number_lists']
