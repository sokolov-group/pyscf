#!/usr/bin/env python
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

r"""Restricted periodic ADC reference, sector solvers and FNO constructors.

Use KRADCIP, KRADCEA or KRADCEE to select the excitation sector. All accept a
KRHF reference, a periodic Cell (Gamma by default), or another periodic ADC
object. KRADCBase computes reference amplitudes and correlation energies.
KADCBase is the abstract driver interface for additional reference families.
For frozen natural orbitals, select KRADCIPFNO, KRADCEAFNO or KRADCEEFNO.
"""
from pyscf.pbc.adc.kadc_driver import KADCBase
from pyscf.pbc.adc.kadc_base import KRADCBase
from pyscf.pbc.adc.kadc_rhf_ip import KRADCIP
from pyscf.pbc.adc.kadc_rhf_ea import KRADCEA
from pyscf.pbc.adc.kadc_rhf_ee import KRADCEE
from pyscf.pbc.adc.kadc_fno import KRADCIPFNO, KRADCEAFNO, KRADCEEFNO
