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

"""Compatibility imports for the restricted EA driver."""

from pyscf.pbc.adc import kadc_rhf_ea
from pyscf.pbc.adc.kadc_rhf_ea import KRADCEA

__all__ = ['KRADCEA']


def __getattr__(name):
    """Resolve older imports of module helpers from the restricted driver."""
    return getattr(kadc_rhf_ea, name)
