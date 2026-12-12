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

"""Human-readable and CSV tables for periodic ADC drivers."""

import csv
from io import StringIO
from itertools import zip_longest

from pyscf import __config__
from pyscf.data.nist import HARTREE2EV
from pyscf.lib import logger


DEFAULT_WIDTH = getattr(__config__, 'pbc_adc_line_width', 79)


def table_lines(data, title=None, width=None, *, table_format='aligned'):
    r"""Format columns as a comma-separated table, without writing to stdout.

    Args:
        data (dict): Ordered column headings and sequences of formatted cells.
        title (str, optional): Heading; the footer reads ``End of <title>``.
        width (int, optional): Minimum width of the aligned table.
        table_format (str): 'aligned' for human-readable columns or 'csv'
            for quoted CSV records without titles, padding or footers.

    Returns:
        list[str]: Printable lines. Short columns are padded with empty cells.

    Examples:
        Format and print every line of a fixed-width two-column table:

        >>> from pyscf.pbc.adc.kadc_logging import table_lines
        >>> lines = table_lines(
        ...     {'k': [0, 1], 'Energy': ['1.0', '2.0']}, title='ADC', width=24)
        >>> for line in lines:  # doctest: +NORMALIZE_WHITESPACE
        ...     print(line)
        **********ADC***********
            k    ,    Energy
            0    ,      1.0
            1    ,      2.0
        *******End of ADC*******
        >>> [[cell.strip() for cell in row.split(',')] for row in lines[1:-1]]
        [['k', 'Energy'], ['0', '1.0'], ['1', '2.0']]
        >>> all(len(line) == 24 for line in lines)
        True
        >>> table_lines({})
        []

        A missing cell is left empty; width is a minimum and grows when
        the headings or formatted values need more space:

        >>> from pyscf.pbc.adc.kadc_logging import table_lines
        >>> rows = table_lines({'k': [0, 1], 'E': ['1.0']}, width=5)
        >>> [cell.strip() for cell in rows[-1].split(',')]
        ['1', '']
    """
    if table_format not in ('aligned', 'csv'):
        raise ValueError("table_format must be 'aligned' or 'csv'.")
    if not data:
        return []
    columns = [[str(x) for x in values] for values in data.values()]
    headings = [str(x) for x in data]
    rows = zip_longest(*columns, fillvalue='')
    if table_format == 'csv':
        output = StringIO(newline='')
        writer = csv.writer(output)
        writer.writerow(headings)
        writer.writerows(rows)
        return output.getvalue().splitlines()

    # Spread unused table width evenly after sizing columns to their contents.
    widths = [max(map(len, [heading, *column]))
              for heading, column in zip(headings, columns)]
    line_width = max(
        DEFAULT_WIDTH if width is None else width,
        len(f'End of {title}') if title else 0,
        sum(widths) + 2 * (len(widths) - 1))
    padding = line_width - sum(widths) - 2 * (len(widths) - 1)
    extra, remainder = divmod(padding, len(widths))
    widths = [size + extra + (i < remainder) for i, size in enumerate(widths)]

    def row(values):
        r"""Center one row within the column widths captured by table_lines().

        Args:
            values (sequence[str]): Formatted cells, one per captured column
                width.

        Returns:
            str: Comma-space-separated row. Each cell is centered and padded to
            its assigned width; this helper performs no numeric conversion.
        """
        return ', '.join(
            f'{value:^{size}}' for value, size in zip(values, widths))

    lines = [f'{title:*^{line_width}}'] if title else []
    lines.append(row(headings))
    lines.extend(row(values) for values in rows)
    if title:
        lines.append(f"{'End of ' + title:*^{line_width}}")
    return lines


def log_table(adc, data, title=None, *, width=None):
    r"""Write a formatted ADC table through the PySCF INFO logger.

    Args:
        adc: Object supplying stdout and verbose to the PySCF logger.
        data (dict): Ordered headings and formatted cell sequences, as in
            table_lines(). Unequal column lengths are padded with empty cells.
        title (str, optional): Centered title and matching End of <title>
            footer.
        width (int, optional): Minimum aligned output width.

    Returns:
        None: Emit records at INFO level in the selected table format.

    Examples:
        >>> import io
        >>> from pyscf.lib import logger
        >>> from pyscf.pbc.adc.kadc_logging import log_table
        >>> from types import SimpleNamespace
        >>> output = io.StringIO()
        >>> model = SimpleNamespace(stdout=output, verbose=logger.INFO)
        >>> log_table(model, {'k': [0], 'E': ['1.0']}, 'ADC')
        >>> 'End of ADC' in output.getvalue()
        True
    """
    if adc.verbose < logger.INFO:
        return
    style = getattr(adc, 'table_format', 'aligned')
    for line in table_lines(data, title, width, table_format=style):
        logger.info(adc, '%s', line)


def log_roots(adc):
    """Log a row per root and sector, preserving repeated sectors."""
    if adc.verbose < logger.INFO:
        return
    table = {'Method': [], 'k': [], 'Root': [], 'Energy (Eh)': [],
             'Energy (eV)': []}
    if adc.compute_properties:
        table[adc._strength_label] = []
    table['Converged'] = []
    for position, shift in enumerate(adc._kptlist):
        for root, energy in enumerate(adc.E[position]):
            table['Method'].append(adc.method)
            table['k'].append(shift)
            table['Root'].append(root)
            table['Energy (Eh)'].append(f'{energy:.10f}')
            table['Energy (eV)'].append(f'{energy * HARTREE2EV:.8f}')
            if adc.compute_properties:
                strength = adc.P[position, root]
                table[adc._strength_label].append(f'{strength:.8f}')
            table['Converged'].append(adc.converged[position, root])
    log_table(adc, table, 'ADC calculation summary')
