"""CSV export of matrices (for copying to the clipboard)."""
from __future__ import annotations

import csv
import io
from typing import Sequence


def matrix_to_csv(
    matrix: Sequence[Sequence[int]],
    row_labels: Sequence[str],
    col_labels: Sequence[str],
) -> str:
    """Matrix with a header row and a label column, as CSV text."""
    buffer = io.StringIO()
    writer = csv.writer(buffer, lineterminator="\n")
    writer.writerow([""] + list(col_labels))
    for label, row in zip(row_labels, matrix):
        writer.writerow([label] + list(row))
    return buffer.getvalue()
