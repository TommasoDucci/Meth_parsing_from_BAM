#!/usr/bin/env python3
"""Make a one-page browser-like methylation PDF without SciPy/Matplotlib/OpenMP."""

from __future__ import annotations

import argparse
import io
import math
import zlib
import zipfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np


@dataclass(frozen=True)
class Matrix:
    data: np.ndarray
    indices: np.ndarray
    indptr: np.ndarray
    shape: tuple[int, int]
    fmt: str


@dataclass(frozen=True)
class Region:
    name: str
    columns: np.ndarray


PURPLE = "#7e22ce"
LIGHT_PURPLE = "#a855f7"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("matrix", help="Sparse matrix .npz in the format used in this folder")
    parser.add_argument("positions", help="Position array .npy in the format used in this folder")
    parser.add_argument("chrom", help="Chromosome label, e.g. chr10")
    parser.add_argument("--output", default="methylation_plot.pdf")
    parser.add_argument("--threshold", type=float, default=0.85)
    parser.add_argument("--max-reads", type=int, default=36, help="Maximum visual lanes in the read panel")
    parser.add_argument("--max-bins", type=int, default=500, help="Bins used for aggregate tracks")
    return parser.parse_args()


def load_sparse_npz(path: str | Path) -> Matrix:
    with zipfile.ZipFile(path) as archive:
        arrays = {name.removesuffix(".npy"): np.load(io.BytesIO(archive.read(name))) for name in archive.namelist()}
    shape = tuple(int(x) for x in arrays["shape"])
    fmt = bytes(arrays.get("format", b"csc")).decode()
    data = arrays["data"].astype(float)
    if data.size and data.max() > 1:
        data /= 255.0
    return Matrix(data=data, indices=arrays["indices"], indptr=arrays["indptr"], shape=shape, fmt=fmt)


def mapped_position_region(matrix: Matrix, positions: np.ndarray) -> Region:
    if positions.size == 0:
        raise ValueError("Position array is empty")
    if matrix.fmt == "csc":
        columns = np.flatnonzero(np.diff(matrix.indptr) > 0)
    else:
        columns = np.unique(matrix.indices)
    if columns.size == 0:
        raise ValueError("Sparse matrix has no mapped positions")
    return Region(f"{int(positions[columns[0]])}-{int(positions[columns[-1]])}", columns.astype(np.int64, copy=False))


def sub_rows(matrix: Matrix, region: Region) -> list[tuple[int, np.ndarray, np.ndarray]]:
    if matrix.fmt == "csc":
        by_row: dict[int, list[tuple[int, float]]] = {}
        for local_col, global_col in enumerate(region.columns):
            a, b = matrix.indptr[global_col], matrix.indptr[global_col + 1]
            for row, value in zip(matrix.indices[a:b], matrix.data[a:b]):
                by_row.setdefault(int(row), []).append((local_col, float(value)))
        rows = []
        for row, calls in by_row.items():
            cols = np.array([c for c, _ in calls], dtype=np.int32)
            values = np.array([v for _, v in calls], dtype=float)
            rows.append((row, cols, values))
        return rows

    rows = []
    column_to_local = {int(global_col): local_col for local_col, global_col in enumerate(region.columns)}
    mapped_column_set = set(column_to_local)
    for row in range(matrix.shape[0]):
        a, b = matrix.indptr[row], matrix.indptr[row + 1]
        cols = matrix.indices[a:b]
        values = matrix.data[a:b]
        kept = [(column_to_local[int(col)], value) for col, value in zip(cols, values) if int(col) in mapped_column_set]
        if kept:
            local_cols = np.array([col for col, _ in kept], dtype=np.int32)
            local_values = np.array([value for _, value in kept], dtype=float)
            rows.append((row, local_cols, local_values))
    return rows


def choose_reads(rows: list[tuple[int, np.ndarray, np.ndarray]], max_reads: int) -> list[tuple[int, np.ndarray, np.ndarray]]:
    if len(rows) > max_reads:
        rows = sorted(rows, key=lambda r: len(r[1]), reverse=True)[:max_reads]
    return sorted(rows, key=lambda r: (int(r[1][0]), int(r[1][-1]), r[0]))


def pack_reads(
    rows: list[tuple[int, np.ndarray, np.ndarray]],
    max_lanes: int,
    min_gap: int = 12,
) -> list[tuple[int, int, np.ndarray, np.ndarray]]:
    """Pack non-overlapping reads into visual lanes for a whole-region overview."""
    packed: list[tuple[int, int, np.ndarray, np.ndarray]] = []
    lane_ends = [-10**12 for _ in range(max_lanes)]
    sorted_rows = sorted(rows, key=lambda r: (int(r[1][0]), -len(r[1]), int(r[1][-1]), r[0]))
    for read_id, cols, values in sorted_rows:
        start = int(cols[0])
        end = int(cols[-1])
        for lane, lane_end in enumerate(lane_ends):
            if start > lane_end + min_gap:
                packed.append((lane, read_id, cols, values))
                lane_ends[lane] = end
                break
    return packed


def column_stats(rows: list[tuple[int, np.ndarray, np.ndarray]], n_cols: int, threshold: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    sums = np.zeros(n_cols, dtype=float)
    methylated = np.zeros(n_cols, dtype=float)
    counts = np.zeros(n_cols, dtype=float)
    for _, cols, values in rows:
        np.add.at(sums, cols, values)
        np.add.at(methylated, cols, values > threshold)
        np.add.at(counts, cols, 1)
    mean = np.divide(sums, counts, out=np.full(n_cols, np.nan), where=counts > 0)
    frac = np.divide(methylated, counts, out=np.full(n_cols, np.nan), where=counts > 0)
    return mean, frac, counts


def binned_column_stats(
    rows: list[tuple[int, np.ndarray, np.ndarray]],
    n_cols: int,
    threshold: float,
    max_bins: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    n_bins = min(max_bins, n_cols)
    sums = np.zeros(n_bins, dtype=float)
    methylated = np.zeros(n_bins, dtype=float)
    counts = np.zeros(n_bins, dtype=float)
    for _, cols, values in rows:
        bins = np.minimum((cols.astype(np.int64) * n_bins) // n_cols, n_bins - 1)
        np.add.at(sums, bins, values)
        np.add.at(methylated, bins, values > threshold)
        np.add.at(counts, bins, 1)
    mean = np.divide(sums, counts, out=np.full(n_bins, np.nan), where=counts > 0)
    frac = np.divide(methylated, counts, out=np.full(n_bins, np.nan), where=counts > 0)
    return mean, frac, counts


def smooth(values: np.ndarray, window: int = 17) -> np.ndarray:
    out = np.full_like(values, np.nan, dtype=float)
    half = window // 2
    for i in range(values.size):
        lo, hi = max(0, i - half), min(values.size, i + half + 1)
        chunk = values[lo:hi]
        if np.isfinite(chunk).any():
            out[i] = np.nanmean(chunk)
    return out


def pdf_escape(text: str) -> str:
    return text.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")


def rgb(hex_color: str) -> tuple[float, float, float]:
    h = hex_color.lstrip("#")
    return tuple(int(h[i : i + 2], 16) / 255 for i in (0, 2, 4))


class Canvas:
    def __init__(self, width: float = 751, height: float = 500):
        self.width = width
        self.height = height
        self.parts: list[str] = []

    def color(self, stroke: str | None = None, fill: str | None = None) -> None:
        if stroke:
            self.parts.append("%.3f %.3f %.3f RG\n" % rgb(stroke))
        if fill:
            self.parts.append("%.3f %.3f %.3f rg\n" % rgb(fill))

    def line(self, x1: float, y1: float, x2: float, y2: float, color: str = "#111111", width: float = 1.0, dash: str = "") -> None:
        self.color(stroke=color)
        self.parts.append(f"{width:.3f} w {dash} {x1:.2f} {y1:.2f} m {x2:.2f} {y2:.2f} l S [] 0 d\n")

    def rect(self, x: float, y: float, w: float, h: float, stroke: str | None = None, fill: str | None = None, width: float = 1.0) -> None:
        self.color(stroke=stroke, fill=fill)
        op = "B" if stroke and fill else "S" if stroke else "f"
        self.parts.append(f"{width:.3f} w {x:.2f} {y:.2f} {w:.2f} {h:.2f} re {op}\n")

    def circle(self, x: float, y: float, r: float, color: str) -> None:
        c = 0.55228475 * r
        self.color(fill=color)
        self.parts.append(
            f"{x+r:.2f} {y:.2f} m {x+r:.2f} {y+c:.2f} {x+c:.2f} {y+r:.2f} {x:.2f} {y+r:.2f} c "
            f"{x-c:.2f} {y+r:.2f} {x-r:.2f} {y+c:.2f} {x-r:.2f} {y:.2f} c "
            f"{x-r:.2f} {y-c:.2f} {x-c:.2f} {y-r:.2f} {x:.2f} {y-r:.2f} c "
            f"{x+c:.2f} {y-r:.2f} {x+r:.2f} {y-c:.2f} {x+r:.2f} {y:.2f} c f\n"
        )

    def polyline(self, points: list[tuple[float, float]], color: str, width: float) -> None:
        if len(points) < 2:
            return
        self.color(stroke=color)
        start = points[0]
        self.parts.append(f"{width:.3f} w {start[0]:.2f} {start[1]:.2f} m ")
        self.parts.extend(f"{x:.2f} {y:.2f} l " for x, y in points[1:])
        self.parts.append("S\n")

    def text(self, x: float, y: float, text: str, size: float = 8, color: str = "#111111", align: str = "left") -> None:
        self.color(fill=color)
        escaped = pdf_escape(text)
        approx_width = len(text) * size * 0.48
        if align == "center":
            x -= approx_width / 2
        elif align == "right":
            x -= approx_width
        self.parts.append(f"BT /F1 {size:.1f} Tf {x:.2f} {y:.2f} Td ({escaped}) Tj ET\n")

    def stream(self) -> bytes:
        return "".join(self.parts).encode("latin-1")


def x_map(col: int, n_cols: int, left: float, right: float) -> float:
    return left + (right - left) * col / max(n_cols - 1, 1)


def y_map(value: float, bottom: float, top: float) -> float:
    return bottom + (top - bottom) * max(0.0, min(1.0, value))


def draw_page(matrix: Matrix, positions: np.ndarray, region: Region, args: argparse.Namespace) -> bytes:
    all_rows = sub_rows(matrix, region)
    packed_reads = pack_reads(all_rows, args.max_reads)
    n_cols = len(region.columns)
    region_positions = positions[region.columns]
    mean, fraction, coverage = binned_column_stats(all_rows, n_cols, args.threshold, args.max_bins)
    mean_smooth = smooth(mean, window=5)
    fraction_smooth = smooth(fraction)
    n_track_bins = len(mean)

    c = Canvas()
    left, right = 34, 724
    gene_y = 472
    reads_top, reads_bottom = 438, 268
    likelihood_top, likelihood_bottom = 232, 136
    fraction_top, fraction_bottom = 126, 24

    c.line(left + 10, gene_y, right, gene_y, "#5c6f82", 1.5)
    c.text(8, gene_y + 13, args.chrom, 7, "#52616f")
    ticks = np.linspace(0, n_cols - 1, min(11, n_cols), dtype=int)
    for t in ticks:
        x = x_map(int(t), n_cols, left + 22, right - 28)
        c.line(x, 42, x, 462, "#edf2f7", 0.45)
        c.text(x, gene_y + 13, str(int(region_positions[t])), 6.2, "#334155", "center")

    c.rect(left, reads_bottom - 8, right - left, reads_top - reads_bottom + 26, "#405261", None, 1)
    if packed_reads:
        step = (reads_top - reads_bottom) / max(args.max_reads - 1, 1)
        for lane, _, cols, values in packed_reads:
            y = reads_top - lane * step
            x1 = x_map(int(cols[0]), n_cols, left + 22, right - 28)
            x2 = x_map(int(cols[-1]), n_cols, left + 22, right - 28)
            c.line(x1, y, x2, y, "#9fb4c8", 0.35)
            for col, val in zip(cols, values):
                x = x_map(int(col), n_cols, left + 22, right - 28)
                c.circle(x, y, 0.85, "#111111" if val > args.threshold else LIGHT_PURPLE)

    c.line(left, 258, right, 258, "#405261", 1)
    for i in range(24):
        x1 = left + 9 + i * (right - left - 18) / 24
        x2 = left + 9 + (i + 0.75) * (right - left - 18) / 24
        c.line(x1, 260, x2, 268, "#9ca3af", 0.55)

    c.line(left, likelihood_top, right, likelihood_top, "#333333", 0.65, "[2 2] 0 d")
    c.line(left, likelihood_bottom, right, likelihood_bottom, "#333333", 0.65, "[2 2] 0 d")
    c.text(left - 14, (likelihood_top + likelihood_bottom) / 2 - 14, "methstat", 7, "#475569", "center")
    points = []
    for col, val in enumerate(mean_smooth):
        if math.isfinite(float(val)):
            points.append((x_map(col, n_track_bins, left + 22, right - 28), y_map(float(val), likelihood_bottom, likelihood_top)))
        elif len(points) > 1:
            c.polyline(points, PURPLE, 1.15)
            points = []
    c.polyline(points, PURPLE, 1.15)
    c.rect(right - 78, likelihood_bottom + 28, 66, 31, "#d0d7de", "#ffffff", 0.7)
    c.line(right - 72, likelihood_bottom + 43, right - 50, likelihood_bottom + 43, PURPLE, 1.2)
    c.text(right - 46, likelihood_bottom + 40, "sample", 8, "#111111")
    c.text(right - 46, likelihood_bottom + 29, "mgmt sort.m", 5.5, "#334155")

    c.rect(left, fraction_bottom, right - left, fraction_top - fraction_bottom, "#405261", None, 1)
    max_cov = float(coverage.max()) if coverage.size and coverage.max() else 1.0
    for col in range(n_track_bins):
        h = 24 * coverage[col] / max_cov
        x = x_map(col, n_track_bins, left + 22, right - 28)
        c.line(x, fraction_bottom, x, fraction_bottom + h, "#edf2f7", 0.8)
    smooth_points = [
        (x_map(col, n_track_bins, left + 22, right - 28), y_map(float(val), fraction_bottom, fraction_top))
        for col, val in enumerate(fraction_smooth)
        if math.isfinite(float(val))
    ]
    c.polyline(smooth_points, PURPLE, 3.0)
    for v in np.linspace(0, 1, 6):
        y = y_map(float(v), fraction_bottom, fraction_top)
        c.line(left, y, right, y, "#eef2f7", 0.45)
        c.text(left - 6, y - 2, f"{v:.1f}", 6.5, "#64748b", "right")

    c.text(
        left + 24,
        9,
        f"{args.chrom}:{region.name} | {len(packed_reads)} reads packed in {args.max_reads} lanes / {len(all_rows)} total | threshold > {args.threshold}",
        8,
        "#334155",
    )
    return c.stream()


def write_pdf(output: str | Path, pages: list[bytes], width: int = 751, height: int = 500) -> None:
    objects: list[bytes] = []
    objects.append(b"<< /Type /Catalog /Pages 2 0 R >>")
    kids = " ".join(f"{4 + i * 2} 0 R" for i in range(len(pages)))
    objects.append(f"<< /Type /Pages /Kids [{kids}] /Count {len(pages)} >>".encode())
    objects.append(b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>")
    for i, page in enumerate(pages):
        page_obj = 4 + i * 2
        stream_obj = page_obj + 1
        objects.append(
            f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 {width} {height}] "
            f"/Resources << /Font << /F1 3 0 R >> >> /Contents {stream_obj} 0 R >>".encode()
        )
        compressed = zlib.compress(page)
        objects.append(f"<< /Length {len(compressed)} /Filter /FlateDecode >>\nstream\n".encode() + compressed + b"\nendstream")

    with open(output, "wb") as handle:
        handle.write(b"%PDF-1.4\n%\xe2\xe3\xcf\xd3\n")
        offsets = [0]
        for obj_id, obj in enumerate(objects, start=1):
            offsets.append(handle.tell())
            handle.write(f"{obj_id} 0 obj\n".encode())
            handle.write(obj)
            handle.write(b"\nendobj\n")
        xref = handle.tell()
        handle.write(f"xref\n0 {len(objects) + 1}\n0000000000 65535 f \n".encode())
        for offset in offsets[1:]:
            handle.write(f"{offset:010d} 00000 n \n".encode())
        handle.write(f"trailer\n<< /Size {len(objects) + 1} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n".encode())


def main() -> None:
    args = parse_args()
    matrix = load_sparse_npz(args.matrix)
    positions = np.load(args.positions)
    region = mapped_position_region(matrix, positions)
    page = draw_page(matrix, positions, region, args)
    write_pdf(args.output, [page])
    print(f"Wrote {Path(args.output).resolve()}")


if __name__ == "__main__":
    main()
