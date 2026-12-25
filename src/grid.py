"""Turns latitude and longitude into grid cell ids, and back into cell centers."""
import numpy as np

from config import CELL_DEG, LAT_MAX, LAT_MIN, LON_MAX, LON_MIN

N_ROWS = int(round((LAT_MAX - LAT_MIN) / CELL_DEG))
N_COLS = int(round((LON_MAX - LON_MIN) / CELL_DEG))


def cell_id(lat, lon):
    """Map coordinates (scalars or arrays) to an integer cell id, row major from the south west corner."""
    row = np.floor((np.asarray(lat) - LAT_MIN) / CELL_DEG).astype(int)
    col = np.floor((np.asarray(lon) - LON_MIN) / CELL_DEG).astype(int)
    return row * N_COLS + col


def cell_centers():
    """List of (cell_id, center_lat, center_lon) for every cell in the box."""
    centers = []
    for row in range(N_ROWS):
        for col in range(N_COLS):
            lat = LAT_MIN + (row + 0.5) * CELL_DEG
            lon = LON_MIN + (col + 0.5) * CELL_DEG
            centers.append((row * N_COLS + col, lat, lon))
    return centers
