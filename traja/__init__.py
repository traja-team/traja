import logging

from traja import dataset, models

from .accessor import TrajaAccessor
from .cleaning import fill_gaps, find_stops, remove_jumps
from .frame import TrajaCollection, TrajaDataFrame
from .parsers import from_df, read_file
from .plotting import *
from .trajectory import *

__author__ = "justinshenk"
__version__ = "25.0.3"

logging.basicConfig(level=logging.INFO)


def set_traja_axes(axes: list):
    TrajaAccessor._set_axes(axes)
