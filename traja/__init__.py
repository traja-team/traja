import logging

from traja import dataset, models

from .accessor import TrajaAccessor
from .cleaning import fill_gaps, find_stops, remove_jumps
from .frame import TrajaCollection, TrajaDataFrame
from .parsers import from_df, read_file
from .plotting import *
from .pose import read_dlc, read_sleap
from .trajectory import *
from .zones import circle, in_zone, plot_zones, rectangle, zone_metrics

__author__ = "justinshenk"
__version__ = "27.0.0"

logging.basicConfig(level=logging.INFO)


def set_traja_axes(axes: list):
    TrajaAccessor._set_axes(axes)
