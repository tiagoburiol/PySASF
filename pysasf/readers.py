#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on jul 2024

@author: tiagoburiol
@coworker: buligonl; josue@sehnem.com
"""

import os

import pandas as pd

def read_datafile(filename):
    ext = os.path.splitext(str(filename))[1].lower()
    if ext == '.xlsx':
        return pd.read_excel(filename)
    if ext == '.csv':
        return pd.read_csv(filename)
    raise ValueError(f"Unsupported data file {filename!r}: "
                     "expected a '.xlsx' or '.csv' file.")
