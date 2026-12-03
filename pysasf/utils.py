#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on jul 2024

@author: tiagoburiol
@coworker: buligonl; josue@sehnem.com
"""

try:
    from IPython.display import clear_output
except ImportError:  # IPython is optional: outside Jupyter there is nothing to clear
    def clear_output(wait=False):
        return None
