"""Ingest pipeline.

Loads Google Willow circuits + measurement records and derives detection events
and observable flips.

Method order:
    willow.py     -> load circuits and measurement records
    detectors.py  -> measurement -> detector conversion via Stim
    dataset.py    -> enumerate (distance, basis, orientation) configs
"""
