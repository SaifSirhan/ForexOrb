"""Market data layer: append-only bars, macro context, event calendar.

ARCHITECTURE.md section 6. This package owns getting data into the bars table
and knowing whether what is in there is fresh enough to act on. It computes no
signal and places no order.
"""
