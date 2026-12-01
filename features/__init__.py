"""Point-in-time feature engineering (ARCHITECTURE.md §5, §12 item 5).

Import this package for its name, not for its contents: nothing here is loaded
at package scope, for the same reason `harness/__init__.py` imports nothing.
The alert path runs on the GUI thread and on a scheduler tick, and it must not
pay for a research stack — a pandas feature matrix is built by whoever asks for
it, via `features.base.build`.

    from features import base
    from features import timing, volatility, momentum   # these register features

Families are ordered by how much they are already believed: `timing` is the one
§3 proved has real conditional structure, `volatility` is the 2.5x spread that
made this redesign necessary, `momentum` and `cross_asset` are candidates the
spine has never scored. Registering a feature here earns it a measurement, not
a verdict.
"""
