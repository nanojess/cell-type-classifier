"""CLI subcommand modules for ``cellclf``.

One file per subcommand. ``main.py`` imports each subcommand
function explicitly into its defopt registry — there is no
auto-discovery. To add a subcommand: drop a module in here that
exports a single top-level function, then register it in
``cellclf.main``.
"""
