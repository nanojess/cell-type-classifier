"""Deterministic seed derivation.

A single config-level ``seed`` fans out via :func:`derive` to every consumer
of randomness in the toolkit, so the experiment is fully reproducible from
one integer. Callers build their own RNG from the derived int — e.g.
``numpy.random.default_rng(derive(seed, "split"))`` — rather than passing
the master seed around as a ``random_state`` keyword.

This is the only place that produces a seed for downstream code, per the
CLAUDE.md load-bearing decision ("`seeding.derive(seed, purpose) -> int`
is the only way downstream code gets a seed. No `random_state` in
`split`.").
"""

from __future__ import annotations

import hashlib

# The derived value is bounded to fit a 32-bit signed integer so it is a
# drop-in ``random_state`` for sklearn and a valid seed for
# ``numpy.random.default_rng``. Both accept any non-negative int below
# ``2**32``; ``2**31`` is the tighter common floor and matches sklearn's
# historical ``check_random_state`` contract.
_DERIVED_SEED_MODULUS = 2**31


def derive(seed: int, purpose: str) -> int:
    """Derive a purpose-specific seed from the master seed.

    The mapping ``(seed, purpose) -> int`` is deterministic and stable
    across runs and platforms: the same pair always produces the same
    derived seed. Different ``purpose`` strings yield independent derived
    seeds with overwhelming probability, so consumers do not need to
    coordinate to avoid collisions.

    Args:
        seed: Master seed from the experiment config. Any Python int is
            accepted, including negative values; the bit-pattern of the
            decimal representation feeds the hash, so ``derive(0, p)``
            and ``derive(-0, p)`` agree, while ``derive(1, p)`` and
            ``derive(-1, p)`` do not.
        purpose: Short label naming the consumer (e.g. ``"split"``,
            ``"model"``, ``"bootstrap"``). Order-independent: the
            derived seed is determined entirely by the pair, not by when
            ``derive`` is called.

    Returns:
        A non-negative integer in ``[0, 2**31)``, suitable as a
        ``random_state`` for scikit-learn estimators or as a seed for
        :func:`numpy.random.default_rng`.
    """
    payload = f"{seed}\0{purpose}".encode()
    digest = hashlib.blake2b(payload, digest_size=8).digest()
    return int.from_bytes(digest, "big") % _DERIVED_SEED_MODULUS
