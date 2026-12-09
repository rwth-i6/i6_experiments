"""
v17 (qat_0711/claude/memristor_v17_dynmic_prec) unchanged, only under its own module path so that the
torch-2.12 eager control training (native compile study, 2026-10-07) gets its own hash.
Checkpoints are plain v17 checkpoints; recognition uses the v17 module.
"""

from ..qat_0711.claude.memristor_v17_dynmic_prec import *  # noqa: F401,F403
