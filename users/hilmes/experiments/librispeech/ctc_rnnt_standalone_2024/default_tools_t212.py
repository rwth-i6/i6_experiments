"""
Tool pins for the torch-2.12 studies (native compile, RF port); the default pins stay in default_tools.py.
"""
from i6_core.tools.git import CloneGitRepositoryJob

# newest upstream MiniReturnn (2026-04-28): py-to-pickle.cpp builds with gcc 13 of the torch-2.12 image;
# own hash (the default root has hash_overwrite and local edits in its clone job)
MINI_RETURNN_ROOT_C737 = CloneGitRepositoryJob(
    "https://github.com/JackTemaki/MiniReturnn", commit="c737d6216067ec0d4f674ac4cfb84acff168dfdb"
).out_repository.copy()
MINI_RETURNN_ROOT_C737.hash_overwrite = "MINI_RETURNN_ROOT_c737d621"
