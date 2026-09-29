"""Compatibility shim.

The planned project structure uses `models.world_model` (singular). This module
keeps old imports alive while the team migrates code.
"""

from models.world_model.rssm import *  # noqa: F401,F403
