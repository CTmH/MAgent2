"""Cooperative pursuit with color-specific marking and simultaneous A/B actions.

Use parallel_env() for simultaneous actions or env() for the PettingZoo AEC
interface. By default only pursuers are controlled externally. Pass
control_evaders=True to supply actions for both teams.
"""

from .heterogeneous_pursuit import env, parallel_env, raw_env  # noqa: F401
