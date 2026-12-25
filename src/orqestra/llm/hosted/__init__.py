"""Nothing: provider-hosted tools are in orqestra.hosted, which works today.

PLANNED, NOT BUILT (n/a). Importing this module raises ``ModuleNotBuiltError`` (an ``ImportError``).
"""

from orqestra.core.errors import raise_not_built

raise_not_built('orqestra.llm.hosted', 'nothing: provider-hosted tools are in orqestra.hosted, which works today', 'n/a')
