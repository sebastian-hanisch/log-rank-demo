"""Gemeinsame Fixtures: das Handbeispiel, an dem jede Einheit von Hand geprüft wird (DEMO-PLAYBOOK §1b)."""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))


@pytest.fixture
def hand():
    """Gruppe A: 1, 3, 5; Gruppe B: 2, 4, 6, alle Abholungen beobachtet. Handrechnung (Gruppe A): O = 3, E = 67/30, V = 1091/900, χ² = 529/1091."""
    return [1, 3, 5, 2, 4, 6], [1, 1, 1, 1, 1, 1], [0, 0, 0, 1, 1, 1]
