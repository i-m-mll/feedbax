"""Tests for feedbax.mechanics.model_builder."""

from feedbax.mechanics.model_builder import ChainConfig
from feedbax.mechanics.muscle_config import default_6muscle_2link_topology


class TestChainConfig:
    def test_n_muscles_default(self):
        cfg = ChainConfig(n_joints=3)
        assert cfg.n_muscles == 6  # 3 joints * 2 muscles/joint

    def test_n_muscles_custom_topology(self):
        topo = default_6muscle_2link_topology()
        cfg = ChainConfig(n_joints=2, muscle_topology=topo)
        assert cfg.n_muscles == 6
