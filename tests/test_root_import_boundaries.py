def test_project_onto_direction_splits_parallel_and_counterclockwise_lateral_components():
    import jax.numpy as jnp
    from feedbax.analysis.aligned import project_onto_direction

    projected = project_onto_direction(jnp.array([[[[3.0, 4.0]]]]), jnp.array([[0.0, 2.0]]))
    assert jnp.allclose(projected, jnp.array([[[[4.0, -3.0]]]]))
