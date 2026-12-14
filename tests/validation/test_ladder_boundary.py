"""The ladder must summarize the masks used by the fits, including zero rows."""

from dataclasses import replace

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from scripts.validation import ladder_mc as ladder


def test_support_counts_a_partly_observed_psu_once():
    design = ladder.make_design(
        ladder.DesignSpec(n_strata=1, psu_per_cell=2, psu_size=3)
    )
    measure = ladder.draw_measure(design, jax.random.PRNGKey(0))
    mask = measure.mask.at[:, ladder.COL_W].set(
        jnp.array([0, 1, 1, 0, 0, 1, 0, 0, 0, 0, 0, 0])
    )
    np.testing.assert_array_equal(
        ladder._h_ww(design, replace(measure, mask=mask)), [2, 0]
    )


@pytest.mark.slow
def test_boundary_uses_drawn_masks_and_counts_every_rep(monkeypatch, capsys):
    design = ladder.make_design(
        ladder.DesignSpec(n_strata=2, psu_per_cell=2, psu_size=5)
    )
    # Supply masks unrelated to the RNG split. The first draw is also the
    # anchor template. The second has w support but no estimable w variance.
    draw = ladder.draw_measure
    calls = []

    def controlled_draw(d, key):
        data = draw(d, key)
        observed = d.psu_ids % 2 == 0
        if np.array_equal(key, jax.random.fold_in(jax.random.PRNGKey(7), 0)):
            observed = observed | (d.cell_ids < 2)
        calls.append(key)
        mask = data.mask.at[:, ladder.COL_W].set(observed.astype(float))
        return replace(data, mask=mask)

    monkeypatch.setattr(ladder, "draw_measure", controlled_draw)
    with pytest.warns(UserWarning, match="not positive-definite"):
        arm = ladder.run_arm(design, "stratified", n_reps=2, seed=7, record_h_ww=True)
    records = arm.study.records
    np.testing.assert_array_equal(records.extra["H_ww"], [[2, 2, 1, 1], [1, 1, 1, 1]])
    ladder.h_boundary_readout(records, "fixture")
    assert len(calls) == 3
    assert capsys.readouterr().out == (
        "|H-boundary fixture | mean share H_ww<2: 0.750 | all-zero-V_ww-row reps: 1/2 |\n"
    )
