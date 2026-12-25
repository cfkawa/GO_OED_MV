"""Quick run of the estimator-accuracy driver (experiments/estimator_accuracy/run_study.py)."""
import numpy as np

import run_study
from gooed.io import read_json
from gooed.models import make_model


def test_quick_run_of_one_design(tmp_path):
    designs = make_model('mean_variance').candidate_designs(9)
    output = tmp_path/'repeat-0.json'
    run_study.run('mean_variance', designs, 11, indices=[0], output=output, quick=True)
    saved = read_json(output)
    assert saved['status'] == 'completed' and saved['quick'] and saved['control_indices'] == [0, 4, 8]
    assert [(row['design_index'], row['level']) for row in saved['rows']] == \
        [(0, 'small'), (0, 'medium'), (0, 'large')]
    for row in saved['rows']:
        for method in ('kernel', 'kernel_mixture', 'ba'):
            assert np.isfinite(row['forward'][method]['estimate']['mean'])
        assert ('posterior' in row) == (row['level'] in run_study.POSTERIOR_LEVELS)
    # Design 0 gets the exact-posterior control at the medium budget.
    assert set(saved['rows'][1]['posterior']) >= {'mcmc', 'independent'}
    assert 'independent' not in saved['rows'][0]['posterior']
