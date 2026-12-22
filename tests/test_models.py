# Copyright 2025 Chaitanya Agrawal
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from qml_benchmarks.models import XGBoost
from qml_benchmarks.models.qlstm import QuantumLayer, circuit_over_batch


@pytest.mark.parametrize("labels", [(-1, 1), (0, 1)])
def test_xgboost_predicts_in_the_original_labels(labels):
    X = np.random.default_rng(0).normal(size=(100, 2))
    y = np.where(X[:, 0] > 0, labels[1], labels[0])

    model = XGBoost(n_estimators=20).fit(X, y)

    assert set(model.predict(X)) == set(labels)
    assert model.score(X, y) > 0.95


def test_quantum_circuit_matches_the_analytic_expectation():
    rng = np.random.default_rng(0)
    x, theta = rng.normal(size=(5, 3)), rng.normal(size=3)

    np.testing.assert_allclose(circuit_over_batch(x, theta), np.cos(x + theta), atol=1e-10)


def test_every_qubit_contributes_to_the_quantum_layer():
    x = jnp.array(np.random.default_rng(0).normal(size=(5, 4)))
    layer = QuantumLayer(hidden_dim=4)
    params = layer.init(jax.random.PRNGKey(0), x)

    gradient = jax.grad(lambda values: layer.apply(params, values).sum())(x)

    assert (np.abs(gradient).max(axis=0) > 1e-6).all()
