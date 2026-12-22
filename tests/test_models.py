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

import numpy as np
import pytest

from qml_benchmarks.models import XGBoost


@pytest.mark.parametrize("labels", [(-1, 1), (0, 1)])
def test_xgboost_predicts_in_the_original_labels(labels):
    X = np.random.default_rng(0).normal(size=(100, 2))
    y = np.where(X[:, 0] > 0, labels[1], labels[0])

    model = XGBoost(n_estimators=20).fit(X, y)

    assert set(model.predict(X)) == set(labels)
    assert model.score(X, y) > 0.95
