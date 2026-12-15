# ===----------------------------------------------------------------------=== #
# Copyright (c) 2026, Modular Inc. All rights reserved.
#
# Licensed under the Apache License v2.0 with LLVM Exceptions:
# https://llvm.org/LICENSE.txt
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ===----------------------------------------------------------------------=== #
"""Options and markers for ``test_scripts.py``."""

from __future__ import annotations

from pathlib import Path

import pytest


def pytest_addoption(parser: pytest.Parser) -> None:
    parser.addoption(
        "--hub",
        action="store_true",
        help="Run the tests that download checkpoints from the Hub",
    )
    parser.addoption(
        "--hf-id",
        default="HuggingFaceTB/SmolLM2-135M",
        help="Hub model the smoke tests inspect and scaffold",
    )
    parser.addoption(
        "--gemma4-hf-id",
        default="google/gemma-4-12B-it",
        help="Ungated Gemma 4 checkpoint the registered-donor smoke test "
        "scaffolds from gemma4_modulev3",
    )
    parser.addoption(
        "--snapshot-dir",
        type=Path,
        help="Compare each rendered skeleton with <dir>/<donor>-<arch>/",
    )
    parser.addoption(
        "--update-snapshot",
        action="store_true",
        help="Write the rendered skeletons to --snapshot-dir",
    )


def pytest_configure(config: pytest.Config) -> None:
    config.addinivalue_line(
        "markers", "smoke: runs a script as a subprocess; needs MAX"
    )
    config.addinivalue_line(
        "markers", "hub: downloads a checkpoint from the Hub; off by default"
    )


def pytest_collection_modifyitems(
    config: pytest.Config, items: list[pytest.Item]
) -> None:
    """Skip ``@pytest.mark.hub`` tests unless ``--hub`` is passed."""
    if config.getoption("--hub"):
        return
    skip = pytest.mark.skip(reason="downloads a checkpoint; pass --hub")
    for item in items:
        if "hub" in item.keywords:
            item.add_marker(skip)
