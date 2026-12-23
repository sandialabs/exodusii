# Copyright NTESS. See LICENSE file for details.
#
# SPDX-License-Identifier: BSD-2-Clause-Views

from pathlib import Path

import pytest


@pytest.fixture(scope="function")
def datadir() -> Path:
    return Path(__file__).resolve().parent / "data"
