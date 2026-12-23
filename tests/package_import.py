# Copyright NTESS. See LICENSE file for details.
#
# SPDX-License-Identifier: BSD-2-Clause-Views

import exodusii


def test_package_imports() -> None:
    assert isinstance(exodusii.__version__, str)
    assert exodusii.__version__


def test_public_exports_include_version() -> None:
    assert "__version__" in exodusii.__all__
