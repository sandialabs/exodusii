# Copyright NTESS. See LICENSE file for details.
#
# SPDX-License-Identifier: BSD-2-Clause-Views

import numpy as np
import pytest

from exodusii.mesh.elements import element_factory
from exodusii.mesh.geometry import bounding_box
from exodusii.mesh.geometry import characteristic_element_length
from exodusii.mesh.geometry import connected_average
from exodusii.mesh.geometry import element_volumes
from exodusii.mesh.geometry import entity_centers
from exodusii.mesh.geometry import nodal_volumes


def test_connected_average_scalar_values() -> None:
    conn = np.asarray([[0, 1], [1, 2]], dtype=int)
    values = np.asarray([1.0, 3.0, 5.0])

    result = connected_average(conn, values)

    assert result.shape == (2,)
    assert np.allclose(result, [2.0, 4.0])


def test_connected_average_vector_values() -> None:
    conn = np.asarray([[0, 1], [1, 2]], dtype=int)
    values = np.asarray([[0.0, 0.0], [2.0, 4.0], [4.0, 8.0]], dtype=float)

    result = connected_average(conn, values)

    assert result.shape == (2, 2)
    assert np.allclose(result, [[1.0, 2.0], [3.0, 6.0]])


def _legacy_connected_average(conn: np.ndarray, values: np.ndarray) -> np.ndarray:
    # exodusii < 2 util.compute_connected_average, verbatim algorithm.
    out = np.zeros((len(conn), values.shape[1]))
    for e, ix in enumerate(conn):
        for dim in range(values.shape[1]):
            out[e, dim] = values[ix, dim].sum() / conn.shape[1]
    return out


@pytest.mark.parametrize("nodes_per_entity", [2, 3, 4, 8, 27])
def test_connected_average_bitwise_matches_legacy(nodes_per_entity: int) -> None:
    # Element centers are used as exact dictionary keys downstream (alegra
    # xmhd_vrod); mean(axis=1) differs from the legacy sum()/n in the last bit.
    rng = np.random.default_rng(nodes_per_entity)
    coords = rng.uniform(-1.0e-4, 1.0e-4, size=(500, 3))
    conn = rng.integers(0, 500, size=(300, nodes_per_entity))

    assert np.array_equal(connected_average(conn, coords), _legacy_connected_average(conn, coords))
    assert np.array_equal(
        connected_average(conn, coords[:, 0]),
        np.asarray([coords[ix, 0].sum() / nodes_per_entity for ix in conn]),
    )


def test_connected_average_legacy_known_value() -> None:
    # Values where mean(axis=1) and the legacy contiguous sum disagree.
    values = np.asarray([[0.1], [0.2], [0.3], [0.4], [0.5], [0.6], [0.7], [1.0e-17]], dtype=float)
    conn = np.arange(8).reshape(1, 8)

    assert connected_average(conn, values)[0, 0] == values[:, 0].sum() / 8


def test_connected_average_rejects_bad_connectivity_rank() -> None:
    with pytest.raises(ValueError, match="connectivity must be a two-dimensional array"):
        connected_average([0, 1, 2], [1.0, 2.0, 3.0])


def test_connected_average_rejects_empty_entities() -> None:
    with pytest.raises(ValueError, match="at least one node"):
        connected_average(np.empty((2, 0), dtype=int), [1.0, 2.0, 3.0])


def test_connected_average_rejects_bad_values_rank() -> None:
    conn = np.asarray([[0, 1]], dtype=int)
    values = np.zeros((2, 2, 2), dtype=float)

    with pytest.raises(ValueError, match="values must be"):
        connected_average(conn, values)


def test_connected_average_rejects_negative_connectivity() -> None:
    conn = np.asarray([[0, -1]], dtype=int)

    with pytest.raises(IndexError, match="negative indices"):
        connected_average(conn, [1.0, 2.0])


def test_connected_average_rejects_out_of_range_connectivity() -> None:
    conn = np.asarray([[0, 2]], dtype=int)

    with pytest.raises(IndexError, match="outside values"):
        connected_average(conn, [1.0, 2.0])


def test_entity_centers() -> None:
    conn = np.asarray([[0, 1, 2, 3]], dtype=int)
    coords = _unit_square_quad()

    result = entity_centers(conn, coords)

    assert result.shape == (1, 2)
    assert np.allclose(result[0], [0.5, 0.5])


def test_element_volumes_quad() -> None:
    conn = np.asarray([[0, 1, 2, 3]], dtype=int)
    coords = _unit_square_quad()

    result = element_volumes("quad4", conn, coords)

    assert result.shape == (1,)
    assert result[0] == pytest.approx(1.0)


def test_element_volumes_two_quads() -> None:
    coords = np.asarray(
        [[0.0, 0.0], [1.0, 0.0], [2.0, 0.0], [0.0, 1.0], [1.0, 1.0], [2.0, 1.0]], dtype=float
    )
    conn = np.asarray([[0, 1, 4, 3], [1, 2, 5, 4]], dtype=int)

    result = element_volumes("quad4", conn, coords)

    assert np.allclose(result, [1.0, 1.0])


def test_element_volumes_hex() -> None:
    conn = np.asarray([[0, 1, 2, 3, 4, 5, 6, 7]], dtype=int)
    coords = _unit_cube_hex()

    result = element_volumes("hex8", conn, coords)

    assert result.shape == (1,)
    assert result[0] == pytest.approx(1.0)


def test_element_volumes_hex_vectorised_path_matches_element() -> None:
    from exodusii.mesh.elements import Hex8

    rng = np.random.default_rng(3)
    base = _unit_cube_hex()
    coords = np.concatenate([base + 0.15 * rng.standard_normal(base.shape) for _ in range(5)])
    conn = np.arange(40).reshape(5, 8)

    for name in ("hex8", "HEX", b"hex8"):
        result = element_volumes(name, conn, coords)
        assert np.array_equal(result, [Hex8(coords[ix]).volume for ix in conn])


def test_nodal_volumes_quad() -> None:
    conn = np.asarray([[0, 1, 2, 3]], dtype=int)
    coords = _unit_square_quad()

    result = nodal_volumes("quad4", conn, coords)

    assert result.shape == (4,)
    assert np.allclose(result, [0.25, 0.25, 0.25, 0.25])


def test_nodal_volumes_two_quads_shared_nodes() -> None:
    coords = np.asarray(
        [[0.0, 0.0], [1.0, 0.0], [2.0, 0.0], [0.0, 1.0], [1.0, 1.0], [2.0, 1.0]], dtype=float
    )
    conn = np.asarray([[0, 1, 4, 3], [1, 2, 5, 4]], dtype=int)

    result = nodal_volumes("quad4", conn, coords)

    assert np.allclose(result, [0.25, 0.5, 0.25, 0.25, 0.5, 0.25])


def test_nodal_volumes_accepts_explicit_num_nodes() -> None:
    conn = np.asarray([[0, 1, 2, 3]], dtype=int)
    coords = _unit_square_quad()

    result = nodal_volumes("quad4", conn, coords, num_nodes=5)

    assert result.shape == (5,)
    assert result[-1] == 0.0


def test_nodal_volumes_rejects_negative_num_nodes() -> None:
    conn = np.asarray([[0, 1, 2, 3]], dtype=int)
    coords = _unit_square_quad()

    with pytest.raises(ValueError, match="num_nodes must be nonnegative"):
        nodal_volumes("quad4", conn, coords, num_nodes=-1)


def test_nodal_volumes_rejects_out_of_range_num_nodes() -> None:
    conn = np.asarray([[0, 1, 2, 3]], dtype=int)
    coords = _unit_square_quad()

    with pytest.raises(IndexError, match="outside num_nodes"):
        nodal_volumes("quad4", conn, coords, num_nodes=3)


def test_characteristic_element_length_2d() -> None:
    conn = np.asarray([[0, 1, 2, 3]], dtype=int)
    coords = _unit_square_quad()

    result = characteristic_element_length("quad4", conn, coords)

    assert result == pytest.approx(1.0)


def test_characteristic_element_length_3d() -> None:
    conn = np.asarray([[0, 1, 2, 3, 4, 5, 6, 7]], dtype=int)
    coords = _unit_cube_hex()

    result = characteristic_element_length("hex8", conn, coords)

    assert result == pytest.approx(1.0)


def test_characteristic_element_length_rejects_empty_mesh() -> None:
    conn = np.empty((0, 4), dtype=int)
    coords = _unit_square_quad()

    with pytest.raises(ValueError, match="empty mesh"):
        characteristic_element_length("quad4", conn, coords)


def test_characteristic_element_length_rejects_bad_dimension() -> None:
    conn = np.asarray([[0, 1, 2, 3]], dtype=int)
    coords = _unit_square_quad()

    with pytest.raises(ValueError, match="dimension must be positive"):
        characteristic_element_length("quad4", conn, coords, dimension=0)


def test_bounding_box() -> None:
    coords = np.asarray([[1.0, 2.0, 3.0], [-1.0, 4.0, 0.0], [2.0, -2.0, 5.0]], dtype=float)

    lower, upper = bounding_box(coords)

    assert np.allclose(lower, [-1.0, -2.0, 0.0])
    assert np.allclose(upper, [2.0, 4.0, 5.0])


def test_bounding_box_rejects_empty_coordinates() -> None:
    with pytest.raises(ValueError, match="empty coordinates"):
        bounding_box(np.empty((0, 2), dtype=float))


def test_bounding_box_rejects_bad_coordinate_rank() -> None:
    with pytest.raises(ValueError, match="coordinates must be a two-dimensional array"):
        bounding_box([0.0, 1.0])


def test_bounding_box_rejects_empty_spatial_dimension() -> None:
    with pytest.raises(ValueError, match="at least one spatial dimension"):
        bounding_box(np.empty((2, 0), dtype=float))


def _unit_square_quad() -> np.ndarray:
    return np.asarray([[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]], dtype=float)


def _unit_cube_hex() -> np.ndarray:
    return np.asarray(
        [
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [1.0, 1.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
            [1.0, 0.0, 1.0],
            [1.0, 1.0, 1.0],
            [0.0, 1.0, 1.0],
        ],
        dtype=float,
    )


@pytest.mark.parametrize(
    ("element_type", "nodes"),
    [("quad4", 4), ("tri3", 3), ("tri6", 6), ("tet4", 4), ("tetra10", 10), ("hex20", 20)],
)
def test_vectorized_volumes_equal_element_volumes(element_type: str, nodes: int) -> None:
    rng = np.random.default_rng(3)
    coords = rng.random((30, 3))
    coords[:15, 2] = 0.5  # the first rows are planar, the rest are not
    conn = np.array(
        [rng.permutation(15 if row < 5 and nodes <= 15 else 30)[:nodes] for row in range(10)]
    )
    expected = [element_factory(element_type, coords[row]).volume for row in conn]
    result = element_volumes(element_type, conn, coords)
    if element_type.startswith("tet"):
        # The triple product's rounding depends on the BLAS kernel.
        np.testing.assert_allclose(result, expected, rtol=0.0, atol=1e-15)
    else:
        np.testing.assert_array_equal(result, expected)


def test_nodal_volumes_conserve_the_volume_of_a_collapsed_element() -> None:
    coords = np.array([[0.0, 0.0], [1.0, 0.0], [1.0, 1.0]])
    np.testing.assert_allclose(nodal_volumes("quad4", [[0, 1, 2, 2]], coords), [0.125, 0.125, 0.25])
