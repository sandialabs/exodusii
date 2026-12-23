# Copyright NTESS. See LICENSE file for details.
#
# SPDX-License-Identifier: BSD-2-Clause-Views

"""Finite-element geometry primitives.

Provides concrete element classes (:class:`Quad4`, :class:`Hex8`,
:class:`Tri3`, :class:`Tet4`, :class:`Wedge6`, :class:`Pyramid5`,
:class:`Line2`) and the
:func:`element_factory` constructor, all of which implement the
:class:`Element` protocol.  Each class supports subdivision into
sub-elements via a common interface of ``subdiv``, ``subcoord``,
``subconn``, and ``subvols`` methods.
"""

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Protocol
from typing import runtime_checkable

import numpy as np
import numpy.typing as npt

FloatArray = npt.NDArray[np.float64]
IntArray = npt.NDArray[np.int64]


@runtime_checkable
class Element(Protocol):
    """Protocol implemented by supported element geometry classes.

    All concrete element classes in this module satisfy this protocol.
    Code that operates generically on elements should accept
    ``Element`` and use only the attributes and methods defined here.

    Attributes
    ----------
    coord : ndarray of float64, shape (n_nodes, dim)
        Nodal coordinates for the element.

    Notes
    -----
    The protocol is decorated with :func:`~typing.runtime_checkable`, so
    ``isinstance(obj, Element)`` works at runtime for duck-type checking.
    """

    coord: FloatArray

    @property
    def dimension(self) -> int:
        """Spatial dimension inferred from coordinates.

        Returns
        -------
        int
            Number of coordinate components per node (typically 2 or 3).
        """

    @property
    def center(self) -> FloatArray:
        """Element centroid.

        Returns
        -------
        ndarray of float64, shape (dim,)
            Centroid coordinates of the element.
        """

    @property
    def volume(self) -> float:
        """Element measure: area for 2-D elements, volume for 3-D elements.

        Returns
        -------
        float
            Geometric measure of the element (always non-negative).
        """

    def subdiv(self, intervals: int) -> FloatArray:
        """Return sub-element centroid coordinates.

        Parameters
        ----------
        intervals : int
            Number of subdivisions along each logical axis.  Must be a
            positive integer.  ``intervals=1`` returns the single centroid
            of the original element.

        Returns
        -------
        ndarray of float64, shape (n_sub, dim)
            Centroid of each sub-element produced by the subdivision.
        """

    def subcoord(self, intervals: int) -> FloatArray:
        """Return nodal coordinates for the sub-element mesh.

        Parameters
        ----------
        intervals : int
            Number of subdivisions along each logical axis.

        Returns
        -------
        ndarray of float64, shape (n_nodes, dim)
            All nodal coordinates needed by the sub-element connectivity
            returned by :meth:`subconn`.
        """

    def subconn(self, intervals: int) -> IntArray:
        """Return sub-element connectivity into :meth:`subcoord`.

        Parameters
        ----------
        intervals : int
            Number of subdivisions along each logical axis.

        Returns
        -------
        ndarray of int64, shape (n_sub, nodes_per_sub)
            Zero-based indices into the :meth:`subcoord` array for each
            sub-element.
        """

    def subvols(self, intervals: int) -> FloatArray:
        """Return sub-element measures (areas or volumes).

        Parameters
        ----------
        intervals : int
            Number of subdivisions along each logical axis.

        Returns
        -------
        ndarray of float64, shape (n_sub,)
            Geometric measure (area or volume) of each sub-element.
        """


@dataclass(slots=True)
class Quad4:
    """Four-node quadrilateral using Exodus node ordering.

    The four nodes are ordered counter-clockwise:
    ``0 → 1 → 2 → 3``, where node 0 is the lower-left corner.  Elements in
    an XY plane (2-D, or 3-D with constant z) use the XY formula; 3-D
    surface elements (shells) use the true surface area.

    Parameters
    ----------
    coord : array_like, shape (4, dim)
        Nodal coordinates with ``dim >= 2``.  Converted to
        ``float64`` on construction.

    Raises
    ------
    ValueError
        If ``coord`` does not have exactly 4 rows or fewer than 2 columns,
        or if it is not two-dimensional.

    Notes
    -----
    Area is computed via the shoelace formula applied to the XY
    coordinates:

    .. math::

        A = \\frac{1}{2}\\left|\\sum_{i=0}^{3}(x_i y_{i+1} - x_{i+1} y_i)\\right|

    where indices are taken modulo 4.

    Subdivision via :meth:`subdiv` uses a bilinear mapping from the
    reference square ``[0, 1]^2`` to physical space.

    Examples
    --------
    >>> import numpy as np
    >>> coord = np.array([[0., 0.], [1., 0.], [1., 1.], [0., 1.]])
    >>> q = Quad4(coord)
    >>> q.volume
    1.0
    >>> q.center
    array([0.5, 0.5])
    >>> q.subdiv(2).shape
    (4, 2)
    """

    coord: FloatArray

    dim = 2
    name = "QUAD4"
    nnode = 4

    def __init__(self, coord: npt.ArrayLike) -> None:
        self.coord = _coordinate_array(coord, expected_nodes=4, min_dimension=2)

    @property
    def dimension(self) -> int:
        """Spatial dimension inferred from coordinates.

        Returns
        -------
        int
            Number of coordinate components per node (2 or 3).
        """

        return int(self.coord.shape[1])

    @property
    def center(self) -> FloatArray:
        """Element centroid computed as the average of the four node positions.

        Returns
        -------
        ndarray of float64, shape (dim,)
            Centroid coordinates.
        """

        return np.average(self.coord, axis=0)

    @property
    def volume(self) -> float:
        """Element area of the quadrilateral in the XY-plane.

        Returns
        -------
        float
            Area of the quadrilateral (true surface area for elements not in
            an XY plane).  Always non-negative.

        Notes
        -----
        Half the cross product of the diagonals, evaluated in the same
        order as exodusii < 2 so results are bit-identical (verification
        baselines compare volume-weighted norms at ~1e-11).
        """

        if _is_planar_xy(self.coord):
            x = self.coord[:, 0]
            y = self.coord[:, 1]
            return float(abs(0.5 * ((x[0] - x[2]) * (y[1] - y[3]) + (x[1] - x[3]) * (y[2] - y[0]))))
        # Surface element in 3-D: exact for planar quads; mean-plane area if warped.
        d1 = self.coord[2, :3] - self.coord[0, :3]
        d2 = self.coord[3, :3] - self.coord[1, :3]
        return float(0.5 * np.linalg.norm(np.cross(d1, d2)))

    def subdiv(self, intervals: int) -> FloatArray:
        """Return the centroid of each sub-quadrilateral.

        Divides the element into ``intervals**2`` sub-quadrilaterals by
        sampling the bilinear map on a regular ``intervals x intervals``
        grid of cell centres.

        Parameters
        ----------
        intervals : int
            Number of subdivisions along each parametric axis.  Must be a
            positive integer.

        Returns
        -------
        ndarray of float64, shape (intervals**2, dim)
            Physical centroid coordinates of each sub-element, ordered
            row-major (eta varies slowest).

        Examples
        --------
        >>> import numpy as np
        >>> coord = np.array([[0., 0.], [2., 0.], [2., 2.], [0., 2.]])
        >>> Quad4(coord).subdiv(2)
        array([[0.5, 0.5],
               [1.5, 0.5],
               [0.5, 1.5],
               [1.5, 1.5]])
        """

        intervals = _positive_intervals(intervals)
        points: list[FloatArray] = []
        for jj in range(intervals):
            eta = (0.5 + jj) / intervals
            for ii in range(intervals):
                xi = (0.5 + ii) / intervals
                points.append(_quad_bilinear(self.coord, xi, eta))
        return np.asarray(points, dtype=np.float64)

    def subcoord(self, intervals: int) -> FloatArray:
        """Return nodal coordinates for the sub-element mesh.

        Produces an ``(intervals+1) x (intervals+1)`` grid of physical
        nodes by evaluating the bilinear map at each parametric grid point.

        Parameters
        ----------
        intervals : int
            Number of subdivisions along each parametric axis.  Values
            ``<= 0`` return the original four nodal coordinates unchanged.

        Returns
        -------
        ndarray of float64, shape ((intervals+1)**2, dim)
            Physical coordinates of all sub-mesh nodes, ordered row-major
            (eta varies slowest).

        Examples
        --------
        >>> import numpy as np
        >>> coord = np.array([[0., 0.], [1., 0.], [1., 1.], [0., 1.]])
        >>> Quad4(coord).subcoord(1).shape
        (4, 2)
        """

        if intervals <= 0:
            return np.asarray(self.coord, dtype=np.float64)

        points: list[FloatArray] = []
        for jj in range(intervals + 1):
            eta = jj / intervals
            for ii in range(intervals + 1):
                xi = ii / intervals
                points.append(_quad_bilinear(self.coord, xi, eta))
        return np.asarray(points, dtype=np.float64)

    def subconn(self, intervals: int) -> IntArray:
        """Return sub-element connectivity into :meth:`subcoord`.

        Each sub-element is a ``Quad4`` described by four zero-based
        indices into the :meth:`subcoord` array, ordered counter-clockwise.

        Parameters
        ----------
        intervals : int
            Number of subdivisions along each parametric axis.  Must be a
            positive integer.

        Returns
        -------
        ndarray of int64, shape (intervals**2, 4)
            Connectivity for each sub-quadrilateral.

        Examples
        --------
        >>> import numpy as np
        >>> coord = np.array([[0., 0.], [1., 0.], [1., 1.], [0., 1.]])
        >>> Quad4(coord).subconn(2)
        array([[0, 1, 4, 3],
               [1, 2, 5, 4],
               [3, 4, 7, 6],
               [4, 5, 8, 7]])
        """

        intervals = _positive_intervals(intervals)
        conn: list[list[int]] = []
        row = intervals + 1
        for j in range(intervals):
            j0 = j * row
            j1 = (j + 1) * row
            for i in range(intervals):
                conn.append([j0 + i, j0 + i + 1, j1 + i + 1, j1 + i])
        return np.asarray(conn, dtype=np.int64)

    def subvols(self, intervals: int) -> FloatArray:
        """Return the area of each sub-quadrilateral.

        Parameters
        ----------
        intervals : int
            Number of subdivisions along each parametric axis.  Must be a
            positive integer.

        Returns
        -------
        ndarray of float64, shape (intervals**2,)
            Area of each sub-element.

        Examples
        --------
        >>> import numpy as np
        >>> coord = np.array([[0., 0.], [2., 0.], [2., 2.], [0., 2.]])
        >>> Quad4(coord).subvols(2)
        array([1., 1., 1., 1.])
        """

        subcoord = self.subcoord(intervals)
        subconn = self.subconn(intervals)
        return np.asarray([Quad4(subcoord[ix]).volume for ix in subconn], dtype=np.float64)


@dataclass(slots=True)
class Hex8:
    """Eight-node hexahedron using Exodus node ordering.

    Nodes 0-3 form the bottom face and nodes 4-7 form the top face, both
    ordered counter-clockwise when viewed from outside the element.

    Parameters
    ----------
    coord : array_like, shape (8, dim)
        Nodal coordinates with ``dim >= 3``.  Converted to ``float64``
        on construction.

    Raises
    ------
    ValueError
        If ``coord`` does not have exactly 8 rows or fewer than 3 columns,
        or if it is not two-dimensional.

    Notes
    -----
    Volume is the exact closed-form volume of the trilinear map (see
    :func:`hex8_volumes`), valid for non-planar faces.

    Subdivision via :meth:`subdiv` uses a trilinear map from the reference
    cube ``[0, 1]^3`` to physical space.

    Examples
    --------
    >>> import numpy as np
    >>> coord = np.array([
    ...     [0., 0., 0.], [1., 0., 0.], [1., 1., 0.], [0., 1., 0.],
    ...     [0., 0., 1.], [1., 0., 1.], [1., 1., 1.], [0., 1., 1.],
    ... ])
    >>> h = Hex8(coord)
    >>> h.volume
    1.0
    >>> h.center
    array([0.5, 0.5, 0.5])
    """

    coord: FloatArray

    dim = 3
    name = "HEX8"
    nnode = 8

    def __init__(self, coord: npt.ArrayLike) -> None:
        self.coord = _coordinate_array(coord, expected_nodes=8, min_dimension=3)

    @property
    def dimension(self) -> int:
        """Spatial dimension inferred from coordinates.

        Returns
        -------
        int
            Number of coordinate components per node (typically 3).
        """

        return int(self.coord.shape[1])

    @property
    def center(self) -> FloatArray:
        """Element centroid computed as the average of the eight node positions.

        Returns
        -------
        ndarray of float64, shape (dim,)
            Centroid coordinates.
        """

        return np.average(self.coord, axis=0)

    @property
    def volume(self) -> float:
        """Element volume of the trilinear hexahedron.

        Returns
        -------
        float
            Volume of the hexahedron.  Always non-negative.

        Notes
        -----
        Uses the closed-form (divergence theorem) volume of the trilinear
        map, which is exact for non-planar ("twisted") faces.  The
        expression and evaluation order match exodusii < 2 so results are
        bit-identical.
        """

        return float(abs(hex8_volumes(self.coord[np.newaxis, :, :])[0]))

    def subdiv(self, intervals: int) -> FloatArray:
        """Return the centroid of each sub-hexahedron.

        Divides the element into ``intervals**3`` sub-hexahedra by sampling
        the trilinear map on a regular ``intervals x intervals x intervals``
        grid of cell centres.

        Parameters
        ----------
        intervals : int
            Number of subdivisions along each parametric axis.  Must be a
            positive integer.

        Returns
        -------
        ndarray of float64, shape (intervals**3, dim)
            Physical centroid coordinates, ordered zeta → eta → xi
            (xi varies fastest).

        Examples
        --------
        >>> import numpy as np
        >>> coord = np.array([
        ...     [0., 0., 0.], [1., 0., 0.], [1., 1., 0.], [0., 1., 0.],
        ...     [0., 0., 1.], [1., 0., 1.], [1., 1., 1.], [0., 1., 1.],
        ... ])
        >>> Hex8(coord).subdiv(1)
        array([[0.5, 0.5, 0.5]])
        """

        intervals = _positive_intervals(intervals)
        points: list[FloatArray] = []
        for kk in range(intervals):
            zeta = (0.5 + kk) / intervals
            for jj in range(intervals):
                eta = (0.5 + jj) / intervals
                for ii in range(intervals):
                    xi = (0.5 + ii) / intervals
                    points.append(_hex_trilinear(self.coord, xi, eta, zeta))
        return np.asarray(points, dtype=np.float64)

    def subcoord(self, intervals: int) -> FloatArray:
        """Return nodal coordinates for the sub-element mesh.

        Produces an ``(intervals+1)^3`` grid of physical nodes by evaluating
        the trilinear map at each parametric grid point.

        Parameters
        ----------
        intervals : int
            Number of subdivisions along each parametric axis.  Values
            ``<= 0`` return the original eight nodal coordinates unchanged.

        Returns
        -------
        ndarray of float64, shape ((intervals+1)**3, dim)
            Physical coordinates of all sub-mesh nodes, ordered
            zeta → eta → xi (xi varies fastest).
        """

        if intervals <= 0:
            return np.asarray(self.coord, dtype=np.float64)

        points: list[FloatArray] = []
        for kk in range(intervals + 1):
            zeta = kk / intervals
            for jj in range(intervals + 1):
                eta = jj / intervals
                for ii in range(intervals + 1):
                    xi = ii / intervals
                    points.append(_hex_trilinear(self.coord, xi, eta, zeta))
        return np.asarray(points, dtype=np.float64)

    def subconn(self, intervals: int) -> IntArray:
        """Return sub-element connectivity into :meth:`subcoord`.

        Each sub-element is a ``Hex8`` described by eight zero-based indices
        into the :meth:`subcoord` array in Exodus node ordering.

        Parameters
        ----------
        intervals : int
            Number of subdivisions along each parametric axis.  Must be a
            positive integer.

        Returns
        -------
        ndarray of int64, shape (intervals**3, 8)
            Connectivity for each sub-hexahedron.
        """

        intervals = _positive_intervals(intervals)
        conn: list[list[int]] = []
        n = intervals + 1
        nn = n * n

        for k in range(intervals):
            k0 = k * nn
            k1 = (k + 1) * nn
            for j in range(intervals):
                j0k0 = k0 + j * n
                j1k0 = k0 + (j + 1) * n
                j0k1 = k1 + j * n
                j1k1 = k1 + (j + 1) * n
                for i in range(intervals):
                    conn.append(
                        [
                            j0k0 + i,
                            j0k0 + i + 1,
                            j1k0 + i + 1,
                            j1k0 + i,
                            j0k1 + i,
                            j0k1 + i + 1,
                            j1k1 + i + 1,
                            j1k1 + i,
                        ]
                    )

        return np.asarray(conn, dtype=np.int64)

    def subvols(self, intervals: int) -> FloatArray:
        """Return the volume of each sub-hexahedron.

        Parameters
        ----------
        intervals : int
            Number of subdivisions along each parametric axis.  Must be a
            positive integer.

        Returns
        -------
        ndarray of float64, shape (intervals**3,)
            Volume of each sub-element.

        Examples
        --------
        >>> import numpy as np
        >>> coord = np.array([
        ...     [0., 0., 0.], [2., 0., 0.], [2., 2., 0.], [0., 2., 0.],
        ...     [0., 0., 2.], [2., 0., 2.], [2., 2., 2.], [0., 2., 2.],
        ... ])
        >>> Hex8(coord).subvols(2).sum()
        8.0
        """

        subcoord = self.subcoord(intervals)
        subconn = self.subconn(intervals)
        return np.abs(hex8_volumes(subcoord[subconn]))


@dataclass(slots=True)
class Tri3:
    """Three-node triangle using Exodus node ordering.

    Nodes are ordered counter-clockwise: ``0 → 1 → 2``.  Triangles in an
    XY plane use the XY formula; 3-D surface triangles (trishells) use the
    true surface area.

    Parameters
    ----------
    coord : array_like, shape (3, dim)
        Nodal coordinates with ``dim >= 2``.  Converted to ``float64``
        on construction.

    Raises
    ------
    ValueError
        If ``coord`` does not have exactly 3 rows or fewer than 2 columns,
        or if it is not two-dimensional.

    Notes
    -----
    Area is computed via the cross-product formula:

    .. math::

        A = \\frac{1}{2}|\\mathbf{u} \\times \\mathbf{v}|

    where :math:`\\mathbf{u} = P_1 - P_0` and
    :math:`\\mathbf{v} = P_2 - P_0`.

    Subdivision uses the longest-edge bisection algorithm, which
    recursively bisects the longest edge of each triangle.

    Examples
    --------
    >>> import numpy as np
    >>> coord = np.array([[0., 0.], [1., 0.], [0., 1.]])
    >>> t = Tri3(coord)
    >>> t.volume
    0.5
    >>> t.center
    array([0.33333333, 0.33333333])
    """

    coord: FloatArray

    dim = 2
    name = "TRI3"
    nnode = 3

    def __init__(self, coord: npt.ArrayLike) -> None:
        self.coord = _coordinate_array(coord, expected_nodes=3, min_dimension=2)

    @property
    def dimension(self) -> int:
        """Spatial dimension inferred from coordinates.

        Returns
        -------
        int
            Number of coordinate components per node (2 or 3).
        """

        return int(self.coord.shape[1])

    @property
    def center(self) -> FloatArray:
        """Element centroid computed as the average of the three node positions.

        Returns
        -------
        ndarray of float64, shape (dim,)
            Centroid (barycentre) coordinates.
        """

        return np.average(self.coord, axis=0)

    @property
    def volume(self) -> float:
        """Element area computed via the cross-product formula.

        Returns
        -------
        float
            Area of the triangle (true surface area for triangles not in an
            XY plane).  Always non-negative.
        """

        if _is_planar_xy(self.coord):
            a = self.coord[0, :2]
            b = self.coord[1, :2]
            c = self.coord[2, :2]
            u = b - a
            v = c - a
            return float(0.5 * abs(u[0] * v[1] - u[1] * v[0]))
        u = self.coord[1, :3] - self.coord[0, :3]
        v = self.coord[2, :3] - self.coord[0, :3]
        return float(0.5 * np.linalg.norm(np.cross(u, v)))

    def subdiv(self, intervals: int) -> FloatArray:
        """Return the centroid of each sub-triangle.

        Subdivides by repeated longest-edge bisection.  For
        ``intervals=n``, the result contains ``2**(2*(n-1))`` sub-triangles
        when ``n >= 1`` (``1`` for ``intervals=1``).

        Parameters
        ----------
        intervals : int
            Subdivision level.  ``intervals=1`` returns the single centroid
            of the original triangle.

        Returns
        -------
        ndarray of float64, shape (n_sub, dim)
            Physical centroid coordinates of each sub-triangle.

        Examples
        --------
        >>> import numpy as np
        >>> coord = np.array([[0., 0.], [1., 0.], [0., 1.]])
        >>> Tri3(coord).subdiv(1)
        array([[0.33333333, 0.33333333]])
        """

        coords, conn = _longest_edge_subdivision(self.coord, [[0, 1, 2]], intervals)
        return np.asarray([Tri3(coords[ix]).center for ix in conn], dtype=np.float64)

    def subcoord(self, intervals: int) -> FloatArray:
        """Return nodal coordinates for the sub-element mesh.

        Parameters
        ----------
        intervals : int
            Subdivision level.

        Returns
        -------
        ndarray of float64, shape (n_nodes, dim)
            All nodal coordinates needed by the sub-element connectivity
            returned by :meth:`subconn`.
        """

        coords, _ = _longest_edge_subdivision(self.coord, [[0, 1, 2]], intervals)
        return coords

    def subconn(self, intervals: int) -> IntArray:
        """Return sub-element connectivity into :meth:`subcoord`.

        Parameters
        ----------
        intervals : int
            Subdivision level.

        Returns
        -------
        ndarray of int64, shape (n_sub, 3)
            Zero-based node indices for each sub-triangle.
        """

        _, conn = _longest_edge_subdivision(self.coord, [[0, 1, 2]], intervals)
        return np.asarray(conn, dtype=np.int64)

    def subvols(self, intervals: int) -> FloatArray:
        """Return the area of each sub-triangle.

        Parameters
        ----------
        intervals : int
            Subdivision level.

        Returns
        -------
        ndarray of float64, shape (n_sub,)
            Area of each sub-triangle.

        Examples
        --------
        >>> import numpy as np
        >>> coord = np.array([[0., 0.], [1., 0.], [0., 1.]])
        >>> Tri3(coord).subvols(1)
        array([0.5])
        """

        coords, conn = _longest_edge_subdivision(self.coord, [[0, 1, 2]], intervals)
        return np.asarray([Tri3(coords[ix]).volume for ix in conn], dtype=np.float64)


@dataclass(slots=True)
class Tet4:
    """Four-node tetrahedron using Exodus node ordering.

    Nodes 0-2 form the base face (counter-clockwise when viewed from
    outside) and node 3 is the apex.

    Parameters
    ----------
    coord : array_like, shape (4, dim)
        Nodal coordinates with ``dim >= 3``.  Converted to ``float64``
        on construction.

    Raises
    ------
    ValueError
        If ``coord`` does not have exactly 4 rows or fewer than 3 columns,
        or if it is not two-dimensional.

    Notes
    -----
    Volume is computed as:

    .. math::

        V = \\frac{1}{6}\\left|(\\mathbf{a}-\\mathbf{d}) \\cdot
            [(\\mathbf{b}-\\mathbf{d}) \\times (\\mathbf{c}-\\mathbf{d})]\\right|

    Subdivision uses the longest-edge bisection algorithm adapted for
    tetrahedra.

    Examples
    --------
    >>> import numpy as np
    >>> coord = np.array([
    ...     [0., 0., 0.], [1., 0., 0.], [0., 1., 0.], [0., 0., 1.],
    ... ])
    >>> t = Tet4(coord)
    >>> round(t.volume, 10)
    0.1666666667
    >>> t.center
    array([0.25, 0.25, 0.25])
    """

    coord: FloatArray

    dim = 3
    name = "TET4"
    nnode = 4

    def __init__(self, coord: npt.ArrayLike) -> None:
        self.coord = _coordinate_array(coord, expected_nodes=4, min_dimension=3)

    @property
    def dimension(self) -> int:
        """Spatial dimension inferred from coordinates.

        Returns
        -------
        int
            Number of coordinate components per node (typically 3).
        """

        return int(self.coord.shape[1])

    @property
    def center(self) -> FloatArray:
        """Element centroid computed as the average of the four node positions.

        Returns
        -------
        ndarray of float64, shape (dim,)
            Centroid coordinates.
        """

        return np.average(self.coord, axis=0)

    @property
    def volume(self) -> float:
        """Element volume computed via the scalar triple product.

        Returns
        -------
        float
            Volume of the tetrahedron.  Always non-negative.
        """

        return _tetrahedron_volume(self.coord)

    def subdiv(self, intervals: int) -> FloatArray:
        """Return the centroid of each sub-tetrahedron.

        Subdivides by repeated longest-edge bisection adapted for
        tetrahedra.

        Parameters
        ----------
        intervals : int
            Subdivision level.  ``intervals=1`` returns the single centroid
            of the original tetrahedron.

        Returns
        -------
        ndarray of float64, shape (n_sub, dim)
            Physical centroid coordinates of each sub-tetrahedron.

        Examples
        --------
        >>> import numpy as np
        >>> coord = np.array([
        ...     [0., 0., 0.], [1., 0., 0.], [0., 1., 0.], [0., 0., 1.],
        ... ])
        >>> Tet4(coord).subdiv(1)
        array([[0.25, 0.25, 0.25]])
        """

        coords, conn = _longest_edge_subdivision(self.coord, [[0, 1, 2, 3]], intervals)
        return np.asarray([Tet4(coords[ix]).center for ix in conn], dtype=np.float64)

    def subcoord(self, intervals: int) -> FloatArray:
        """Return nodal coordinates for the sub-element mesh.

        Parameters
        ----------
        intervals : int
            Subdivision level.

        Returns
        -------
        ndarray of float64, shape (n_nodes, dim)
            All nodal coordinates needed by the sub-element connectivity
            returned by :meth:`subconn`.
        """

        coords, _ = _longest_edge_subdivision(self.coord, [[0, 1, 2, 3]], intervals)
        return coords

    def subconn(self, intervals: int) -> IntArray:
        """Return sub-element connectivity into :meth:`subcoord`.

        Parameters
        ----------
        intervals : int
            Subdivision level.

        Returns
        -------
        ndarray of int64, shape (n_sub, 4)
            Zero-based node indices for each sub-tetrahedron.
        """

        _, conn = _longest_edge_subdivision(self.coord, [[0, 1, 2, 3]], intervals)
        return np.asarray(conn, dtype=np.int64)

    def subvols(self, intervals: int) -> FloatArray:
        """Return the volume of each sub-tetrahedron.

        Parameters
        ----------
        intervals : int
            Subdivision level.

        Returns
        -------
        ndarray of float64, shape (n_sub,)
            Volume of each sub-tetrahedron.

        Examples
        --------
        >>> import numpy as np
        >>> coord = np.array([
        ...     [0., 0., 0.], [1., 0., 0.], [0., 1., 0.], [0., 0., 1.],
        ... ])
        >>> abs(Tet4(coord).subvols(1).sum() - 1/6) < 1e-12
        True
        """

        coords, conn = _longest_edge_subdivision(self.coord, [[0, 1, 2, 3]], intervals)
        return np.asarray([Tet4(coords[ix]).volume for ix in conn], dtype=np.float64)


@dataclass(slots=True)
class Wedge6:
    """Six-node wedge (triangular prism) using Exodus node ordering.

    Nodes 0-2 form the triangular bottom face (counter-clockwise when
    viewed from below) and nodes 3-5 form the corresponding top face.

    Parameters
    ----------
    coord : array_like, shape (6, dim)
        Nodal coordinates with ``dim >= 3``.  Converted to ``float64``
        on construction.

    Raises
    ------
    ValueError
        If ``coord`` does not have exactly 6 rows or fewer than 3 columns,
        or if it is not two-dimensional.

    Notes
    -----
    Volume is the integral of the Jacobian of the isoparametric (linear
    triangle x linear) map, evaluated exactly with a 3-point triangle rule
    times 2-point Gauss rule; it is exact for wedges with non-planar
    quadrilateral faces.

    Subdivision uses a dedicated longest-edge algorithm that bisects the
    longest edge of the triangular cross-section while respecting the
    prismatic topology.

    Examples
    --------
    >>> import numpy as np
    >>> coord = np.array([
    ...     [0., 0., 0.], [1., 0., 0.], [0., 1., 0.],
    ...     [0., 0., 1.], [1., 0., 1.], [0., 1., 1.],
    ... ])
    >>> w = Wedge6(coord)
    >>> round(w.volume, 10)
    0.5
    >>> w.center
    array([0.33333333, 0.33333333, 0.5       ])
    """

    coord: FloatArray

    dim = 3
    name = "WEDGE6"
    nnode = 6

    def __init__(self, coord: npt.ArrayLike) -> None:
        self.coord = _coordinate_array(coord, expected_nodes=6, min_dimension=3)

    @property
    def dimension(self) -> int:
        """Spatial dimension inferred from coordinates.

        Returns
        -------
        int
            Number of coordinate components per node (typically 3).
        """

        return int(self.coord.shape[1])

    @property
    def center(self) -> FloatArray:
        """Element centroid computed as the average of the six node positions.

        Returns
        -------
        ndarray of float64, shape (dim,)
            Centroid coordinates.
        """

        return np.average(self.coord, axis=0)

    @property
    def volume(self) -> float:
        """Element volume computed via three-tetrahedron decomposition.

        Returns
        -------
        float
            Volume of the wedge.  Always non-negative.
        """

        return float(abs(_wedge6_signed_volume(self.coord[:, :3])))

    def subdiv(self, intervals: int) -> FloatArray:
        """Return the centroid of each sub-wedge.

        Subdivides by the dedicated wedge longest-edge bisection algorithm.

        Parameters
        ----------
        intervals : int
            Subdivision level.  ``intervals=1`` returns the single centroid
            of the original wedge.

        Returns
        -------
        ndarray of float64, shape (n_sub, dim)
            Physical centroid coordinates of each sub-wedge.

        Examples
        --------
        >>> import numpy as np
        >>> coord = np.array([
        ...     [0., 0., 0.], [1., 0., 0.], [0., 1., 0.],
        ...     [0., 0., 1.], [1., 0., 1.], [0., 1., 1.],
        ... ])
        >>> Wedge6(coord).subdiv(1).shape
        (1, 3)
        """

        coords, conn = _wedge_subdivision(self.coord, intervals)
        return np.asarray([Wedge6(coords[ix]).center for ix in conn], dtype=np.float64)

    def subcoord(self, intervals: int) -> FloatArray:
        """Return nodal coordinates for the sub-element mesh.

        Parameters
        ----------
        intervals : int
            Subdivision level.

        Returns
        -------
        ndarray of float64, shape (n_nodes, dim)
            All nodal coordinates needed by the sub-element connectivity
            returned by :meth:`subconn`.
        """

        coords, _ = _wedge_subdivision(self.coord, intervals)
        return coords

    def subconn(self, intervals: int) -> IntArray:
        """Return sub-element connectivity into :meth:`subcoord`.

        Parameters
        ----------
        intervals : int
            Subdivision level.

        Returns
        -------
        ndarray of int64, shape (n_sub, 6)
            Zero-based node indices for each sub-wedge in Exodus ordering.
        """

        _, conn = _wedge_subdivision(self.coord, intervals)
        return np.asarray(conn, dtype=np.int64)

    def subvols(self, intervals: int) -> FloatArray:
        """Return the volume of each sub-wedge.

        Parameters
        ----------
        intervals : int
            Subdivision level.

        Returns
        -------
        ndarray of float64, shape (n_sub,)
            Volume of each sub-wedge.

        Examples
        --------
        >>> import numpy as np
        >>> coord = np.array([
        ...     [0., 0., 0.], [1., 0., 0.], [0., 1., 0.],
        ...     [0., 0., 1.], [1., 0., 1.], [0., 1., 1.],
        ... ])
        >>> abs(Wedge6(coord).subvols(1).sum() - 0.5) < 1e-12
        True
        """

        coords, conn = _wedge_subdivision(self.coord, intervals)
        return np.asarray([Wedge6(coords[ix]).volume for ix in conn], dtype=np.float64)


@dataclass(slots=True)
class Pyramid5:
    """Five-node pyramid using Exodus node ordering.

    Nodes 0-3 form the quadrilateral base and node 4 is the apex.  The
    volume averages the two diagonal splits of the base into tetrahedra,
    which is exact for planar bases.
    """

    coord: FloatArray

    dim = 3
    name = "PYRAMID5"
    nnode = 5

    def __init__(self, coord: npt.ArrayLike) -> None:
        self.coord = _coordinate_array(coord, expected_nodes=5, min_dimension=3)

    @property
    def dimension(self) -> int:
        """Spatial dimension inferred from coordinates."""

        return int(self.coord.shape[1])

    @property
    def center(self) -> FloatArray:
        """Element centroid computed as the average of the node positions."""

        return np.average(self.coord, axis=0)

    @property
    def volume(self) -> float:
        """Element volume (average of both diagonal splits of the base)."""

        c = self.coord
        split1 = _tetrahedron_volume(c[[0, 1, 2, 4]]) + _tetrahedron_volume(c[[0, 2, 3, 4]])
        split2 = _tetrahedron_volume(c[[0, 1, 3, 4]]) + _tetrahedron_volume(c[[1, 2, 3, 4]])
        return float(0.5 * (split1 + split2))

    def subdiv(self, intervals: int) -> FloatArray:
        """Sub-element centroids are not implemented for pyramids."""

        raise NotImplementedError("subdivision is not implemented for PYRAMID5")

    def subcoord(self, intervals: int) -> FloatArray:
        raise NotImplementedError("subdivision is not implemented for PYRAMID5")

    def subconn(self, intervals: int) -> IntArray:
        raise NotImplementedError("subdivision is not implemented for PYRAMID5")

    def subvols(self, intervals: int) -> FloatArray:
        raise NotImplementedError("subdivision is not implemented for PYRAMID5")


@dataclass(slots=True)
class Line2:
    """Two-node line (BAR/BEAM/TRUSS/ROD); ``volume`` is the length."""

    coord: FloatArray

    dim = 1
    name = "LINE2"
    nnode = 2

    def __init__(self, coord: npt.ArrayLike) -> None:
        self.coord = _coordinate_array(coord, expected_nodes=2, min_dimension=1)

    @property
    def dimension(self) -> int:
        """Spatial dimension inferred from coordinates."""

        return int(self.coord.shape[1])

    @property
    def center(self) -> FloatArray:
        """Midpoint of the line."""

        return np.average(self.coord, axis=0)

    @property
    def volume(self) -> float:
        """Length of the line."""

        return float(np.linalg.norm(self.coord[1] - self.coord[0]))

    def subdiv(self, intervals: int) -> FloatArray:
        """Return the midpoint of each of ``intervals`` equal segments."""

        n = _positive_intervals(intervals)
        t = (np.arange(n, dtype=np.float64) + 0.5) / n
        return self.coord[0] + t[:, np.newaxis] * (self.coord[1] - self.coord[0])

    def subcoord(self, intervals: int) -> FloatArray:
        n = _positive_intervals(intervals)
        t = np.arange(n + 1, dtype=np.float64) / n
        return self.coord[0] + t[:, np.newaxis] * (self.coord[1] - self.coord[0])

    def subconn(self, intervals: int) -> IntArray:
        n = _positive_intervals(intervals)
        return np.column_stack([np.arange(n), np.arange(1, n + 1)]).astype(np.int64)

    def subvols(self, intervals: int) -> FloatArray:
        n = _positive_intervals(intervals)
        return np.full(n, self.volume / n, dtype=np.float64)


#: Element type -> (geometry class, corner node count).  Higher-order types
#: use their corner nodes, which is exact for straight-sided elements.
_ELEMENT_TYPES: dict[str, tuple[type, int]] = {}


def _register(cls: type, corners: int, *names: str) -> None:
    for name in names:
        _ELEMENT_TYPES[name] = (cls, corners)


_register(
    Quad4,
    4,
    "quad",
    "quad4",
    "quad5",
    "quad8",
    "quad9",
    "quadrilateral",
    "quadrilateral4",
    "quadrilateral8",
    "quadrilateral9",
    "shell",
    "shell4",
    "shell8",
    "shell9",
)
_register(
    Tri3,
    3,
    "tri",
    "tri3",
    "tri4",
    "tri6",
    "tri7",
    "triangle",
    "triangle3",
    "triangle4",
    "triangle6",
    "triangle7",
    "trishell",
    "trishell3",
    "trishell4",
    "trishell6",
    "trishell7",
    "shell3",
)
_register(Hex8, 8, "hex", "hex8", "hex9", "hex16", "hex20", "hex27", "hexahedron")
_register(
    Tet4,
    4,
    "tet",
    "tet4",
    "tet5",
    "tet8",
    "tet10",
    "tet11",
    "tet14",
    "tet15",
    "tetra",
    "tetra4",
    "tetra5",
    "tetra8",
    "tetra10",
    "tetra11",
    "tetra14",
    "tetra15",
)
_register(
    Wedge6, 6, "wedge", "wedge6", "wedge12", "wedge15", "wedge16", "wedge18", "wedge20", "wedge21"
)
_register(Pyramid5, 5, "pyramid", "pyramid5", "pyramid13", "pyramid14", "pyramid18", "pyramid19")
_register(
    Line2,
    2,
    "bar",
    "bar2",
    "bar3",
    "beam",
    "beam2",
    "beam3",
    "truss",
    "truss2",
    "truss3",
    "rod",
    "rod2",
    "rod3",
    "line",
    "line2",
    "line3",
    "edge",
    "edge2",
    "edge3",
)


def element_class(element_type: str | bytes) -> tuple[type, int]:
    """Return ``(geometry class, corner node count)`` for an element type.

    Raises
    ------
    ValueError
        If ``element_type`` is not a recognised Exodus element type.
    """

    if isinstance(element_type, bytes):
        element_type = element_type.decode("ascii")
    key = element_type.strip().lower()
    try:
        return _ELEMENT_TYPES[key]
    except KeyError:
        raise ValueError(f"unknown element type {element_type!r}") from None


# Nodes on each side, by geometry class and nodes per element; the tuple is
# (sides 1..n of the first shape, nodes on them, nodes on the remaining sides).
_SIDE_NODES: dict[type, dict[int, tuple[int, int, int]]] = {
    Hex8: {8: (6, 4, 0), 9: (6, 4, 0), 20: (6, 8, 0), 27: (6, 9, 0)},
    Tet4: {4: (4, 3, 0), 8: (4, 4, 0), 10: (4, 6, 0), 11: (4, 6, 0), 14: (4, 7, 0), 15: (4, 7, 0)},
    Wedge6: {6: (3, 4, 3), 15: (3, 8, 6), 18: (3, 9, 6), 20: (3, 9, 7), 21: (3, 9, 7)},
    Pyramid5: {5: (4, 3, 4), 13: (4, 6, 8), 14: (4, 6, 9), 18: (4, 7, 9), 19: (4, 7, 9)},
}
_SIDE_COUNT: dict[type, int] = {Hex8: 6, Tet4: 4, Wedge6: 5, Pyramid5: 5}


def side_node_count(
    element_type: str | bytes, nodes_per_element: int, side: int, *, dimension: int
) -> int | None:
    """Return the number of nodes on an element side, or ``None`` if unknown.

    Sides use the Exodus numbering.  A quad or tri in a 3-D mesh is a shell:
    sides 1 and 2 are its faces and the remaining sides are its edges.
    """

    try:
        cls, corners = element_class(element_type)
    except ValueError:
        return None

    if cls in (Quad4, Tri3):
        edge = 3 if nodes_per_element >= 2 * corners else 2
        if dimension < 3:
            return edge if 1 <= side <= corners else None
        if not 1 <= side <= corners + 2:
            return None
        return nodes_per_element if side <= 2 else edge

    layout = _SIDE_NODES.get(cls, {}).get(nodes_per_element)
    if layout is None or not 1 <= side <= _SIDE_COUNT[cls]:
        return None
    first, nodes, other = layout
    return nodes if side <= first else other


def element_factory(element_type: str | bytes, coord: npt.ArrayLike) -> Element:
    """Create an element geometry object from an Exodus element type string.

    Parameters
    ----------
    element_type : str or bytes
        Exodus element type identifier.  Case-insensitive; leading/trailing
        whitespace is ignored.  Accepted aliases:

        * ``QUAD*``, ``SHELL*`` → :class:`Quad4`
        * ``HEX*`` → :class:`Hex8`
        * ``TRI*``, ``TRIANGLE*``, ``TRISHELL*`` → :class:`Tri3`
        * ``TET*``, ``TETRA*`` → :class:`Tet4`
        * ``WEDGE*`` → :class:`Wedge6`
        * ``PYRAMID*`` → :class:`Pyramid5`
        * ``BAR*``, ``BEAM*``, ``TRUSS*``, ``ROD*``, ``LINE*``, ``EDGE*`` →
          :class:`Line2`

        Higher-order variants (e.g. ``TETRA10``, ``HEX20``, ``TRI6``) use
        their corner nodes, which is exact for straight-sided elements.

        If ``bytes`` are passed they are decoded as ASCII before lookup.
    coord : array_like
        Nodal coordinates passed directly to the element constructor.  The
        required shape depends on the element type (see each class's
        docstring).

    Returns
    -------
    Element
        A concrete element instance satisfying the :class:`Element`
        protocol.

    Raises
    ------
    ValueError
        If ``element_type`` is not a recognised alias.

    Examples
    --------
    >>> import numpy as np
    >>> coord = np.array([[0., 0.], [1., 0.], [1., 1.], [0., 1.]])
    >>> el = element_factory("QUAD4", coord)
    >>> type(el).__name__
    'Quad4'
    >>> el.volume
    1.0
    >>> element_factory(b"hex8", np.zeros((8, 3)))
    Hex8(coord=...)
    """

    cls, corners = element_class(element_type)
    array = np.asarray(coord, dtype=np.float64)
    if array.ndim == 2 and array.shape[0] > corners:
        # Corner nodes come first in Exodus node ordering.
        array = array[:corners]
    return cls(array)


def _is_planar_xy(coord: FloatArray) -> bool:
    """True for 2-D coordinates, or 3-D coordinates with a constant z."""

    if coord.shape[1] < 3:
        return True
    z = coord[:, 2]
    return bool(np.all(z == z[0]))


def _coordinate_array(
    coord: npt.ArrayLike, *, expected_nodes: int, min_dimension: int
) -> FloatArray:
    array = np.asarray(coord, dtype=np.float64)

    if array.ndim != 2:
        raise ValueError("element coordinates must be a two-dimensional array")
    if array.shape[0] != expected_nodes:
        raise ValueError(f"expected {expected_nodes} element nodes, got {array.shape[0]}")
    if array.shape[1] < min_dimension:
        raise ValueError(f"expected at least {min_dimension} coordinate dimensions")

    return array


def _positive_intervals(intervals: int) -> int:
    if not isinstance(intervals, int):
        raise TypeError("intervals must be an int")
    if intervals < 1:
        raise ValueError("intervals must be positive")
    return intervals


def _quad_bilinear(coord: FloatArray, xi: float, eta: float) -> FloatArray:
    return (
        (1.0 - eta) * (1.0 - xi) * coord[0]
        + (1.0 - eta) * xi * coord[1]
        + eta * xi * coord[2]
        + eta * (1.0 - xi) * coord[3]
    )


def _hex_trilinear(coord: FloatArray, xi: float, eta: float, zeta: float) -> FloatArray:
    return (
        (1.0 - zeta) * (1.0 - eta) * (1.0 - xi) * coord[0]
        + (1.0 - zeta) * (1.0 - eta) * xi * coord[1]
        + (1.0 - zeta) * eta * xi * coord[2]
        + (1.0 - zeta) * eta * (1.0 - xi) * coord[3]
        + zeta * (1.0 - eta) * (1.0 - xi) * coord[4]
        + zeta * (1.0 - eta) * xi * coord[5]
        + zeta * eta * xi * coord[6]
        + zeta * eta * (1.0 - xi) * coord[7]
    )


def hex8_volumes(coords: npt.ArrayLike) -> FloatArray:
    """Signed volumes of trilinear hexahedra.

    Parameters
    ----------
    coords : array_like, shape (n, 8, dim>=3)
        Nodal coordinates of ``n`` hexahedra in Exodus node order.

    Returns
    -------
    ndarray of float64, shape (n,)
        Signed volumes (positive for outward-oriented elements).

    Notes
    -----
    Exact closed-form volume of the trilinear map (divergence theorem),
    evaluated in the same order as exodusii < 2.  Vectorised over
    elements; each element's result is bit-identical to the scalar
    evaluation.
    """

    c = np.asarray(coords, dtype=np.float64)
    x1, x2, x3, x4, x5, x6, x7, x8 = (c[:, i, 0] for i in range(8))
    y1, y2, y3, y4, y5, y6, y7, y8 = (c[:, i, 1] for i in range(8))
    z1, z2, z3, z4, z5, z6, z7, z8 = (c[:, i, 2] for i in range(8))

    rx0 = (
        y2 * ((z6 - z3) - (z4 - z5))
        + y3 * (z2 - z4)
        + y4 * ((z3 - z8) - (z5 - z2))
        + y5 * ((z8 - z6) - (z2 - z4))
        + y6 * (z5 - z2)
        + y8 * (z4 - z5)
    )
    rx1 = (
        y3 * ((z7 - z4) - (z1 - z6))
        + y4 * (z3 - z1)
        + y1 * ((z4 - z5) - (z6 - z3))
        + y6 * ((z5 - z7) - (z3 - z1))
        + y7 * (z6 - z3)
        + y5 * (z1 - z6)
    )
    rx2 = (
        y4 * ((z8 - z1) - (z2 - z7))
        + y1 * (z4 - z2)
        + y2 * ((z1 - z6) - (z7 - z4))
        + y7 * ((z6 - z8) - (z4 - z2))
        + y8 * (z7 - z4)
        + y6 * (z2 - z7)
    )
    rx3 = (
        y1 * ((z5 - z2) - (z3 - z8))
        + y2 * (z1 - z3)
        + y3 * ((z2 - z7) - (z8 - z1))
        + y8 * ((z7 - z5) - (z1 - z3))
        + y5 * (z8 - z1)
        + y7 * (z3 - z8)
    )
    rx4 = (
        y8 * ((z4 - z7) - (z6 - z1))
        + y7 * (z8 - z6)
        + y6 * ((z7 - z2) - (z1 - z8))
        + y1 * ((z2 - z4) - (z8 - z6))
        + y4 * (z1 - z8)
        + y2 * (z6 - z1)
    )
    rx5 = (
        y5 * ((z1 - z8) - (z7 - z2))
        + y8 * (z5 - z7)
        + y7 * ((z8 - z3) - (z2 - z5))
        + y2 * ((z3 - z1) - (z5 - z7))
        + y1 * (z2 - z5)
        + y3 * (z7 - z2)
    )
    rx6 = (
        y6 * ((z2 - z5) - (z8 - z3))
        + y5 * (z6 - z8)
        + y8 * ((z5 - z4) - (z3 - z6))
        + y3 * ((z4 - z2) - (z6 - z8))
        + y2 * (z3 - z6)
        + y4 * (z8 - z3)
    )
    rx7 = (
        y7 * ((z3 - z6) - (z5 - z4))
        + y6 * (z7 - z5)
        + y5 * ((z6 - z1) - (z4 - z7))
        + y4 * ((z1 - z3) - (z7 - z5))
        + y3 * (z4 - z7)
        + y1 * (z5 - z4)
    )

    return np.asarray(
        (x1 * rx0 + x2 * rx1 + x3 * rx2 + x4 * rx3 + x5 * rx4 + x6 * rx5 + x7 * rx6 + x8 * rx7)
        / 12.0,
        dtype=np.float64,
    )


# Exact for the wedge Jacobian (quadratic in s, t and in z).
_WEDGE_TRI_POINTS = np.array([[1 / 6, 1 / 6], [2 / 3, 1 / 6], [1 / 6, 2 / 3]])
_WEDGE_TRI_WEIGHT = 1.0 / 6.0
_WEDGE_Z_POINTS = (0.5 - 0.5 / np.sqrt(3.0), 0.5 + 0.5 / np.sqrt(3.0))


def _wedge6_signed_volume(coord: FloatArray) -> float:
    volume = 0.0
    for s, t in _WEDGE_TRI_POINTS:
        r = 1.0 - s - t
        for z in _WEDGE_Z_POINTS:
            dn_ds = np.array([-(1 - z), 1 - z, 0.0, -z, z, 0.0])
            dn_dt = np.array([-(1 - z), 0.0, 1 - z, -z, 0.0, z])
            dn_dz = np.array([-r, -s, -t, r, s, t])
            jacobian = np.array([dn_ds @ coord, dn_dt @ coord, dn_dz @ coord])
            volume += _WEDGE_TRI_WEIGHT * 0.5 * float(np.linalg.det(jacobian))
    return volume


def _tetrahedron_volume(coord: FloatArray) -> float:
    a = coord[0]
    b = coord[1]
    c = coord[2]
    d = coord[3]
    return float(abs(np.dot(a - d, np.cross(b - d, c - d))) / 6.0)


def _distance_squared(a: FloatArray, b: FloatArray) -> float:
    delta = a - b
    return float(np.dot(delta, delta))


def _midpoint(a: FloatArray, b: FloatArray) -> FloatArray:
    return np.asarray((a + b) / 2.0, dtype=np.float64)


def _longest_edge_subdivision(
    initial_coords: FloatArray, initial_conn: Sequence[Sequence[int]], intervals: int
) -> tuple[FloatArray, list[list[int]]]:
    if intervals <= 1:
        return np.asarray(initial_coords, dtype=np.float64), [list(item) for item in initial_conn]

    coords: list[FloatArray] = [np.asarray(row, dtype=np.float64) for row in initial_coords]
    conn = [list(item) for item in initial_conn]
    iterations = 2 * intervals - 2

    for _ in range(iterations):
        next_conn: list[list[int]] = []

        for element in conn:
            i, j = _longest_edge(coords, element)
            remaining = [node for node in element if node not in {i, j}]

            midpoint = _midpoint(coords[i], coords[j])
            midpoint_index = len(coords)
            coords.append(midpoint)

            next_conn.append([i, midpoint_index, *remaining])
            next_conn.append([j, midpoint_index, *remaining])

        conn = next_conn

    return np.asarray(coords, dtype=np.float64), conn


def _longest_edge(coords: Sequence[FloatArray], element: Sequence[int]) -> tuple[int, int]:
    longest = -1.0
    pair = (element[0], element[1])

    for i, node_i in enumerate(element[:-1]):
        for node_j in element[i + 1 :]:
            distance = _distance_squared(coords[node_i], coords[node_j])
            if distance > longest:
                longest = distance
                pair = (node_i, node_j)

    return pair


def _wedge_subdivision(
    initial_coords: FloatArray, intervals: int
) -> tuple[FloatArray, list[list[int]]]:
    if intervals <= 1:
        return np.asarray(initial_coords, dtype=np.float64), [[0, 1, 2, 3, 4, 5]]

    coords: list[FloatArray] = [np.asarray(row, dtype=np.float64) for row in initial_coords]
    conn = [[0, 1, 2, 3, 4, 5]]
    iterations = 2 * intervals - 2

    for _ in range(iterations):
        next_conn: list[list[int]] = []

        for wedge in conn:
            i, j = _longest_bottom_wedge_edge(coords, wedge)
            k = next(node for node in (0, 1, 2) if node not in {i, j})

            gi = wedge[i]
            gj = wedge[j]
            gk = wedge[k]
            giu = wedge[i + 3]
            gju = wedge[j + 3]
            gku = wedge[k + 3]

            mp_bottom = _midpoint(coords[gi], coords[gj])
            mp_top = _midpoint(coords[giu], coords[gju])
            mp_i = _midpoint(coords[gi], coords[giu])
            mp_j = _midpoint(coords[gj], coords[gju])
            mp_k = _midpoint(coords[gk], coords[gku])
            mp_mid = _midpoint(mp_bottom, mp_top)

            first_new = len(coords)
            coords.extend([mp_bottom, mp_top, mp_i, mp_j, mp_k, mp_mid])

            mb = first_new
            mt = first_new + 1
            vi = first_new + 2
            vj = first_new + 3
            vk = first_new + 4
            vm = first_new + 5

            next_conn.extend(
                [
                    [gi, mb, gk, vi, vm, vk],
                    [mb, gj, gk, vm, vj, vk],
                    [vi, vm, vk, giu, mt, gku],
                    [vm, vj, vk, mt, gju, gku],
                ]
            )

        conn = next_conn

    return np.asarray(coords, dtype=np.float64), conn


def _longest_bottom_wedge_edge(
    coords: Sequence[FloatArray], wedge: Sequence[int]
) -> tuple[int, int]:
    longest = -1.0
    pair = (0, 1)

    for i in range(2):
        for j in range(i + 1, 3):
            distance = _distance_squared(coords[wedge[i]], coords[wedge[j]])
            if distance > longest:
                longest = distance
                pair = (i, j)

    return pair


__all__ = [
    "Element",
    "FloatArray",
    "Hex8",
    "IntArray",
    "Line2",
    "Pyramid5",
    "Quad4",
    "Tet4",
    "Tri3",
    "Wedge6",
    "element_class",
    "element_factory",
    "hex8_volumes",
]
