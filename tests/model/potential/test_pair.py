"""Unit tests for pair module."""

import tempfile
import unittest

import numpy

import relentless


class test_PairParameters(unittest.TestCase):
    """Unit tests for relentless.pair.PairParameters"""

    def test_init(self):
        """Test creation from data"""
        types = ("A", "B")
        params = ("energy", "mass")

        # test construction with tuple input
        m = relentless.model.potential.PairParameters(
            types=("A", "B"), params=("energy", "mass")
        )
        self.assertEqual(m.types, types)
        self.assertEqual(m.params, params)

        # test construction with list input
        m = relentless.model.potential.PairParameters(
            types=["A", "B"], params=("energy", "mass")
        )
        self.assertEqual(m.types, types)
        self.assertEqual(m.params, params)

        # test construction with mixed tuple/list input
        m = relentless.model.potential.PairParameters(
            types=("A", "B"), params=["energy", "mass"]
        )
        self.assertEqual(m.types, types)
        self.assertEqual(m.params, params)

        # test construction with int type parameters
        with self.assertRaises(TypeError):
            m = relentless.model.potential.PairParameters(
                types=("A", "B"), params=(1, 2)
            )

        # test construction with mixed type parameters
        with self.assertRaises(TypeError):
            m = relentless.model.potential.PairParameters(
                types=("A", "B"), params=("1", 2)
            )

    def test_param_types(self):
        """Test various get and set methods on pair parameter types"""
        m = relentless.model.potential.PairParameters(
            types=("A", "B"), params=("energy", "mass")
        )

        self.assertEqual(m["A", "A"]["energy"], None)
        self.assertEqual(m["A", "A"]["mass"], None)
        self.assertEqual(m["A", "B"]["energy"], None)
        self.assertEqual(m["A", "B"]["mass"], None)
        self.assertEqual(m["B", "B"]["energy"], None)
        self.assertEqual(m["B", "B"]["mass"], None)

        # test setting per-pair params
        m["A", "A"].update(energy=1.5, mass=2.5)
        m["A", "B"].update(energy=2.0, mass=3.0)
        m["B", "B"].update(energy=0.5, mass=0.7)

        self.assertEqual(m["A", "A"]["energy"], 1.5)
        self.assertEqual(m["A", "A"]["mass"], 2.5)
        self.assertEqual(m["A", "B"]["energy"], 2.0)
        self.assertEqual(m["A", "B"]["mass"], 3.0)
        self.assertEqual(m["B", "B"]["energy"], 0.5)
        self.assertEqual(m["B", "B"]["mass"], 0.7)


class LinPot(relentless.model.potential.PairPotential):
    """Linear potential function"""

    def __init__(self, types, params):
        super().__init__(types, params)

    def to_json(self):
        data = super().to_json()
        data["params"] = self.coeff.params
        return data

    def _energy(self, r, m, **params):
        r, u, s = self._zeros(r)
        u[:] = m * r
        if s:
            u = u.item()
        return u

    def _force(self, r, m, **params):
        r, f, s = self._zeros(r)
        f[:] = -m
        if s:
            f = f.item()
        return f

    def _derivative(self, param, r, **params):
        r, d, s = self._zeros(r)
        if param == "m":
            d[:] = r
        if s:
            d = d.item()
        return d


class TwoVarPot(relentless.model.potential.PairPotential):
    """Mock potential function"""

    def __init__(self, types, params):
        super().__init__(types, params)

    @classmethod
    def from_json(cls, data):
        raise NotImplementedError()

    def _energy(self, r, x, y, **params):
        pass

    def _force(self, r, x, y, **params):
        pass

    def _derivative(self, param, r, **params):
        # not real derivative, just used to test functionality
        r, d, s = self._zeros(r)
        if param == "x":
            d[:] = 2 * r
        elif param == "y":
            d[:] = 3 * r
        if s:
            d = d.item()
        return d


class test_PairPotential(unittest.TestCase):
    """Unit tests for relentless.model.potential.PairPotential"""

    def test_init(self):
        """Test creation from data"""
        # test creation with only m
        p = LinPot(types=("1",), params=("m",))
        p.coeff["1", "1"]["m"] = 3.5

        coeff = relentless.model.potential.PairParameters(
            types=("1",), params=("m", "rmin", "rmax", "shift")
        )
        coeff["1", "1"]["m"] = 3.5
        coeff["1", "1"]["rmin"] = False
        coeff["1", "1"]["rmax"] = False
        coeff["1", "1"]["shift"] = False

        self.assertCountEqual(p.coeff.types, coeff.types)
        self.assertCountEqual(p.coeff.params, coeff.params)
        self.assertEqual(p.coeff.evaluate(("1", "1")), coeff.evaluate(("1", "1")))

        # test creation with m and rmin
        p = LinPot(types=("1",), params=("m", "rmin"))
        p.coeff["1", "1"]["m"] = 3.5
        p.coeff["1", "1"]["rmin"] = 0.0

        coeff = relentless.model.potential.PairParameters(
            types=("1",), params=("m", "rmin", "rmax", "shift")
        )
        coeff["1", "1"]["m"] = 3.5
        coeff["1", "1"]["rmin"] = 0.0
        coeff["1", "1"]["rmax"] = False
        coeff["1", "1"]["shift"] = False

        self.assertCountEqual(p.coeff.types, coeff.types)
        self.assertCountEqual(p.coeff.params, coeff.params)
        self.assertEqual(p.coeff.evaluate(("1", "1")), coeff.evaluate(("1", "1")))

        # test creation with m and rmax
        p = LinPot(types=("1",), params=("m", "rmax"))
        p.coeff["1", "1"]["m"] = 3.5
        p.coeff["1", "1"]["rmax"] = 1.0

        coeff = relentless.model.potential.PairParameters(
            types=("1",), params=("m", "rmin", "rmax", "shift")
        )
        coeff["1", "1"]["m"] = 3.5
        coeff["1", "1"]["rmin"] = False
        coeff["1", "1"]["rmax"] = 1.0
        coeff["1", "1"]["shift"] = False

        self.assertCountEqual(p.coeff.types, coeff.types)
        self.assertCountEqual(p.coeff.params, coeff.params)
        self.assertEqual(p.coeff.evaluate(("1", "1")), coeff.evaluate(("1", "1")))

        # test creation with m and shift
        p = LinPot(types=("1",), params=("m", "shift"))
        p.coeff["1", "1"]["m"] = 3.5
        p.coeff["1", "1"]["shift"] = True

        coeff = relentless.model.potential.PairParameters(
            types=("1",), params=("m", "rmin", "rmax", "shift")
        )
        coeff["1", "1"]["m"] = 3.5
        coeff["1", "1"]["rmin"] = False
        coeff["1", "1"]["rmax"] = False
        coeff["1", "1"]["shift"] = True

        self.assertCountEqual(p.coeff.types, coeff.types)
        self.assertCountEqual(p.coeff.params, coeff.params)
        self.assertEqual(p.coeff.evaluate(("1", "1")), coeff.evaluate(("1", "1")))

        # test creation with all params
        p = LinPot(types=("1",), params=("m", "rmin", "rmax", "shift"))
        p.coeff["1", "1"]["m"] = 3.5
        p.coeff["1", "1"]["rmin"] = 0.0
        p.coeff["1", "1"]["rmax"] = 1.0
        p.coeff["1", "1"]["shift"] = True

        coeff = relentless.model.potential.PairParameters(
            types=("1",), params=("m", "rmin", "rmax", "shift")
        )
        coeff["1", "1"]["m"] = 3.5
        coeff["1", "1"]["rmin"] = 0.0
        coeff["1", "1"]["rmax"] = 1.0
        coeff["1", "1"]["shift"] = True

        self.assertCountEqual(p.coeff.types, coeff.types)
        self.assertCountEqual(p.coeff.params, coeff.params)
        self.assertEqual(p.coeff.evaluate(("1", "1")), coeff.evaluate(("1", "1")))

    def test_energy(self):
        """Test energy method"""
        p = LinPot(types=("1",), params=("m",))
        p.coeff["1", "1"]["m"] = 2.0

        # test with no cutoffs
        u = p.energy(pair=("1", "1"), r=0.5)
        self.assertAlmostEqual(u, 1.0)
        u = p.energy(pair=("1", "1"), r=[0.25, 0.75])
        numpy.testing.assert_allclose(u, [0.5, 1.5])

        # test with rmin set
        p.coeff["1", "1"]["rmin"] = 0.5
        u = p.energy(pair=("1", "1"), r=0.6)
        self.assertAlmostEqual(u, 1.2)
        u = p.energy(pair=("1", "1"), r=[0.25, 0.75])
        numpy.testing.assert_allclose(u, [1.0, 1.5])

        # test with rmax set
        p.coeff["1", "1"].update(rmin=False, rmax=1.5)
        u = p.energy(pair=("1", "1"), r=1.0)
        self.assertAlmostEqual(u, 2.0)
        u = p.energy(pair=("1", "1"), r=[0.25, 1.75])
        numpy.testing.assert_allclose(u, [0.5, 3.0])

        # test with rmin and rmax set
        p.coeff["1", "1"]["rmin"] = 0.5
        u = p.energy(pair=("1", "1"), r=0.75)
        self.assertAlmostEqual(u, 1.5)
        u = p.energy(pair=("1", "1"), r=[0.25, 0.5, 1.5, 1.75])
        numpy.testing.assert_allclose(u, [1.0, 1.0, 3.0, 3.0])

        # test with shift set
        p.coeff["1", "1"].update(shift=True)
        u = p.energy(pair=("1", "1"), r=0.5)
        self.assertAlmostEqual(u, -2.0)
        u = p.energy(pair=("1", "1"), r=[0.25, 0.75, 1.0, 1.5])
        numpy.testing.assert_allclose(u, [-2.0, -1.5, -1.0, 0.0])

        # test with shift set without rmax
        p.coeff["1", "1"].update(rmax=False)
        with self.assertRaises(ValueError):
            u = p.energy(pair=("1", "1"), r=0.5)

    def test_force(self):
        """Test force method"""
        p = LinPot(types=("1",), params=("m",))
        p.coeff["1", "1"]["m"] = 2.0

        # test with no cutoffs
        f = p.force(pair=("1", "1"), r=0.5)
        self.assertAlmostEqual(f, -2.0)
        f = p.force(pair=("1", "1"), r=[0.25, 0.75])
        numpy.testing.assert_allclose(f, [-2.0, -2.0])

        # test with rmin set
        p.coeff["1", "1"]["rmin"] = 0.5
        f = p.force(pair=("1", "1"), r=0.6)
        self.assertAlmostEqual(f, -2.0)
        f = p.force(pair=("1", "1"), r=[0.25, 0.75])
        numpy.testing.assert_allclose(f, [0.0, -2.0])

        # test with rmax set
        p.coeff["1", "1"].update(rmin=False, rmax=1.5)
        f = p.force(pair=("1", "1"), r=1.0)
        self.assertAlmostEqual(f, -2.0)
        f = p.force(pair=("1", "1"), r=[0.25, 1.75])
        numpy.testing.assert_allclose(f, [-2.0, 0.0])

        # test with rmin and rmax set
        p.coeff["1", "1"]["rmin"] = 0.5
        f = p.force(pair=("1", "1"), r=0.75)
        self.assertAlmostEqual(f, -2.0)
        f = p.force(pair=("1", "1"), r=[0.25, 0.5, 1.5, 1.75])
        numpy.testing.assert_allclose(f, [0.0, -2.0, -2.0, 0.0])

        # test with shift set
        p.coeff["1", "1"].update(shift=True)
        f = p.force(pair=("1", "1"), r=0.5)
        self.assertAlmostEqual(f, -2.0)
        f = p.force(pair=("1", "1"), r=[1.0, 1.5])
        numpy.testing.assert_allclose(f, [-2.0, -2.0])

    def test_derivative_values(self):
        """Test derivative method with different param values"""
        p = LinPot(types=("1",), params=("m",))
        x = relentless.model.IndependentVariable(value=2.0)
        p.coeff["1", "1"]["m"] = x

        # test with no cutoffs
        d = p.derivative(pair=("1", "1"), var=x, r=0.5)
        self.assertAlmostEqual(d, 0.5)
        d = p.derivative(pair=("1", "1"), var=x, r=[0.25, 0.75])
        numpy.testing.assert_allclose(d, [0.25, 0.75])

        # test with rmin set
        rmin = relentless.model.IndependentVariable(value=0.5)
        p.coeff["1", "1"]["rmin"] = rmin
        d = p.derivative(pair=("1", "1"), var=x, r=0.6)
        self.assertAlmostEqual(d, 0.6)
        d = p.derivative(pair=("1", "1"), var=x, r=[0.25, 0.75])
        numpy.testing.assert_allclose(d, [0.5, 0.75])

        # test with rmax set
        rmax = relentless.model.IndependentVariable(value=1.5)
        p.coeff["1", "1"].update(rmin=False, rmax=rmax)
        d = p.derivative(pair=("1", "1"), var=x, r=1.0)
        self.assertAlmostEqual(d, 1.0)
        d = p.derivative(pair=("1", "1"), var=x, r=[0.25, 1.75])
        numpy.testing.assert_allclose(d, [0.25, 1.5])

        # test with rmin and rmax set
        p.coeff["1", "1"]["rmin"] = rmin
        d = p.derivative(pair=("1", "1"), var=x, r=0.75)
        self.assertAlmostEqual(d, 0.75)
        d = p.derivative(pair=("1", "1"), var=x, r=[0.25, 0.5, 1.5, 1.75])
        numpy.testing.assert_allclose(d, [0.5, 0.5, 1.5, 1.5])

        # test w.r.t. rmin and rmax
        d = p.derivative(pair=("1", "1"), var=rmin, r=[0.25, 1.0, 2.0])
        numpy.testing.assert_allclose(d, [2.0, 0.0, 0.0])
        d = p.derivative(pair=("1", "1"), var=rmax, r=[0.25, 1.0, 2.0])
        numpy.testing.assert_allclose(d, [0.0, 0.0, 2.0])

        # test parameter derivative with shift set
        p.coeff["1", "1"].update(shift=True)
        d = p.derivative(pair=("1", "1"), var=x, r=0.5)
        self.assertAlmostEqual(d, -1.0)
        d = p.derivative(pair=("1", "1"), var=x, r=[0.25, 1.0, 1.5, 1.75])
        numpy.testing.assert_allclose(d, [-1.0, -0.5, 0.0, 0.0])

        # test w.r.t. rmin and rmax, shift set
        d = p.derivative(pair=("1", "1"), var=rmin, r=[0.25, 1.0, 2.0])
        numpy.testing.assert_allclose(d, [2.0, 0.0, 0.0])
        d = p.derivative(pair=("1", "1"), var=rmax, r=[0.25, 1.0, 2.0])
        numpy.testing.assert_allclose(d, [-2.0, -2.0, 0.0])

    def test_derivative_types(self):
        """Test derivative method with different param types."""
        q = LinPot(types=("1",), params=("m",))
        x = relentless.model.IndependentVariable(value=4.0)
        y = relentless.model.IndependentVariable(value=64.0)
        z = relentless.model.GeometricMean(x, y)
        q.coeff["1", "1"]["m"] = z

        # test with respect to dependent variable parameter
        d = q.derivative(pair=("1", "1"), var=z, r=2.0)
        self.assertAlmostEqual(d, 2.0)

        # test with respect to independent variable on which parameter is dependent
        d = q.derivative(pair=("1", "1"), var=x, r=1.5)
        self.assertAlmostEqual(d, 3.0)
        d = q.derivative(pair=("1", "1"), var=y, r=4.0)
        self.assertAlmostEqual(d, 0.5)

        # test invalid derivative w.r.t. scalar
        a = 2.5
        q.coeff["1", "1"]["m"] = a
        with self.assertRaises(TypeError):
            d = q.derivative(pair=("1", "1"), var=a, r=2.0)

        # test with respect to independent variable which is
        # related to a SameAs variable
        r = TwoVarPot(types=("1",), params=("x", "y"))

        r.coeff["1", "1"]["x"] = x
        r.coeff["1", "1"]["y"] = relentless.model.variable.SameAs(x)
        d = r.derivative(pair=("1", "1"), var=x, r=4.0)
        self.assertAlmostEqual(d, 20.0)

        r.coeff["1", "1"]["y"] = x
        r.coeff["1", "1"]["x"] = relentless.model.variable.SameAs(x)
        d = r.derivative(pair=("1", "1"), var=x, r=4.0)
        self.assertAlmostEqual(d, 20.0)

    def test_iteration(self):
        """Test iteration on PairPotential object"""
        p = LinPot(types=("1", "2"), params=("m",))
        for pair in p.coeff:
            p.coeff[pair]["m"] = 2.0
            p.coeff[pair]["rmin"] = 0.0
            p.coeff[pair]["rmax"] = 1.0

        self.assertEqual(
            dict(p.coeff["1", "1"]),
            {"m": 2.0, "rmin": 0.0, "rmax": 1.0, "shift": False},
        )
        self.assertEqual(
            dict(p.coeff["1", "2"]),
            {"m": 2.0, "rmin": 0.0, "rmax": 1.0, "shift": False},
        )
        self.assertEqual(
            dict(p.coeff["2", "2"]),
            {"m": 2.0, "rmin": 0.0, "rmax": 1.0, "shift": False},
        )

    def test_json(self):
        """Test saving to file"""
        p = LinPot(types=("1",), params=("m", "rmin", "rmax"))
        p.coeff["1", "1"]["m"] = 2.0
        p.coeff["1", "1"]["rmin"] = 0.0
        p.coeff["1", "1"]["rmax"] = 1.0
        p.coeff["1", "1"]["shift"] = True

        data = p.to_json()
        self.assertEqual(data["id"], p.id)
        self.assertEqual(data["name"], p.name)

        p2 = LinPot.from_json(data)
        self.assertEqual(p2.coeff["1", "1"]["m"], 2.0)
        self.assertEqual(p2.coeff["1", "1"]["rmin"], 0.0)
        self.assertEqual(p2.coeff["1", "1"]["rmax"], 1.0)
        self.assertTrue(p2.coeff["1", "1"]["shift"])

    def test_save(self):
        """Test saving to file"""
        temp = tempfile.NamedTemporaryFile()
        p = LinPot(types=("1",), params=("m", "rmin", "rmax"))
        p.coeff["1", "1"]["m"] = 2.0
        p.coeff["1", "1"]["rmin"] = 0.0
        p.coeff["1", "1"]["rmax"] = 1.0
        p.coeff["1", "1"]["shift"] = True
        p.save(temp.name)

        p2 = LinPot.from_file(temp.name)
        self.assertEqual(p2.coeff["1", "1"]["m"], 2.0)
        self.assertEqual(p2.coeff["1", "1"]["rmin"], 0.0)
        self.assertEqual(p2.coeff["1", "1"]["rmax"], 1.0)
        self.assertTrue(p2.coeff["1", "1"]["shift"])

        temp.close()


class test_LennardJones(unittest.TestCase):
    """Unit tests for relentless.model.potential.LennardJones"""

    def test_init(self):
        """Test creation from data"""
        lj = relentless.model.potential.LennardJones(types=("1",))
        coeff = relentless.model.potential.PairParameters(
            types=("1",), params=("epsilon", "sigma", "rmin", "rmax", "shift")
        )
        for pair in coeff:
            coeff[pair]["rmin"] = False
            coeff[pair]["rmax"] = False
            coeff[pair]["shift"] = False
        self.assertCountEqual(lj.coeff.types, coeff.types)
        self.assertCountEqual(lj.coeff.params, coeff.params)

    def test_energy(self):
        """Test _energy method"""
        lj = relentless.model.potential.LennardJones(types=("1",))

        # test scalar r
        r_input = 0.5
        u_actual = 0
        u = lj._energy(r=r_input, epsilon=1.0, sigma=0.5)
        self.assertAlmostEqual(u, u_actual)

        # test array r
        r_input = numpy.array([0, 1, 1.5])
        u_actual = numpy.array([numpy.inf, -0.061523438, -0.0054794417])
        u = lj._energy(r=r_input, epsilon=1.0, sigma=0.5)
        numpy.testing.assert_allclose(u, u_actual)

        # test negative sigma
        with self.assertRaises(ValueError):
            u = lj._energy(r=r_input, epsilon=1.0, sigma=-1.0)

    def test_force(self):
        """Test _force method"""
        lj = relentless.model.potential.LennardJones(types=("1",))

        # test scalar r
        r_input = 0.5
        f_actual = 48
        f = lj._force(r=r_input, epsilon=1.0, sigma=0.5)
        self.assertAlmostEqual(f, f_actual)

        # test array r
        r_input = numpy.array([0, 1, 1.5])
        f_actual = numpy.array([numpy.inf, -0.36328125, -0.02188766])
        f = lj._force(r=r_input, epsilon=1.0, sigma=0.5)
        numpy.testing.assert_allclose(f, f_actual)

        # test negative sigma
        with self.assertRaises(ValueError):
            lj._force(r=r_input, epsilon=1.0, sigma=-1.0)

    def test_derivative(self):
        """Test _derivative method"""
        lj = relentless.model.potential.LennardJones(types=("1",))

        # w.r.t. epsilon
        # test scalar r
        r_input = 0.5
        d_actual = 0
        d = lj._derivative(param="epsilon", r=r_input, epsilon=1.0, sigma=0.5)
        self.assertAlmostEqual(d, d_actual)

        # test array r
        r_input = numpy.array([0, 1, 1.5])
        d_actual = numpy.array([numpy.inf, -0.061523438, -0.0054794417])
        d = lj._derivative(param="epsilon", r=r_input, epsilon=1.0, sigma=0.5)
        numpy.testing.assert_allclose(d, d_actual)

        # w.r.t. sigma
        # test scalar r
        r_input = 0.5
        d_actual = 48
        d = lj._derivative(param="sigma", r=r_input, epsilon=1.0, sigma=0.5)
        self.assertAlmostEqual(d, d_actual)

        # test array r
        r_input = numpy.array([0, 1, 1.5])
        d_actual = numpy.array([numpy.inf, -0.7265625, -0.06566298])
        d = lj._derivative(param="sigma", r=r_input, epsilon=1.0, sigma=0.5)
        numpy.testing.assert_allclose(d, d_actual)

        # test negative sigma
        with self.assertRaises(ValueError):
            lj._derivative(param="sigma", r=r_input, epsilon=1.0, sigma=-1.0)

        # test invalid param
        with self.assertRaises(ValueError):
            lj._derivative(param="simga", r=r_input, epsilon=1.0, sigma=1.0)

    def test_json(self):
        lj = relentless.model.potential.LennardJones(types=("1",), name="lj")
        lj.coeff["1", "1"].update(
            epsilon=1.0, sigma=relentless.model.IndependentVariable(2.0)
        )
        data = lj.to_json()

        lj2 = relentless.model.potential.LennardJones.from_json(data)
        self.assertEqual(lj2.coeff["1", "1"]["epsilon"], 1.0)
        self.assertEqual(lj2.coeff["1", "1"]["sigma"], 2.0)


class test_PairSpline(unittest.TestCase):
    """Unit tests for relentless.model.potential.PairSpline"""

    def test_init(self):
        """Test creation from data"""
        # test diff mode
        s = relentless.model.potential.PairSpline(types=("1",), num_knots=3)
        self.assertEqual(s.num_knots, 3)
        self.assertEqual(s.mode, "diff")
        coeff = relentless.model.potential.PairParameters(
            types=("1",),
            params=(
                "dr-0",
                "dr-1",
                "dr-2",
                "diff-0",
                "diff-1",
                "diff-2",
                "rmin",
                "rmax",
                "shift",
            ),
        )
        self.assertCountEqual(s.coeff.types, coeff.types)
        self.assertCountEqual(s.coeff.params, coeff.params)

        # test value mode
        s = relentless.model.potential.PairSpline(
            types=("1",), num_knots=3, mode="value"
        )
        self.assertEqual(s.num_knots, 3)
        self.assertEqual(s.mode, "value")
        coeff = relentless.model.potential.PairParameters(
            types=("1",),
            params=(
                "dr-0",
                "dr-1",
                "dr-2",
                "value-0",
                "value-1",
                "value-2",
                "rmin",
                "rmax",
                "shift",
            ),
        )
        self.assertCountEqual(s.coeff.types, coeff.types)
        self.assertCountEqual(s.coeff.params, coeff.params)

        # test invalid number of knots
        with self.assertRaises(ValueError):
            s = relentless.model.potential.PairSpline(types=("1",), num_knots=1)

        # test invalid mode
        with self.assertRaises(ValueError):
            s = relentless.model.potential.PairSpline(
                types=("1",), num_knots=3, mode="val"
            )

    def test_from_array(self):
        """Test from_array method and knots generator"""
        r_arr = [1, 2, 3]
        u_arr = [9, 4, 1]
        u_arr_diff = [5, 3, 1]

        # test diff mode
        s = relentless.model.potential.PairSpline(types=("1",), num_knots=3)
        s.from_array(pair=("1", "1"), r=r_arr, u=u_arr)

        dvars = []
        for i, (r, k) in enumerate(s.knots(pair=("1", "1"))):
            self.assertAlmostEqual(r.value, 1.0)
            self.assertAlmostEqual(k.value, u_arr_diff[i])
            self.assertIsInstance(r, relentless.model.IndependentVariable)
            self.assertIsInstance(k, relentless.model.IndependentVariable)
            if i < s.num_knots - 1:
                dvars.append(k)
        self.assertCountEqual(s.design_variables, dvars)

        # test value mode
        s = relentless.model.potential.PairSpline(
            types=("1",), num_knots=3, mode="value"
        )
        s.from_array(pair=("1", "1"), r=r_arr, u=u_arr)

        dvars = []
        for i, (r, k) in enumerate(s.knots(pair=("1", "1"))):
            self.assertAlmostEqual(r.value, 1.0)
            self.assertAlmostEqual(k.value, u_arr[i])
            self.assertIsInstance(r, relentless.model.IndependentVariable)
            self.assertIsInstance(k, relentless.model.IndependentVariable)
            if i != s.num_knots - 1:
                dvars.append(k)
        self.assertCountEqual(s.design_variables, dvars)

        # test invalid r and u shapes
        r_arr = [2, 3]
        with self.assertRaises(ValueError):
            s.from_array(pair=("1", "1"), r=r_arr, u=u_arr)

        r_arr = [1, 2, 3]
        u_arr = [1, 2]
        with self.assertRaises(ValueError):
            s.from_array(pair=("1", "1"), r=r_arr, u=u_arr)

    def test_energy(self):
        """Test energy method"""
        r_arr = [1, 2, 3]
        u_arr = [9, 4, 1]

        # test diff mode
        s = relentless.model.potential.PairSpline(types=("1",), num_knots=3)
        s.from_array(pair=("1", "1"), r=r_arr, u=u_arr)
        u_actual = numpy.array([6.25, 2.25, 1])
        u = s.energy(pair=("1", "1"), r=[1.5, 2.5, 3.5])
        numpy.testing.assert_allclose(u, u_actual)

        # test value mode
        s = relentless.model.potential.PairSpline(
            types=("1",), num_knots=3, mode="value"
        )
        s.from_array(pair=("1", "1"), r=r_arr, u=u_arr)
        u_actual = numpy.array([6.25, 2.25, 1])
        u = s.energy(pair=("1", "1"), r=[1.5, 2.5, 3.5])
        numpy.testing.assert_allclose(u, u_actual)

        # test PairSpline with 2 knots
        s = relentless.model.potential.PairSpline(
            types=("1",), num_knots=2, mode="value"
        )
        s.from_array(pair=("1", "1"), r=[1, 2], u=[4, 2])
        u = s.energy(pair=("1", "1"), r=1.5)
        self.assertAlmostEqual(u, 3)

    def test_force(self):
        """Test force method"""
        r_arr = [1, 2, 3]
        u_arr = [9, 4, 1]

        # test diff mode
        s = relentless.model.potential.PairSpline(types=("1",), num_knots=3)
        s.from_array(pair=("1", "1"), r=r_arr, u=u_arr)
        f_actual = numpy.array([5, 3, 0])
        f = s.force(pair=("1", "1"), r=[1.5, 2.5, 3.5])
        numpy.testing.assert_allclose(f, f_actual)

        # test value mode
        s = relentless.model.potential.PairSpline(
            types=("1",), num_knots=3, mode="value"
        )
        s.from_array(pair=("1", "1"), r=r_arr, u=u_arr)
        f_actual = numpy.array([5, 3, 0])
        f = s.force(pair=("1", "1"), r=[1.5, 2.5, 3.5])
        numpy.testing.assert_allclose(f, f_actual)

        # test PairSpline with 2 knots
        s = relentless.model.potential.PairSpline(
            types=("1",), num_knots=2, mode="value"
        )
        s.from_array(pair=("1", "1"), r=[1, 2], u=[4, 2])
        f = s.force(pair=("1", "1"), r=1.5)
        self.assertAlmostEqual(f, 2)

    def test_derivative(self):
        """Test derivative method"""
        r_arr = [1, 2, 3]
        u_arr = [9, 4, 1]

        # test diff mode
        s = relentless.model.potential.PairSpline(types=("1",), num_knots=3)
        s.from_array(pair=("1", "1"), r=r_arr, u=u_arr)
        d_actual = numpy.array([1.125, 0.625, 0])
        param = list(s.knots(("1", "1")))[1][1]
        d = s.derivative(pair=("1", "1"), var=param, r=[1.5, 2.5, 3.5])
        numpy.testing.assert_allclose(d, d_actual)

        # test value mode
        s = relentless.model.potential.PairSpline(
            types=("1",), num_knots=3, mode="value"
        )
        s.from_array(pair=("1", "1"), r=r_arr, u=u_arr)
        d_actual = numpy.array([0.75, 0.75, 0])
        param = list(s.knots(("1", "1")))[1][1]
        d = s.derivative(pair=("1", "1"), var=param, r=[1.5, 2.5, 3.5])
        numpy.testing.assert_allclose(d, d_actual)

    def test_json(self):
        r_arr = [1, 2, 3]
        u_arr = [9, 4, 1]
        u_arr_diff = [5, 3, 1]

        s = relentless.model.potential.PairSpline(types=("1",), num_knots=3)
        s.from_array(pair=("1", "1"), r=r_arr, u=u_arr)
        data = s.to_json()

        s2 = relentless.model.potential.PairSpline.from_json(data)
        for i, (r, k) in enumerate(s2.knots(pair=("1", "1"))):
            self.assertAlmostEqual(r.value, 1.0)
            self.assertAlmostEqual(k.value, u_arr_diff[i])


class test_Yukawa(unittest.TestCase):
    """Unit tests for relentless.model.potential.Yukawa"""

    def test_init(self):
        """Test creation from data"""
        y = relentless.model.potential.Yukawa(types=("1",))
        coeff = relentless.model.potential.PairParameters(
            types=("1",), params=("epsilon", "kappa", "rmin", "rmax", "shift")
        )
        for pair in coeff:
            coeff[pair]["rmin"] = False
            coeff[pair]["rmax"] = False
            coeff[pair]["shift"] = False
        self.assertCountEqual(y.coeff.types, coeff.types)
        self.assertCountEqual(y.coeff.params, coeff.params)

    def test_energy(self):
        """Test _energy method"""
        y = relentless.model.potential.Yukawa(types=("1",))

        # test scalar r
        r_input = 0.5
        u_actual = 1.5576016
        u = y._energy(r=r_input, epsilon=1.0, kappa=0.5)
        self.assertAlmostEqual(u, u_actual)

        # test array r
        r_input = numpy.array([0, 1, 1.5])
        u_actual = numpy.array([numpy.inf, 0.60653066, 0.31491104])
        u = y._energy(r=r_input, epsilon=1.0, kappa=0.5)
        numpy.testing.assert_allclose(u, u_actual)

        # test negative kappa
        with self.assertRaises(ValueError):
            u = y._energy(r=r_input, epsilon=1.0, kappa=-1.0)

    def test_force(self):
        """Test _force method"""
        y = relentless.model.potential.Yukawa(types=("1",))

        # test scalar r
        r_input = 0.5
        f_actual = 3.8940039
        f = y._force(r=r_input, epsilon=1.0, kappa=0.5)
        self.assertAlmostEqual(f, f_actual)

        # test array r
        r_input = numpy.array([0, 1, 1.5])
        f_actual = numpy.array([numpy.inf, 0.90979599, 0.36739621])
        f = y._force(r=r_input, epsilon=1.0, kappa=0.5)
        numpy.testing.assert_allclose(f, f_actual)

        # test negative kappa
        with self.assertRaises(ValueError):
            y._force(r=r_input, epsilon=1.0, kappa=-1.0)

    def test_derivative(self):
        """Test _derivative method"""
        y = relentless.model.potential.Yukawa(types=("1",))

        # w.r.t. epsilon
        # test scalar r
        r_input = 0.5
        d_actual = 1.5576016
        d = y._derivative(param="epsilon", r=r_input, epsilon=1.0, kappa=0.5)
        self.assertAlmostEqual(d, d_actual)

        # test array r
        r_input = numpy.array([0, 1, 1.5])
        d_actual = numpy.array([numpy.inf, 0.60653066, 0.31491104])
        d = y._derivative(param="epsilon", r=r_input, epsilon=1.0, kappa=0.5)
        numpy.testing.assert_allclose(d, d_actual)

        # w.r.t. kappa
        # test scalar r
        r_input = 0.5
        d_actual = -0.77880078
        d = y._derivative(param="kappa", r=r_input, epsilon=1.0, kappa=0.5)
        self.assertAlmostEqual(d, d_actual)

        # test array r
        r_input = numpy.array([0, 1, 1.5])
        d_actual = numpy.array([-1, -0.60653066, -0.47236655])
        d = y._derivative(param="kappa", r=r_input, epsilon=1.0, kappa=0.5)
        numpy.testing.assert_allclose(d, d_actual)

        # test negative kappa
        with self.assertRaises(ValueError):
            y._derivative(param="kappa", r=r_input, epsilon=1.0, kappa=-1.0)

        # test invalid param
        with self.assertRaises(ValueError):
            y._derivative(param="kapppa", r=r_input, epsilon=1.0, kappa=1.0)

    def test_json(self):
        y = relentless.model.potential.Yukawa(types=("1",), name="yukawa")
        y.coeff["1", "1"].update(
            epsilon=1.0, kappa=relentless.model.IndependentVariable(0.5)
        )
        data = y.to_json()

        y2 = relentless.model.potential.Yukawa.from_json(data)
        self.assertEqual(y2.coeff["1", "1"]["epsilon"], 1.0)
        self.assertEqual(y2.coeff["1", "1"]["kappa"], 0.5)


class test_Colloid(unittest.TestCase):
    """Unit tests for relentless.model.potential.Colloid"""

    solvent_solvent = (
        (
            dict(A=144.0, a_1=0.0, a_2=0.0, sigma=1.0),
            (
                (1.0, 0.0, -24.0, 0.0, numpy.nan, numpy.nan, 24.0),
                (
                    2.0 ** (1.0 / 6.0),
                    -1.0,
                    0.0,
                    -0.006944444444444444,
                    numpy.nan,
                    numpy.nan,
                    0.0,
                ),
                (
                    1.5,
                    -0.3203365942785747,
                    1.1580288310461556,
                    -0.0022245596824901019,
                    numpy.nan,
                    numpy.nan,
                    -1.7370432465692335,
                ),
                (
                    3.0,
                    -0.005479441744238777,
                    0.010943830077092283,
                    -0.00003805167877943595,
                    numpy.nan,
                    numpy.nan,
                    -0.03283149023127685,
                ),
            ),
        ),
        (
            dict(A=100.0, a_1=0.0, a_2=0.0, sigma=1.5),
            (
                (
                    1.5,
                    0.0,
                    -11.11111111111111,
                    0.0,
                    numpy.nan,
                    numpy.nan,
                    11.11111111111111,
                ),
                (
                    2.0,
                    -0.406394898891449,
                    0.9552150964736938,
                    -0.00406394898891449,
                    numpy.nan,
                    numpy.nan,
                    -1.273620128631592,
                ),
                (
                    4.0,
                    -0.007703280061832629,
                    0.01152269724116195,
                    -0.00007703280061832629,
                    numpy.nan,
                    numpy.nan,
                    -0.030727192643098533,
                ),
            ),
        ),
    )
    # the radius of the solvent is zero, so du/da_2 is undefined here
    colloid_solvent = (
        (
            dict(A=144.0, a_1=5.0, a_2=0.0, sigma=1.0),
            (
                (
                    5.5,
                    217.49659078678128,
                    -4289.5311877375798,
                    1.51039299157487,
                    4293.8190793115228,
                    numpy.nan,
                    2123.326135999075,
                ),
                (
                    6.0,
                    -2.5719258700326557,
                    5.852060423691716,
                    -0.01786059631967122,
                    -5.999316986698852,
                    numpy.nan,
                    -5.115777608656035,
                ),
                (
                    7.0,
                    -0.28864500651777615,
                    0.5030653580038285,
                    -0.002004479211929001,
                    -0.531952711695585,
                    numpy.nan,
                    -0.8616939475488743,
                ),
                (
                    9.0,
                    -0.022775950658064885,
                    0.0219610746719893,
                    -0.00015816632401433948,
                    -0.025865584741098934,
                    numpy.nan,
                    -0.06832174834240903,
                ),
            ),
        ),
        (
            dict(A=100.0, a_1=2.0, a_2=0.0, sigma=1.5),
            (
                (
                    3.0,
                    4.09893216,
                    -66.369915648,
                    0.0409893216,
                    66.709678752,
                    numpy.nan,
                    43.79359296,
                ),
                (
                    4.0,
                    -0.3350547507957176,
                    0.6357828776041667,
                    -0.003350547507957176,
                    -0.8054860432942708,
                    numpy.nan,
                    -0.6214396158854167,
                ),
                (
                    6.0,
                    -0.0182969151501311,
                    0.020565352224366507,
                    -0.000182969151501311,
                    -0.034291579122509575,
                    numpy.nan,
                    -0.036539303400786594,
                ),
            ),
        ),
    )
    colloid_colloid = (
        (
            dict(A=40.0, a_1=5.0, a_2=5.0, sigma=1.0),
            (
                (
                    10.5,
                    -19.707271406495278 + 9.355706736444896,
                    -77.6888084906437,
                    -0.25878911675125954,
                    75.95982487330895,
                    75.95982487330895,
                    56.13424041866938,
                ),
                (
                    11.0,
                    -6.952716090499538 + 0.0674362737661894,
                    10.874942482441514,
                    -0.1721319954183337,
                    -12.002898494945379,
                    -12.002898494945379,
                    0.4046176425971364,
                ),
                (
                    12.0,
                    -1.9864146195207942 + 0.00045056523460382724,
                    1.9911351413483565,
                    -0.04964910135715476,
                    -2.38963250875879,
                    -2.38963250875879,
                    0.0027033914076229635,
                ),
                (
                    15.0,
                    -0.22957038213402143 + 4.745379530627106e-7,
                    0.12641902139249203,
                    -0.005739247689901709,
                    -0.18962881681150988,
                    -0.18962881681150988,
                    2.847227718376264e-6,
                ),
            ),
        ),
        (
            dict(A=100.0, a_1=3.0, a_2=2.0, sigma=1.5),
            (
                (
                    6.0,
                    -4.6052240845865105 + 0.7834944481845508,
                    3.5958738437476654,
                    -0.0382172963640196,
                    -4.745552542745822,
                    -6.019776061677916,
                    3.1339777927382033,
                ),
                (
                    7.0,
                    -0.9475469906675782 + 0.004509543379147847,
                    1.198150618277766,
                    -0.009430374472884303,
                    -1.5443344755719105,
                    -1.890554080751759,
                    0.01803817351659139,
                ),
                (
                    10.0,
                    -0.0596730768973621 + 3.1908131229621434e-6,
                    0.04178634748843868,
                    -0.0005966988608423914,
                    -0.07312900773456381,
                    -0.09924779827971656,
                    0.00001276325249184857,
                ),
            ),
        ),
    )
    # the colloid-colloid repulsion is a sum of large terms of opposite sign,
    # so it loses precision when it is small relative to the attraction
    rtol = 1e-7
    atol = 1e-12

    def _references(self):
        """Iterate over parameters and reference values as arrays."""
        for refs in (self.solvent_solvent, self.colloid_solvent, self.colloid_colloid):
            for coeff, values in refs:
                yield coeff, numpy.array(values).T

    @staticmethod
    def _swap_radii(coeff):
        swapped = dict(coeff)
        swapped["a_1"] = coeff["a_2"]
        swapped["a_2"] = coeff["a_1"]
        return swapped

    def test_init(self):
        """Test creation from data"""
        c = relentless.model.potential.Colloid(types=("1",))
        coeff = relentless.model.potential.PairParameters(
            types=("1",), params=("A", "a_1", "a_2", "sigma", "rmin", "rmax", "shift")
        )
        for pair in coeff:
            coeff[pair]["rmin"] = False
            coeff[pair]["rmax"] = False
            coeff[pair]["shift"] = False
        self.assertCountEqual(c.coeff.types, coeff.types)
        self.assertCountEqual(c.coeff.params, coeff.params)

    def test_energy(self):
        """Test _energy method"""
        c = relentless.model.potential.Colloid(types=("1",))

        for coeff, (r, u_actual, _, _, _, _, _) in self._references():
            # test array r
            u = c._energy(r=r, **coeff)
            numpy.testing.assert_allclose(
                u, u_actual, rtol=self.rtol, atol=self.atol, err_msg=str(coeff)
            )

            # test scalar r
            u = c._energy(r=r[-1], **coeff)
            self.assertIsInstance(u, float)
            self.assertAlmostEqual(u, u_actual[-1], delta=self.rtol * abs(u_actual[-1]))

            # test swapping the radii
            u = c._energy(r=r, **self._swap_radii(coeff))
            numpy.testing.assert_allclose(
                u, u_actual, rtol=self.rtol, atol=self.atol, err_msg=str(coeff)
            )

            # test at and inside contact
            r_contact = coeff["a_1"] + coeff["a_2"]
            u = c._energy(r=[0.5 * r_contact, r_contact], **coeff)
            numpy.testing.assert_array_equal(u, [numpy.inf, numpy.inf])

        # test invalid parameters
        with self.assertRaises(ValueError):
            c._energy(r=1.0, A=1.0, a_1=-1.0, a_2=1.0, sigma=1.0)
        with self.assertRaises(ValueError):
            c._energy(r=1.0, A=1.0, a_1=1.0, a_2=-1.0, sigma=1.0)
        with self.assertRaises(ValueError):
            c._energy(r=1.0, A=1.0, a_1=1.0, a_2=1.0, sigma=-1.0)
        with self.assertRaises(ValueError):
            c._energy(r=1.0, A=1.0, a_1=1.0, a_2=1.0, sigma=0.0)

    def test_force(self):
        """Test _force method"""
        c = relentless.model.potential.Colloid(types=("1",))

        for coeff, (r, _, du_dr, _, _, _, _) in self._references():
            f_actual = -du_dr

            # test array r
            f = c._force(r=r, **coeff)
            numpy.testing.assert_allclose(
                f, f_actual, rtol=self.rtol, atol=self.atol, err_msg=str(coeff)
            )

            # test scalar r
            f = c._force(r=r[-1], **coeff)
            self.assertIsInstance(f, float)
            self.assertAlmostEqual(f, f_actual[-1], delta=self.rtol * abs(f_actual[-1]))

            # test swapping the radii
            f = c._force(r=r, **self._swap_radii(coeff))
            numpy.testing.assert_allclose(
                f, f_actual, rtol=self.rtol, atol=self.atol, err_msg=str(coeff)
            )

            # test at and inside contact
            r_contact = coeff["a_1"] + coeff["a_2"]
            f = c._force(r=[0.5 * r_contact, r_contact], **coeff)
            numpy.testing.assert_array_equal(f, [numpy.inf, numpy.inf])

        # test invalid parameters
        with self.assertRaises(ValueError):
            c._force(r=1.0, A=1.0, a_1=-1.0, a_2=1.0, sigma=1.0)
        with self.assertRaises(ValueError):
            c._force(r=1.0, A=1.0, a_1=1.0, a_2=-1.0, sigma=1.0)
        with self.assertRaises(ValueError):
            c._force(r=1.0, A=1.0, a_1=1.0, a_2=1.0, sigma=-1.0)
        with self.assertRaises(ValueError):
            c._force(r=1.0, A=1.0, a_1=1.0, a_2=1.0, sigma=0.0)

    def test_derivative(self):
        """Test _derivative method"""
        c = relentless.model.potential.Colloid(types=("1",))

        for coeff, (r, _, _, du_dA, du_da_1, du_da_2, du_dsigma) in self._references():
            d_actual = {"A": du_dA, "a_1": du_da_1, "a_2": du_da_2, "sigma": du_dsigma}
            for param in d_actual:
                err_msg = "{} {}".format(param, coeff)

                # test radius that is zero cannot be differentiated
                if coeff[param] == 0:
                    self.assertTrue(numpy.all(numpy.isnan(d_actual[param])))
                    with self.assertRaises(ValueError):
                        c._derivative(param=param, r=r, **coeff)
                    continue

                # test array r
                d = c._derivative(param=param, r=r, **coeff)
                numpy.testing.assert_allclose(
                    d, d_actual[param], rtol=self.rtol, atol=self.atol, err_msg=err_msg
                )

                # test scalar r
                d = c._derivative(param=param, r=r[-1], **coeff)
                self.assertIsInstance(d, float)
                self.assertAlmostEqual(
                    d, d_actual[param][-1], delta=self.rtol * abs(d_actual[param][-1])
                )

                # test swapping the radii, which also swaps their derivatives
                swapped_param = {"a_1": "a_2", "a_2": "a_1"}.get(param, param)
                d = c._derivative(param=swapped_param, r=r, **self._swap_radii(coeff))
                numpy.testing.assert_allclose(
                    d, d_actual[param], rtol=self.rtol, atol=self.atol, err_msg=err_msg
                )

                # test at and inside contact
                r_contact = coeff["a_1"] + coeff["a_2"]
                d = c._derivative(param=param, r=[0.5 * r_contact, r_contact], **coeff)
                numpy.testing.assert_array_equal(d, [numpy.inf, numpy.inf])

        # test invalid parameters
        with self.assertRaises(ValueError):
            c._derivative(param="A", r=1.0, A=1.0, a_1=-1.0, a_2=1.0, sigma=1.0)
        with self.assertRaises(ValueError):
            c._derivative(param="A", r=1.0, A=1.0, a_1=1.0, a_2=-1.0, sigma=1.0)
        with self.assertRaises(ValueError):
            c._derivative(param="A", r=1.0, A=1.0, a_1=1.0, a_2=1.0, sigma=-1.0)
        with self.assertRaises(ValueError):
            c._derivative(param="A", r=1.0, A=1.0, a_1=1.0, a_2=1.0, sigma=0.0)

        # test invalid param for each interaction
        for a_1, a_2 in ((0.0, 0.0), (1.0, 0.0), (1.0, 1.0)):
            with self.assertRaises(ValueError):
                c._derivative(param="a", r=3.0, A=1.0, a_1=a_1, a_2=a_2, sigma=1.0)

    def test_derivative_finite_difference(self):
        """Test _force and _derivative are consistent with _energy"""
        c = relentless.model.potential.Colloid(types=("1",))

        for coeff, (r, _, _, _, _, _, _) in self._references():
            # central difference in r
            h = 1.0e-5
            f_actual = -(c._energy(r + h, **coeff) - c._energy(r - h, **coeff)) / (
                2 * h
            )
            numpy.testing.assert_allclose(
                c._force(r, **coeff), f_actual, rtol=1e-5, atol=1e-6
            )

            # central difference in parameters, skipping radii that are zero
            for param in ("A", "a_1", "a_2", "sigma"):
                if coeff[param] == 0:
                    continue
                high = dict(coeff)
                high[param] += h
                low = dict(coeff)
                low[param] -= h
                d_actual = (c._energy(r, **high) - c._energy(r, **low)) / (2 * h)
                numpy.testing.assert_allclose(
                    c._derivative(param, r, **coeff),
                    d_actual,
                    rtol=1e-5,
                    atol=1e-6,
                    err_msg="{} {}".format(param, coeff),
                )

    def test_variables(self):
        """Test energy, force, and derivative methods with variables"""
        A = relentless.model.IndependentVariable(100.0)
        a_1 = relentless.model.IndependentVariable(3.0)
        a_2 = relentless.model.IndependentVariable(2.0)
        sigma = relentless.model.IndependentVariable(1.5)
        c = relentless.model.potential.Colloid(types=("1",))
        c.coeff["1", "1"].update(A=A, a_1=a_1, a_2=a_2, sigma=sigma)

        _, values = self.colloid_colloid[1]
        r, u, du_dr, du_dA, du_da_1, du_da_2, du_dsigma = numpy.array(values).T
        pair = ("1", "1")
        numpy.testing.assert_allclose(c.energy(pair, r), u, rtol=self.rtol)
        numpy.testing.assert_allclose(c.force(pair, r), -du_dr, rtol=self.rtol)
        numpy.testing.assert_allclose(c.derivative(pair, A, r), du_dA, rtol=self.rtol)
        numpy.testing.assert_allclose(
            c.derivative(pair, a_1, r), du_da_1, rtol=self.rtol
        )
        numpy.testing.assert_allclose(
            c.derivative(pair, a_2, r), du_da_2, rtol=self.rtol
        )
        numpy.testing.assert_allclose(
            c.derivative(pair, sigma, r), du_dsigma, rtol=self.rtol
        )

        # truncate and shift at the last point
        c.coeff[pair].update(rmax=r[-1], shift=True)
        r = numpy.append(r, r[-1] + 1.0)
        numpy.testing.assert_allclose(
            c.energy(pair, r), numpy.append(u - u[-1], 0.0), rtol=self.rtol, atol=1e-12
        )
        numpy.testing.assert_allclose(
            c.force(pair, r), numpy.append(-du_dr, 0.0), rtol=self.rtol
        )
        numpy.testing.assert_allclose(
            c.derivative(pair, a_1, r),
            numpy.append(du_da_1 - du_da_1[-1], 0.0),
            rtol=self.rtol,
            atol=1e-12,
        )

    def test_json(self):
        c = relentless.model.potential.Colloid(types=("1",), name="colloid")
        c.coeff["1", "1"].update(
            A=100.0, a_1=3.0, a_2=2.0, sigma=relentless.model.IndependentVariable(1.5)
        )
        data = c.to_json()

        c2 = relentless.model.potential.Colloid.from_json(data)
        self.assertEqual(c2.coeff["1", "1"]["A"], 100.0)
        self.assertEqual(c2.coeff["1", "1"]["a_1"], 3.0)
        self.assertEqual(c2.coeff["1", "1"]["a_2"], 2.0)
        self.assertEqual(c2.coeff["1", "1"]["sigma"], 1.5)


class test_Depletion(unittest.TestCase):
    """Unit tests for relentless.model.potential.Depletion"""

    def test_init(self):
        """Test creation from data"""
        dp = relentless.model.potential.Depletion(types=("1", "2"))
        coeff = relentless.model.potential.PairParameters(
            types=("1", "2"),
            params=("P", "sigma_i", "sigma_j", "sigma_d", "rmin", "rmax", "shift"),
        )
        self.assertCountEqual(dp.coeff.types, coeff.types)
        self.assertCountEqual(dp.coeff.params, coeff.params)

    def test_cutoff_init(self):
        """Test creation of Depletion.Cutoff from data"""
        # create object dependent on scalars
        w = relentless.model.potential.Depletion.Cutoff(
            sigma_i=1.0, sigma_j=2.0, sigma_d=0.25
        )
        self.assertCountEqual(w.params, ("sigma_i", "sigma_j", "sigma_d"))

    def test_cutoff_value(self):
        w = relentless.model.potential.Depletion.Cutoff(
            sigma_i=1.0, sigma_j=2.0, sigma_d=0.25
        )
        self.assertAlmostEqual(w.compute(sigma_i=1.0, sigma_j=2.0, sigma_d=0.25), 1.75)

    def test_cutoff_derivative(self):
        """Test Depletion.Cutoff._derivative method"""
        w = relentless.model.potential.Depletion.Cutoff(
            sigma_i=1.0, sigma_j=2.0, sigma_d=0.25
        )

        # calculate w.r.t. sigma_i
        dw = w.compute_derivative("sigma_i", sigma_i=1.0, sigma_j=2.0, sigma_d=0.25)
        self.assertEqual(dw, 0.5)

        # calculate w.r.t. sigma_j
        dw = w.compute_derivative("sigma_j", sigma_i=1.0, sigma_j=2.0, sigma_d=0.25)
        self.assertEqual(dw, 0.5)

        # calculate w.r.t. sigma_d
        dw = w.compute_derivative("sigma_d", sigma_i=1.0, sigma_j=2.0, sigma_d=0.25)
        self.assertEqual(dw, 1.0)

        # invalid parameter calculation
        with self.assertRaises(ValueError):
            dw = w.compute_derivative("sigma", sigma_i=1.0, sigma_j=2.0, sigma_d=0.25)

    def test_energy(self):
        """Test _energy and energy methods"""
        dp = relentless.model.potential.Depletion(types=("1",))

        # test scalar r
        r_input = 3
        u_actual = -4.6786414
        u = dp._energy(r=r_input, P=1, sigma_i=1.5, sigma_j=2, sigma_d=2.5)
        self.assertAlmostEqual(u, u_actual)

        # test array r
        r_input = numpy.array([1.75, 4.25])
        u_actual = numpy.array([-16.59621119, 0])
        u = dp._energy(r=r_input, P=1, sigma_i=1.5, sigma_j=2, sigma_d=2.5)
        numpy.testing.assert_allclose(u, u_actual)

        # test negative sigma
        with self.assertRaises(ValueError):
            u = dp._energy(r=r_input, P=1, sigma_i=-1, sigma_j=1, sigma_d=1)
        with self.assertRaises(ValueError):
            u = dp._energy(r=r_input, P=1, sigma_i=1, sigma_j=-1, sigma_d=1)
        with self.assertRaises(ValueError):
            u = dp._energy(r=r_input, P=1, sigma_i=1, sigma_j=1, sigma_d=-1)

        # test energy outside of low/high bounds
        dp.coeff["1", "1"].update(P=1, sigma_i=1.5, sigma_j=2, sigma_d=2.5)
        r_input = numpy.array([1, 5])
        u_actual = numpy.array([-25.7514468, 0])
        u = dp.energy(pair=("1", "1"), r=r_input)
        numpy.testing.assert_allclose(u, u_actual)
        self.assertAlmostEqual(dp.coeff["1", "1"]["rmax"].value, 4.25)

    def test_force(self):
        """Test _force and force methods"""
        dp = relentless.model.potential.Depletion(types=("1",))

        # test scalar r
        r_input = 3
        f_actual = -7.0682426
        f = dp._force(r=r_input, P=1, sigma_i=1.5, sigma_j=2, sigma_d=2.5)
        self.assertAlmostEqual(f, f_actual)

        # test array r
        r_input = numpy.array([1.75, 4.25])
        f_actual = numpy.array([-11.54054444, 0])
        f = dp._force(r=r_input, P=1, sigma_i=1.5, sigma_j=2, sigma_d=2.5)
        numpy.testing.assert_allclose(f, f_actual)

        # test negative sigma
        with self.assertRaises(ValueError):
            f = dp._force(r=r_input, P=1, sigma_i=-1, sigma_j=1, sigma_d=1)
        with self.assertRaises(ValueError):
            f = dp._force(r=r_input, P=1, sigma_i=1, sigma_j=-1, sigma_d=1)
        with self.assertRaises(ValueError):
            f = dp._force(r=r_input, P=1, sigma_i=1, sigma_j=1, sigma_d=-1)

        # test force outside of low/high bounds
        dp.coeff["1", "1"].update(P=1, sigma_i=1.5, sigma_j=2, sigma_d=2.5)
        r_input = numpy.array([1, 5])
        f_actual = numpy.array([-12.5633027, 0])
        f = dp.force(pair=("1", "1"), r=r_input)
        numpy.testing.assert_allclose(f, f_actual)
        self.assertAlmostEqual(dp.coeff["1", "1"]["rmax"].value, 4.25)

    def test_derivative(self):
        """Test _derivative and derivative methods"""
        dp = relentless.model.potential.Depletion(types=("1",))

        # w.r.t. P
        # test scalar r
        r_input = 3
        d_actual = -4.6786414
        d = dp._derivative(
            param="P", r=r_input, P=1, sigma_i=1.5, sigma_j=2, sigma_d=2.5
        )
        self.assertAlmostEqual(d, d_actual)

        # test array r
        r_input = numpy.array([1.75, 4.25])
        d_actual = numpy.array([-16.59621119, 0])
        d = dp._derivative(
            param="P", r=r_input, P=1, sigma_i=1.5, sigma_j=2, sigma_d=2.5
        )
        numpy.testing.assert_allclose(d, d_actual)

        # w.r.t. sigma_i
        # test scalar r
        r_input = 3
        d_actual = -4.25424005
        d = dp._derivative(
            param="sigma_i", r=r_input, P=1, sigma_i=1.5, sigma_j=2, sigma_d=2.5
        )
        self.assertAlmostEqual(d, d_actual)

        # test array r
        r_input = numpy.array([1.75, 4.25])
        d_actual = numpy.array([-8.975979, 0])
        d = dp._derivative(
            param="sigma_i", r=r_input, P=1, sigma_i=1.5, sigma_j=2, sigma_d=2.5
        )
        numpy.testing.assert_allclose(d, d_actual)

        # w.r.t. sigma_j
        # test scalar r
        r_input = 3
        d_actual = -4.04970928
        d = dp._derivative(
            param="sigma_j", r=r_input, P=1, sigma_i=1.5, sigma_j=2, sigma_d=2.5
        )
        self.assertAlmostEqual(d, d_actual)

        # test array r
        r_input = numpy.array([1.75, 4.25])
        d_actual = numpy.array([-7.573482, 0])
        d = dp._derivative(
            param="sigma_j", r=r_input, P=1, sigma_i=1.5, sigma_j=2, sigma_d=2.5
        )
        numpy.testing.assert_allclose(d, d_actual)

        # w.r.t. sigma_d
        # test scalar r
        r_input = 3
        d_actual = -8.30394933
        d = dp._derivative(
            param="sigma_d", r=r_input, P=1, sigma_i=1.5, sigma_j=2, sigma_d=2.5
        )
        self.assertAlmostEqual(d, d_actual)

        # test array r
        r_input = numpy.array([1.75, 4.25])
        d_actual = numpy.array([-16.549461, 0])
        d = dp._derivative(
            param="sigma_d", r=r_input, P=1, sigma_i=1.5, sigma_j=2, sigma_d=2.5
        )
        numpy.testing.assert_allclose(d, d_actual)

        # test negative sigma
        with self.assertRaises(ValueError):
            d = dp._derivative(
                param="P", r=r_input, P=1, sigma_i=-1, sigma_j=1, sigma_d=1
            )
        with self.assertRaises(ValueError):
            d = dp._derivative(
                param="P", r=r_input, P=1, sigma_i=1, sigma_j=-1, sigma_d=1
            )
        with self.assertRaises(ValueError):
            d = dp._derivative(
                param="P", r=r_input, P=1, sigma_i=1, sigma_j=1, sigma_d=-1
            )

        # test invalid param
        with self.assertRaises(ValueError):
            d = dp._derivative(
                param="sigmaj", r=r_input, P=1, sigma_i=1, sigma_j=1, sigma_d=1
            )

        # test derivative outside of low/high bounds
        P_var = relentless.model.IndependentVariable(value=1.0)
        dp.coeff["1", "1"].update(P=P_var, sigma_i=1.5, sigma_j=2, sigma_d=2.5)
        r_input = numpy.array([1, 5])
        d_actual = numpy.array([-25.7514468, 0])
        d = dp.derivative(pair=("1", "1"), var=P_var, r=r_input)
        numpy.testing.assert_allclose(d, d_actual)
        self.assertAlmostEqual(dp.coeff["1", "1"]["rmax"].value, 4.25)

    def test_json(self):
        d = relentless.model.potential.Depletion(types=("1",), name="depletion")
        d.coeff["1", "1"].update(
            P=1,
            sigma_i=1.5,
            sigma_j=2,
            sigma_d=relentless.model.IndependentVariable(2.5),
        )
        data = d.to_json()

        d2 = relentless.model.potential.Depletion.from_json(data)
        self.assertEqual(d2.coeff["1", "1"]["P"], 1.0)
        self.assertEqual(d2.coeff["1", "1"]["sigma_i"], 1.5)
        self.assertEqual(d2.coeff["1", "1"]["sigma_j"], 2)
        self.assertEqual(d2.coeff["1", "1"]["sigma_d"], 2.5)


if __name__ == "__main__":
    unittest.main()
