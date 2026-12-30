"""Dependency-light regression checks for the vector GAE input contract.

Load the exact NumPy module directly so no torch, gym or MuJoCo is required.
These are deterministic algorithm fixtures, not a locomotion experiment.
"""
import importlib.util
from pathlib import Path
import unittest

import numpy as np

MODULE = Path(__file__).resolve().parents[1] / "sim2real_rl" / "algo" / "vector_gae.py"
spec = importlib.util.spec_from_file_location("vector_gae_isolated", MODULE)
vector_gae = importlib.util.module_from_spec(spec)
spec.loader.exec_module(vector_gae)
compute = vector_gae.compute_vector_gae


class TestVectorGaeInputContract(unittest.TestCase):
    def setUp(self):
        self.rewards = np.array([[1., 2.], [3., 4.]], dtype=np.float32)
        self.values = np.array([[2., 3.], [4., 5.]], dtype=np.float32)
        self.dones = np.array([[True, False], [False, False]])
        self.next_value = np.array([4., 9.], dtype=np.float32)

    def test_reject_worker_broadcasting(self):
        with self.assertRaisesRegex(ValueError, "dones shape"):
            compute(self.rewards, self.values, self.dones[:, :1], self.next_value)

    def test_reject_values_broadcasting(self):
        with self.assertRaisesRegex(ValueError, "values shape"):
            compute(self.rewards, self.values[:, :1], self.dones, self.next_value)

    def test_reject_shared_bootstrap_value(self):
        with self.assertRaisesRegex(ValueError, "next_value"):
            compute(self.rewards, self.values, self.dones, self.next_value[:1])

    def test_reject_termination_outside_boundary(self):
        terms = np.array([[False, True], [False, False]])
        with self.assertRaisesRegex(ValueError, "episode boundary"):
            compute(self.rewards, self.values, self.dones, self.next_value,
                    terminations=terms, truncation_values=np.zeros_like(self.values))

    def test_reject_nonbinary_mask(self):
        mask = self.dones.astype(int)
        mask[0, 0] = 2
        with self.assertRaisesRegex(ValueError, "boolean or 0/1"):
            compute(self.rewards, self.values, mask, self.next_value)

    def test_reject_bad_truncation_shape_and_nan(self):
        terms = np.zeros_like(self.dones)
        with self.assertRaisesRegex(ValueError, "truncation_values shape"):
            compute(self.rewards, self.values, self.dones, self.next_value,
                    terminations=terms, truncation_values=np.zeros((2, 1)))
        bad = np.zeros_like(self.values)
        bad[0, 0] = np.nan
        with self.assertRaisesRegex(ValueError, "finite"):
            compute(self.rewards, self.values, self.dones, self.next_value,
                    terminations=terms, truncation_values=bad)

    def test_binary_integer_mask_equals_boolean(self):
        a, r = compute(self.rewards, self.values, self.dones, self.next_value)
        a2, r2 = compute(self.rewards, self.values, self.dones.astype(int), self.next_value)
        np.testing.assert_array_equal(a, a2)
        np.testing.assert_array_equal(r, r2)

    def test_seeded_scalar_reference(self):
        rng = np.random.default_rng(284)
        gamma, lam = 0.9, 0.8
        for _ in range(32):
            rewards = rng.normal(size=(7, 3)).astype(np.float32)
            values = rng.normal(size=(7, 3)).astype(np.float32)
            boundaries = rng.random((7, 3)) < 0.35
            terminals = boundaries & (rng.random((7, 3)) < 0.5)
            finals = rng.normal(size=(7, 3)).astype(np.float32)
            future = rng.normal(size=3).astype(np.float32)
            observed, returns = compute(rewards, values, boundaries, future,
                                        gamma=gamma, lam=lam, terminations=terminals,
                                        truncation_values=finals)
            expected = np.zeros_like(rewards)
            for w in range(3):
                trace = 0.
                for t in range(6, -1, -1):
                    if terminals[t,w]:
                        bootstrap = 0.
                    elif boundaries[t,w]:
                        bootstrap = float(finals[t,w])
                    else:
                        bootstrap = float(future[w] if t == 6 else values[t+1,w])
                    delta = float(rewards[t,w]) + gamma*bootstrap - float(values[t,w])
                    trace = delta if boundaries[t,w] else delta + gamma*lam*trace
                    expected[t,w] = trace
            np.testing.assert_allclose(observed, expected, rtol=1e-5, atol=1e-6)
            np.testing.assert_allclose(returns, expected + values, rtol=1e-5, atol=1e-6)


if __name__ == "__main__":
    unittest.main()
