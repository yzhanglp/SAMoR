"""Coordinate, hierarchy and CLI checks for inference data preparation."""
import json
from pathlib import Path
import tempfile
import unittest
import numpy as np
from samor.data.prepare import axis_matrix, prepare, prepare_file


class PrepareTests(unittest.TestCase):
    def setUp(self):
        self.rest = np.array([[0, 0, 1], [0, 0, 0], [.5, 0, 1.5]])
        self.parents = [-1, 0, 0]
        self.names = ['Hips', 'Foot', 'Head']

    def test_axis_rotation_is_proper(self):
        R = axis_matrix('Y', 'Z')
        np.testing.assert_equal(R, [[-1, 0, 0], [0, 0, 1], [0, 1, 0]])
        self.assertAlmostEqual(np.linalg.det(R), 1)
        with self.assertRaises(ValueError):
            axis_matrix('Y', '-Y')

    def test_reorders_joints_and_matches_coordinate_conventions(self):
        # A moving root must be removed in all three axes, before clip grounding.
        world = np.stack([self.rest + [i * .1, 0, .2 * np.sin(i)] for i in range(20)])
        scrambled = [2, 0, 1]
        result = prepare(self.rest[scrambled], [1, -1, 1], ['Head', 'Hips', 'Foot'], world[:, scrambled])
        self.assertEqual(result['rest']['parents'], [-1, 0, 0])
        self.assertEqual(result['metadata']['joint_order'], [1, 0, 2])
        self.assertEqual(result['rest']['joint_names'], ['Hips', 'Head', 'Foot'])
        scale = .94 / np.linalg.norm(self.rest - self.rest[0], axis=1).max()
        expected = (world - (world[:, :1] - world[:1, :1])) * scale
        expected[..., :2] -= expected[0, 0, :2]
        expected[..., 2] -= expected[..., 2].min()
        np.testing.assert_allclose(result['motion']['positions'], expected[:, [0, 2, 1]], atol=1e-7)
        self.assertAlmostEqual(np.linalg.norm(result['rest']['joints'], axis=1).max(), .94)

    def test_resamples_in_seconds(self):
        world = np.repeat(self.rest[None], 61, axis=0)
        world[:, 2, 0] += np.arange(61) / 60
        result = prepare(self.rest, self.parents, self.names, world, fps=60, anchor_frame=10)
        self.assertEqual(result['motion']['positions'].shape[0], 31)
        np.testing.assert_allclose(result['firstframe']['joints'], result['motion']['positions'][10], atol=1e-7)
        displacement = result['motion']['positions'][-1, 2, 0] - result['motion']['positions'][0, 2, 0]
        self.assertAlmostEqual(float(displacement), result['metadata']['scale'], places=6)

    def test_rejects_bad_hierarchy_and_coordinates(self):
        for parents in ([1, 0, -1], [-1, -1, 0], [-1, 3, 0], [-1, .5, 0]):
            with self.assertRaises(ValueError):
                prepare(self.rest, parents, self.names)
        with self.assertRaises(ValueError):
            prepare(self.rest * np.nan, self.parents, self.names)
        with self.assertRaises(ValueError):
            prepare(np.zeros_like(self.rest), self.parents, self.names)
        with self.assertRaises(ValueError):
            prepare(self.rest, self.parents, self.names, self.rest[None], fps=0)

    def test_files_are_portable_and_not_overwritten(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            source = root/'source.npz'
            np.savez(source, rest_joints=self.rest, parents=self.parents, joint_names=self.names,
                     positions=np.repeat(self.rest[None], 20, axis=0), fps=30)
            prepare_file(source, root/'prepared')
            rig = json.loads((root/'prepared/rest.json').read_text())
            self.assertEqual(set(rig), {'joints', 'parents', 'joint_names'})
            with np.load(root/'prepared/motion.npz', allow_pickle=False) as motion:
                self.assertEqual(motion['positions'].shape, (20, 3, 3))
            with self.assertRaises(FileExistsError):
                prepare_file(source, root/'prepared')


if __name__ == '__main__':
    unittest.main()
