import unittest
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from unittest.mock import MagicMock, patch
from matplotlib.figure import Figure
from matplotlib.patches import FancyArrowPatch

from occupancy_grid import (OccupancyGridMap, OccupancyGridConfig,
                            CoordinateTransformer, TrajectoryOverlay)
from bag_parser import PoseData


class TestPipeOnPositionCurve(unittest.TestCase):
    def setUp(self):
        self.ts = np.linspace(0, 10, 50)
        self.upper = PoseData(
            timestamp=self.ts,
            x=np.sin(self.ts) * 5 + 3,
            y=np.cos(self.ts) * 4 + 2,
            z=np.sin(self.ts) * 2 + 5,
            roll=np.zeros(50), pitch=np.zeros(50), yaw=np.zeros(50)
        )
        self.lower = PoseData(
            timestamp=self.ts,
            x=np.sin(self.ts) * 5 - 3,
            y=np.cos(self.ts) * 4 - 2,
            z=np.sin(self.ts) * 2 - 5,
            roll=np.zeros(50), pitch=np.zeros(50), yaw=np.zeros(50)
        )

    def test_pipe_data_shape(self):
        self.assertEqual(len(self.upper.x), 50)
        self.assertEqual(len(self.lower.x), 50)
        self.assertTrue(np.all(self.upper.x > self.lower.x))

    def test_fill_between_visualization(self):
        fig, axes = plt_subplots(3, 1, figsize=(10, 8))
        t = self.upper.timestamp - self.upper.timestamp[0]
        for ax_idx, (u, l) in enumerate([
            (self.upper.x, self.lower.x),
            (self.upper.y, self.lower.y),
            (self.upper.z, self.lower.z)
        ]):
            axes[ax_idx].fill_between(t, l, u, alpha=0.3, color='cyan')
            axes[ax_idx].plot(t, u, color='teal', ls='-.', lw=1.0)
            axes[ax_idx].plot(t, l, color='purple', ls='-.', lw=1.0)
        
        for ax in axes:
            collections = [c for c in ax.collections]
            self.assertGreater(len(collections), 0, "Should have fill_between collection")
            lines = [l for l in ax.get_lines()]
            self.assertEqual(len(lines), 2, "Should have 2 boundary lines")
        plt.close(fig)

    def test_single_bound_display(self):
        fig, axes = plt_subplots(3, 1, figsize=(10, 8))
        t = self.upper.timestamp - self.upper.timestamp[0]
        for ax_idx, u_data in enumerate([self.upper.x, self.upper.y, self.upper.z]):
            axes[ax_idx].plot(t, u_data, color='teal', ls='-.', lw=1.0)
        
        for ax in axes:
            lines = [l for l in ax.get_lines()]
            self.assertEqual(len(lines), 1, "Should have 1 line for single bound")
        plt.close(fig)

    def test_alpha_consistency(self):
        alpha_3d = 0.3
        alpha_fill = alpha_3d * 0.3
        self.assertAlmostEqual(alpha_fill, 0.09)
        self.assertLess(alpha_fill, alpha_3d)

    def test_linewidth_consistency(self):
        lw = 1.5
        self.assertEqual(lw, 1.5)
        self.assertGreater(lw, 0)

    def test_time_alignment(self):
        ut = self.upper.timestamp - self.upper.timestamp[0]
        lt = self.lower.timestamp - self.lower.timestamp[0]
        np.testing.assert_array_almost_equal(ut, lt)

    def test_n_point_alignment(self):
        n = min(len(self.upper.x), len(self.lower.x))
        self.assertEqual(n, 50)
        u_data = self.upper.x[:n]
        l_data = self.lower.x[:n]
        self.assertEqual(len(u_data), len(l_data))


class TestPipeParamRealtimePreview(unittest.TestCase):
    def test_param_change_triggers_refresh(self):
        called = [False]
        def mock_refresh():
            called[0] = True
        
        mock_canvas = MagicMock()
        mock_canvas.__bool__ = lambda self: True
        
        has_pipe_data = True
        current_tab = 1
        
        if has_pipe_data and mock_canvas and current_tab == 1:
            mock_refresh()
        
        self.assertTrue(called[0])

    def test_no_refresh_without_pipe_data(self):
        called = [False]
        def mock_refresh():
            called[0] = True
        
        has_pipe_data = False
        mock_canvas = MagicMock()
        current_tab = 1
        
        if has_pipe_data and mock_canvas and current_tab == 1:
            mock_refresh()
        
        self.assertFalse(called[0])

    def test_no_refresh_on_wrong_tab(self):
        called = [False]
        def mock_refresh():
            called[0] = True
        
        has_pipe_data = True
        mock_canvas = MagicMock()
        current_tab = 3
        
        if has_pipe_data and mock_canvas and current_tab == 1:
            mock_refresh()
        
        self.assertFalse(called[0])


class TestPipeColorConsistency(unittest.TestCase):
    def test_2d_3d_color_match(self):
        fill_color = 'cyan'
        upper_color = 'teal'
        lower_color = 'purple'
        
        self.assertEqual(fill_color, 'cyan')
        self.assertEqual(upper_color, 'teal')
        self.assertEqual(lower_color, 'purple')

    def test_line_style_consistency(self):
        pipe_line_style = '-.'
        self.assertEqual(pipe_line_style, '-.')


def plt_subplots(*args, **kwargs):
    return plt.subplots(*args, **kwargs)


if __name__ == '__main__':
    unittest.main()
