"""Regression tests for dense mixed-precision depth supervision."""

import unittest

import torch

from .losses import WAMLoss
from .config import WAMConfig
from .modules.spatial_heads import DepthHead


class DepthNumericsTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)

    def _check_head_autocast(self, device, dtype):
        head = DepthHead(WAMConfig(
            hidden_dim=16, num_heads=4, depth_fpn_dim=8,
            depth_query_hw=(2, 3), depth_output_hw=(4, 6),
            depth_feature_blocks=(3, 7), bev_feature_blocks=(3, 7),
        )).to(device)
        # This finite output cannot be represented by FP16. The readout must
        # compute in FP32 rather than just cast an already-overflowed result.
        with torch.no_grad():
            head.output[-1].weight.fill_(0.01)
            head.output[-1].bias.fill_(70000.)
        tokens = torch.randn(1, 4, 16, device=device, requires_grad=True)
        features = tuple(torch.randn(1, 16, 2, 3, device=device, requires_grad=True)
                         for _ in range(2))
        fpn_dtypes = []
        hook = head.feature_conv.register_forward_hook(
            lambda module, args, result: fpn_dtypes.append(result.dtype))
        try:
            with torch.autocast(device, dtype=dtype):
                depth = head(tokens, depth_features=features)
                loss = WAMLoss().depth(depth, torch.ones_like(depth))
            self.assertEqual(fpn_dtypes, [dtype])
            self.assertEqual(depth.dtype, torch.float32)
            self.assertTrue(torch.isfinite(depth).all())
            self.assertTrue((depth > torch.finfo(torch.float16).max).all())
            self.assertTrue(torch.isfinite(loss))
            # Match AMP's scaled backward so this deliberately huge depth
            # does not underflow tiny feature gradients in the FP16 test.
            (loss * 1024).backward()
            for value in (tokens, *features, head.output[-1].weight):
                self.assertIsNotNone(value.grad)
                self.assertTrue(torch.isfinite(value.grad).all())
                self.assertGreater(value.grad.abs().sum().item(), 0)
        finally:
            hook.remove()

    def test_depth_readout_fp32_inside_cpu_autocast(self):
        self._check_head_autocast('cpu', torch.bfloat16)

    @unittest.skipUnless(torch.cuda.is_available(), 'CUDA required for FP16 autocast')
    def test_depth_readout_fp32_inside_cuda_autocast(self):
        self._check_head_autocast('cuda', torch.float16)

    def test_dense_half_precision_matches_float_reference(self):
        torch.set_num_threads(2)
        for dtype in (torch.float16, torch.bfloat16):
            with self.subTest(dtype=dtype):
                prediction = torch.full((1, 2, 1, 256, 512), 2., dtype=dtype)
                prediction[..., ::2] = 4.
                prediction.requires_grad_()
                target = torch.ones_like(prediction)
                reference = prediction.detach().float().requires_grad_()
                loss = WAMLoss().depth(prediction, target)
                expected = WAMLoss().depth(reference, target.float())
                self.assertEqual(loss.dtype, torch.float32)
                torch.testing.assert_close(loss, expected)
                loss.backward()
                expected.backward()
                self.assertTrue(torch.isfinite(prediction.grad).all())
                torch.testing.assert_close(prediction.grad, reference.grad.to(dtype))

    def test_invalid_pixels_are_masked_before_logarithm(self):
        prediction = torch.tensor([[[[2., float('nan'), float('inf')]]]],
                                  requires_grad=True)
        target = torch.tensor([[[[1., float('nan'), 0.]]]])
        loss = WAMLoss().depth(prediction, target)
        self.assertTrue(torch.isfinite(loss))
        loss.backward()
        self.assertTrue(torch.isfinite(prediction.grad).all())
        torch.testing.assert_close(prediction.grad[..., 1:], torch.zeros(1, 1, 1, 2))

    def test_nonfinite_valid_prediction_is_not_hidden(self):
        prediction = torch.tensor([[[[float('nan')]]]])
        self.assertFalse(torch.isfinite(WAMLoss().depth(prediction, torch.ones_like(prediction))))


if __name__ == '__main__':
    unittest.main()
