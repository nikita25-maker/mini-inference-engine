import importlib.util
import unittest


@unittest.skipUnless(importlib.util.find_spec("torch"), "PyTorch optional dependency is absent")
class GPUOptionalTests(unittest.TestCase):
    def test_eager_rms_norm_matches_direct_formula(self):
        import torch

        from mini_inference.gpu_kernels import rms_norm_pytorch, validate_rms_norm

        x = torch.tensor([[1.0, 2.0, 3.0, 4.0]])
        weight = torch.ones(4)
        expected = x * torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + 1e-6)
        self.assertTrue(torch.allclose(rms_norm_pytorch(x, weight), expected))
        self.assertLess(validate_rms_norm(rows=2, width=8, dtype_name="float32")["eager_max_abs_error"], 1e-6)


if __name__ == "__main__":
    unittest.main()
