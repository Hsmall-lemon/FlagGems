import pytest
import torch

import flag_gems

from . import base


class FFTBenchmark(base.Benchmark):
    def set_shapes(self, shape_file_path=None):
        cases = {
            "fft_fft": [((32, 256), None), ((4096, 16, 256), None)],
            "fft_ifft": [
                ((1, 51, 2, 6), 512),
                ((1, 813, 3, 102), 512),
                ((1, 1625, 6, 203), 512),
                ((1, 4096, 16, 512), 512),
            ],
            "fft_irfft": [
                ((32, 121), 240),
                ((1, 384, 240, 121), 240),
                ((1, 384, 240, 240), 240),
            ],
        }
        self.shapes = cases[self.op_name]

    def get_input_iter(self, dtype):
        for shape, length in self.shapes:
            yield torch.randn(shape, dtype=dtype, device=self.device), {"n": length}


@pytest.mark.fft_fft
def test_fft_fft_perf():
    bench = FFTBenchmark(
        op_name="fft_fft", torch_op=torch.fft.fft, dtypes=[torch.float32]
    )
    bench.set_gems(flag_gems.fft_fft)
    bench.run()


@pytest.mark.fft_ifft
def test_fft_ifft_perf():
    bench = FFTBenchmark(
        op_name="fft_ifft", torch_op=torch.fft.ifft, dtypes=[torch.complex64]
    )
    bench.set_gems(flag_gems.fft_ifft)
    bench.run()


@pytest.mark.fft_irfft
def test_fft_irfft_perf():
    bench = FFTBenchmark(
        op_name="fft_irfft", torch_op=torch.fft.irfft, dtypes=[torch.complex64]
    )
    bench.set_gems(flag_gems.fft_irfft)
    bench.run()
