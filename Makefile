.PHONY: test benchmark benchmark-prefix gpu distributed

test:
	PYTHONPATH=src python3 -m unittest discover -s tests -v

benchmark:
	PYTHONPATH=src python3 benchmarks/benchmark_engines.py

benchmark-prefix:
	PYTHONPATH=src python3 benchmarks/benchmark_prefix_cache.py

gpu:
	PYTHONPATH=src python3 benchmarks/benchmark_gpu.py

distributed:
	PYTHONPATH=src torchrun --nnodes=1 --nproc-per-node=2 --master-addr=127.0.0.1 --master-port=29671 benchmarks/tensor_parallel_demo.py
