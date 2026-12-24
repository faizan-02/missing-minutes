| | Rank-1 | mAP | mAP, heads blurred | Photos/s, end to end | p95 latency | Size | Speed-up |
|---|---|---|---|---|---|---|---|
| Before: OSNet x1.0, ONNX Runtime, FP32 | 94.2 | 83.6 | 75.8 | 39.9 | 27.6 ms | 9.4 MB | 1.0x |
| After: OSNet x0.25, ONNX Runtime, FP32 | 91.5 | 77.4 | 69.1 | 240.9 | 5.5 ms | 1.5 MB | 6.0x |

Measured on a laptop (AMD Ryzen 5 7430U with Radeon Graphics), 1 thread, 1 photo at a time. It is not the real camera computer. Accuracy: Market-1501 test set, cosine similarity.

With 6 threads: 69.1 before and 233.3 photos/s after, a speed-up of only 3.4x.

The same OSNet x1.0 in PyTorch, 1 thread: 24.3 photos/s, against 45.8 in ONNX Runtime in the same run. This gain is not counted in the speed-up.
