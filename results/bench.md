| variant | device | size MB | val mIoU | test mIoU | b1 p50 ms | b1 p95 ms | b8 p50 ms | b8 p95 ms | b8 ms / image |
|---|---|---|---|---|---|---|---|---|---|
| PyTorch fp32 | CPU | 14.9 | 0.8034 | 0.8144 | 83.2 | 95.5 | 520.3 | 531.4 | 65.0 |
| PyTorch fp32 | MPS | 14.9 | 0.8034 | 0.8144 | 6.8 | 10.1 | 38.2 | 40.0 | 4.8 |
| PyTorch fp16 | MPS | 7.5 | 0.8033 | 0.8143 | 6.2 | 9.4 | 34.7 | 36.3 | 4.3 |
| ONNX fp32 | CPU (4 threads) | 16.4 | 0.8034 | 0.8144 | 11.6 | 14.2 | 127.1 | 135.7 | 15.9 |
| ONNX int8 dynamic | CPU (4 threads) | 5.1 | 0.8031 | 0.8141 | 16.3 | 17.7 | 134.6 | 148.3 | 16.8 |
| ONNX int8 static | CPU (4 threads) | 4.2 | 0.7995 | 0.8093 | 12.2 | 13.5 | 94.1 | 99.2 | 11.8 |
