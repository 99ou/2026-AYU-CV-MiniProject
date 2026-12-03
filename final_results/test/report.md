# Segmentation evaluation

Split: test; n=300; ordinary per-image IoU/Dice; population standard deviation.

| Method | IoU mean ± std | Dice mean ± std | Failures | CPU ms | GPU ms | Total params | Trainable params |
|---|---|---|---|---|---|---|---|
| classical | 0.6768 ± 0.2534 | 0.7714 ± 0.2414 | 104/300 | 2.7216984444444443 | Not measured |  |  |
| unet | 0.8256 ± 0.1513 | 0.8949 ± 0.1164 | 34/300 | 88.01348266666666 | Not measured | 24436369 | 24436369 |
| deeplabv3plus | 0.8244 ± 0.1632 | 0.8918 ± 0.1360 | 33/300 | 78.83634722222223 | Not measured | 22437457 | 22437457 |

Cases selected by classical: highest 3 successes and lowest 3 failures (IoU < 0.65).
Failure tags are human annotations of observed conditions, not proven causal explanations.
