# Segmentation evaluation

Split: val; n=300; ordinary per-image IoU/Dice; population standard deviation.

| Method | IoU mean ± std | Dice mean ± std | Failures | CPU ms | GPU ms | Total params | Trainable params |
|---|---|---|---|---|---|---|---|
| classical | 0.6744 ± 0.2781 | 0.7621 ± 0.2661 | 104/300 | 2.851320777777778 | Not measured |  |  |
| unet | 0.8184 ± 0.1602 | 0.8889 ± 0.1302 | 34/300 | 81.37572555555555 | Not measured | 24436369 | 24436369 |
| deeplabv3plus | 0.8176 ± 0.1648 | 0.8878 ± 0.1325 | 36/300 | 81.09591322222222 | Not measured | 22437457 | 22437457 |

Cases selected by classical: highest 3 successes and lowest 3 failures (IoU < 0.65).
Failure tags are human annotations of observed conditions, not proven causal explanations.
