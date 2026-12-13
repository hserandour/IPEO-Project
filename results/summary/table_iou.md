# iou on test, mean ± std over seeds (n seeds)

| run | global | africa | north_america | canada |
|---|---|---|---|---|
| baselines/climatology/climatology | 0.501 | 0.698 | 0.330 | 0.038 |
| baselines/persistence/persistence | 0.513 | 0.683 | 0.314 | 0.152 |
| baselines/pixel_lgbm/pixel_lgbm | 0.367 | 0.542 | 0.182 | 0.027 |
| spatial/africa_only/unet | 0.275 ± 0.011 (3) | 0.704 ± 0.005 (3) | 0.066 ± 0.008 (3) | 0.018 ± 0.007 (3) |
| spatial/all/unet | 0.471 ± 0.002 (3) | 0.667 ± 0.001 (3) | 0.280 ± 0.007 (3) | 0.033 ± 0.011 (3) |
| spatial/finetune_na/unet | 0.448 ± 0.003 (3) | 0.625 ± 0.008 (3) | 0.317 ± 0.002 (3) | 0.100 ± 0.003 (3) |
| spatial/na_only/unet | 0.189 ± 0.003 (3) | 0.238 ± 0.013 (3) | 0.268 ± 0.008 (3) | 0.114 ± 0.004 (3) |
| spatial/no_africa/unet | 0.374 ± 0.007 (3) | 0.335 ± 0.018 (3) | 0.299 ± 0.003 (3) | 0.096 ± 0.001 (3) |
| spatial/random_removal/unet | 0.450 ± 0.003 (3) | 0.645 ± 0.018 (3) | 0.279 ± 0.024 (3) | 0.046 ± 0.005 (3) |
| spatial/region_balanced/unet | 0.474 ± 0.000 (3) | 0.673 ± 0.002 (3) | 0.278 ± 0.002 (3) | 0.025 ± 0.019 (3) |
| temporal/all_years/unet | 0.471 ± 0.002 (3) | 0.667 ± 0.001 (3) | 0.280 ± 0.007 (3) | 0.033 ± 0.011 (3) |
| temporal/most_recent_k/unet | 0.474 ± 0.002 (3) | 0.666 ± 0.002 (3) | 0.304 ± 0.001 (3) | 0.069 ± 0.012 (3) |
| temporal/random_k/unet | 0.459 ± 0.006 (3) | 0.658 ± 0.002 (3) | 0.281 ± 0.010 (3) | 0.062 ± 0.015 (3) |
| temporal/similarity_k/unet | 0.468 ± 0.002 (3) | 0.660 ± 0.002 (3) | 0.278 ± 0.003 (3) | 0.048 ± 0.000 (3) |
| temporal/similarity_k_2018/unet | 0.464 ± 0.002 (3) | 0.655 ± 0.001 (3) | 0.281 ± 0.004 (3) | 0.042 ± 0.012 (3) |
| temporal/single_year/unet | 0.447 ± 0.001 (3) | 0.647 ± 0.003 (3) | 0.271 ± 0.001 (3) | 0.050 ± 0.007 (3) |
| tuning/bce_dice/unet | 0.433 | 0.633 | 0.236 | 0.008 |
| tuning/bce_dice_pw3/unet | 0.436 | 0.629 | 0.248 | 0.007 |
| tuning/bce_pw3/unet | 0.427 | 0.619 | 0.234 | 0.000 |
| tuning/focal/unet | 0.428 | 0.626 | 0.218 | 0.002 |
| tuning/focal_dice/unet | 0.420 | 0.620 | 0.229 | 0.006 |
