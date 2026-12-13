# f1 on test, mean ± std over seeds (n seeds)

| run | global | africa | north_america | canada |
|---|---|---|---|---|
| baselines/climatology/climatology | 0.668 | 0.822 | 0.497 | 0.074 |
| baselines/persistence/persistence | 0.678 | 0.811 | 0.478 | 0.263 |
| baselines/pixel_lgbm/pixel_lgbm | 0.537 | 0.703 | 0.308 | 0.053 |
| spatial/africa_only/unet | 0.431 ± 0.014 (3) | 0.826 ± 0.004 (3) | 0.124 ± 0.014 (3) | 0.035 ± 0.013 (3) |
| spatial/all/unet | 0.641 ± 0.002 (3) | 0.800 ± 0.001 (3) | 0.437 ± 0.009 (3) | 0.064 ± 0.020 (3) |
| spatial/finetune_na/unet | 0.619 ± 0.003 (3) | 0.769 ± 0.006 (3) | 0.481 ± 0.002 (3) | 0.181 ± 0.005 (3) |
| spatial/na_only/unet | 0.318 ± 0.005 (3) | 0.384 ± 0.017 (3) | 0.423 ± 0.011 (3) | 0.205 ± 0.007 (3) |
| spatial/no_africa/unet | 0.544 ± 0.008 (3) | 0.502 ± 0.020 (3) | 0.460 ± 0.003 (3) | 0.176 ± 0.002 (3) |
| spatial/random_removal/unet | 0.621 ± 0.003 (3) | 0.784 ± 0.013 (3) | 0.435 ± 0.030 (3) | 0.087 ± 0.009 (3) |
| spatial/region_balanced/unet | 0.643 ± 0.000 (3) | 0.804 ± 0.001 (3) | 0.435 ± 0.003 (3) | 0.048 ± 0.036 (3) |
| temporal/all_years/unet | 0.641 ± 0.002 (3) | 0.800 ± 0.001 (3) | 0.437 ± 0.009 (3) | 0.064 ± 0.020 (3) |
| temporal/most_recent_k/unet | 0.643 ± 0.001 (3) | 0.800 ± 0.001 (3) | 0.467 ± 0.001 (3) | 0.129 ± 0.020 (3) |
| temporal/random_k/unet | 0.629 ± 0.006 (3) | 0.794 ± 0.001 (3) | 0.438 ± 0.012 (3) | 0.117 ± 0.027 (3) |
| temporal/similarity_k/unet | 0.638 ± 0.001 (3) | 0.795 ± 0.002 (3) | 0.435 ± 0.004 (3) | 0.091 ± 0.001 (3) |
| temporal/similarity_k_2018/unet | 0.634 ± 0.002 (3) | 0.791 ± 0.001 (3) | 0.438 ± 0.005 (3) | 0.080 ± 0.021 (3) |
| temporal/single_year/unet | 0.618 ± 0.001 (3) | 0.786 ± 0.002 (3) | 0.426 ± 0.002 (3) | 0.095 ± 0.012 (3) |
| tuning/bce_dice/unet | 0.604 | 0.775 | 0.382 | 0.016 |
| tuning/bce_dice_pw3/unet | 0.607 | 0.772 | 0.398 | 0.014 |
| tuning/bce_pw3/unet | 0.599 | 0.765 | 0.380 | 0.000 |
| tuning/focal/unet | 0.600 | 0.770 | 0.358 | 0.004 |
| tuning/focal_dice/unet | 0.592 | 0.765 | 0.373 | 0.012 |
