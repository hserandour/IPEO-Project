# f1 on test, difference of the seed means to spatial/all/unet

| run | global | africa | north_america | canada |
|---|---|---|---|---|
| baselines/climatology/climatology | +0.027 | +0.022 | +0.059 | +0.010 |
| baselines/persistence/persistence | +0.037 | +0.012 | +0.041 | +0.199 |
| baselines/pixel_lgbm/pixel_lgbm | -0.103 | -0.097 | -0.129 | -0.011 |
| spatial/africa_only/unet | -0.210 | +0.026 | -0.313 | -0.029 |
| spatial/finetune_na/unet | -0.022 | -0.030 | +0.044 | +0.117 |
| spatial/na_only/unet | -0.323 | -0.415 | -0.014 | +0.141 |
| spatial/no_africa/unet | -0.097 | -0.298 | +0.023 | +0.112 |
| spatial/random_removal/unet | -0.020 | -0.016 | -0.002 | +0.024 |
| spatial/region_balanced/unet | +0.002 | +0.005 | -0.002 | -0.016 |
| temporal/all_years/unet | +0.000 | +0.000 | +0.000 | +0.000 |
| temporal/most_recent_k/unet | +0.003 | -0.000 | +0.029 | +0.065 |
| temporal/random_k/unet | -0.012 | -0.006 | +0.001 | +0.053 |
| temporal/similarity_k/unet | -0.003 | -0.005 | -0.002 | +0.027 |
| temporal/similarity_k_2018/unet | -0.007 | -0.009 | +0.001 | +0.016 |
| temporal/single_year/unet | -0.023 | -0.014 | -0.011 | +0.031 |
| tuning/bce_dice/unet | -0.037 | -0.025 | -0.055 | -0.048 |
| tuning/bce_dice_pw3/unet | -0.034 | -0.028 | -0.039 | -0.050 |
| tuning/bce_pw3/unet | -0.042 | -0.035 | -0.057 | -0.064 |
| tuning/focal/unet | -0.041 | -0.030 | -0.079 | -0.060 |
| tuning/focal_dice/unet | -0.049 | -0.035 | -0.064 | -0.052 |
