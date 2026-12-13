# auprc on test, difference of the seed means to spatial/all/unet

| run | global | africa | north_america | canada |
|---|---|---|---|---|
| baselines/climatology/climatology | +0.042 | +0.035 | +0.071 | +0.005 |
| baselines/persistence/persistence | +0.003 | -0.005 | -0.025 | +0.130 |
| baselines/pixel_lgbm/pixel_lgbm | -0.124 | -0.083 | -0.217 | -0.039 |
| spatial/africa_only/unet | -0.269 | +0.041 | -0.392 | -0.087 |
| spatial/finetune_na/unet | -0.044 | -0.041 | +0.017 | +0.015 |
| spatial/na_only/unet | -0.443 | -0.555 | +0.060 | +0.037 |
| spatial/no_africa/unet | -0.134 | -0.327 | +0.011 | +0.004 |
| spatial/random_removal/unet | -0.027 | -0.015 | -0.021 | -0.011 |
| spatial/region_balanced/unet | +0.008 | +0.010 | +0.003 | -0.005 |
| temporal/all_years/unet | +0.000 | +0.000 | +0.000 | +0.000 |
| temporal/most_recent_k/unet | -0.001 | +0.005 | +0.000 | +0.007 |
| temporal/random_k/unet | -0.020 | -0.007 | -0.019 | -0.007 |
| temporal/similarity_k/unet | -0.006 | +0.002 | -0.029 | -0.023 |
| temporal/similarity_k_2018/unet | -0.017 | -0.009 | -0.022 | -0.023 |
| temporal/single_year/unet | -0.040 | -0.013 | -0.057 | -0.033 |
| tuning/bce_dice/unet | -0.055 | -0.037 | -0.069 | -0.026 |
| tuning/bce_dice_pw3/unet | -0.046 | -0.032 | -0.054 | -0.033 |
| tuning/bce_pw3/unet | -0.049 | -0.033 | -0.062 | -0.024 |
| tuning/focal/unet | -0.040 | -0.020 | -0.072 | -0.023 |
| tuning/focal_dice/unet | -0.072 | -0.044 | -0.087 | -0.043 |
