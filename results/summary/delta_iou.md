# iou on test, difference of the seed means to spatial/all/unet

| run | global | africa | north_america | canada |
|---|---|---|---|---|
| baselines/climatology/climatology | +0.030 | +0.032 | +0.051 | +0.005 |
| baselines/persistence/persistence | +0.041 | +0.016 | +0.035 | +0.118 |
| baselines/pixel_lgbm/pixel_lgbm | -0.104 | -0.124 | -0.097 | -0.006 |
| spatial/africa_only/unet | -0.197 | +0.037 | -0.214 | -0.015 |
| spatial/finetune_na/unet | -0.024 | -0.041 | +0.037 | +0.067 |
| spatial/na_only/unet | -0.283 | -0.428 | -0.011 | +0.081 |
| spatial/no_africa/unet | -0.098 | -0.332 | +0.019 | +0.063 |
| spatial/random_removal/unet | -0.021 | -0.021 | -0.001 | +0.013 |
| spatial/region_balanced/unet | +0.002 | +0.006 | -0.002 | -0.008 |
| temporal/all_years/unet | +0.000 | +0.000 | +0.000 | +0.000 |
| temporal/most_recent_k/unet | +0.003 | -0.000 | +0.025 | +0.036 |
| temporal/random_k/unet | -0.013 | -0.008 | +0.001 | +0.029 |
| temporal/similarity_k/unet | -0.003 | -0.007 | -0.002 | +0.015 |
| temporal/similarity_k_2018/unet | -0.008 | -0.012 | +0.001 | +0.009 |
| temporal/single_year/unet | -0.024 | -0.020 | -0.009 | +0.017 |
| tuning/bce_dice/unet | -0.039 | -0.034 | -0.043 | -0.025 |
| tuning/bce_dice_pw3/unet | -0.035 | -0.037 | -0.031 | -0.026 |
| tuning/bce_pw3/unet | -0.044 | -0.048 | -0.045 | -0.033 |
| tuning/focal/unet | -0.043 | -0.040 | -0.062 | -0.031 |
| tuning/focal_dice/unet | -0.051 | -0.047 | -0.050 | -0.027 |
