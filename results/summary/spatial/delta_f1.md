# f1 on test, difference of the seed means to spatial/all/unet

| run | global | africa | north_america | canada |
|---|---|---|---|---|
| spatial/africa_only/unet | -0.210 | +0.026 | -0.313 | -0.029 |
| spatial/finetune_na/unet | -0.022 | -0.030 | +0.044 | +0.117 |
| spatial/na_only/unet | -0.323 | -0.415 | -0.014 | +0.141 |
| spatial/no_africa/unet | -0.097 | -0.298 | +0.023 | +0.112 |
| spatial/random_removal/unet | -0.020 | -0.016 | -0.002 | +0.024 |
| spatial/region_balanced/unet | +0.002 | +0.005 | -0.002 | -0.016 |
