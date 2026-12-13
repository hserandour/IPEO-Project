# auprc on test, difference of the seed means to spatial/all/unet

| run | global | africa | north_america | canada |
|---|---|---|---|---|
| spatial/africa_only/unet | -0.269 | +0.041 | -0.392 | -0.087 |
| spatial/finetune_na/unet | -0.044 | -0.041 | +0.017 | +0.015 |
| spatial/na_only/unet | -0.443 | -0.555 | +0.060 | +0.037 |
| spatial/no_africa/unet | -0.134 | -0.327 | +0.011 | +0.004 |
| spatial/random_removal/unet | -0.027 | -0.015 | -0.021 | -0.011 |
| spatial/region_balanced/unet | +0.008 | +0.010 | +0.003 | -0.005 |
