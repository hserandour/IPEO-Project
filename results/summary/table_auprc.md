# auprc on test, mean ± std over seeds (n seeds)

| run | global | africa | north_america | canada |
|---|---|---|---|---|
| baselines/climatology/climatology | 0.747 | 0.909 | 0.545 | 0.114 |
| baselines/persistence/persistence | 0.707 | 0.869 | 0.449 | 0.239 |
| baselines/pixel_lgbm/pixel_lgbm | 0.581 | 0.791 | 0.258 | 0.070 |
| spatial/africa_only/unet | 0.436 ± 0.025 (3) | 0.915 ± 0.000 (3) | 0.082 ± 0.016 (3) | 0.023 ± 0.009 (3) |
| spatial/all/unet | 0.705 ± 0.002 (3) | 0.875 ± 0.002 (3) | 0.475 ± 0.003 (3) | 0.109 ± 0.004 (3) |
| spatial/finetune_na/unet | 0.661 ± 0.004 (3) | 0.833 ± 0.002 (3) | 0.491 ± 0.003 (3) | 0.124 ± 0.003 (3) |
| spatial/na_only/unet | 0.262 ± 0.006 (3) | 0.320 ± 0.017 (3) | 0.535 ± 0.002 (3) | 0.146 ± 0.003 (3) |
| spatial/no_africa/unet | 0.571 ± 0.009 (3) | 0.548 ± 0.040 (3) | 0.486 ± 0.002 (3) | 0.113 ± 0.003 (3) |
| spatial/random_removal/unet | 0.677 ± 0.009 (3) | 0.859 ± 0.012 (3) | 0.453 ± 0.030 (3) | 0.098 ± 0.010 (3) |
| spatial/region_balanced/unet | 0.713 ± 0.001 (3) | 0.885 ± 0.002 (3) | 0.477 ± 0.001 (3) | 0.105 ± 0.013 (3) |
| temporal/all_years/unet | 0.705 ± 0.002 (3) | 0.875 ± 0.002 (3) | 0.475 ± 0.003 (3) | 0.109 ± 0.004 (3) |
| temporal/most_recent_k/unet | 0.704 ± 0.002 (3) | 0.879 ± 0.002 (3) | 0.475 ± 0.004 (3) | 0.116 ± 0.008 (3) |
| temporal/random_k/unet | 0.685 ± 0.003 (3) | 0.868 ± 0.003 (3) | 0.456 ± 0.012 (3) | 0.102 ± 0.016 (3) |
| temporal/similarity_k/unet | 0.699 ± 0.003 (3) | 0.876 ± 0.002 (3) | 0.446 ± 0.004 (3) | 0.086 ± 0.008 (3) |
| temporal/similarity_k_2018/unet | 0.688 ± 0.002 (3) | 0.866 ± 0.002 (3) | 0.453 ± 0.009 (3) | 0.086 ± 0.006 (3) |
| temporal/single_year/unet | 0.664 ± 0.003 (3) | 0.862 ± 0.004 (3) | 0.418 ± 0.006 (3) | 0.077 ± 0.004 (3) |
| tuning/bce_dice/unet | 0.649 | 0.837 | 0.406 | 0.083 |
| tuning/bce_dice_pw3/unet | 0.659 | 0.843 | 0.421 | 0.076 |
| tuning/bce_pw3/unet | 0.656 | 0.841 | 0.413 | 0.085 |
| tuning/focal/unet | 0.665 | 0.855 | 0.403 | 0.086 |
| tuning/focal_dice/unet | 0.633 | 0.831 | 0.387 | 0.066 |
