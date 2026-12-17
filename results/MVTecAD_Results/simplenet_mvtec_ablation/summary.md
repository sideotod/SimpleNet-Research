## Mean over the classes of each run (last checkpoint)

| run | classes | I-AUROC | P-AUROC | legacy PRO | Pixel-AP | adapter kNN Pixel-AP | gap (kNN - dsc) | collapses/class | active_true | active_fake | fake_norm | grad_norm_dsc | update_norm_dsc | adam_sqrt_v_dsc | gas_cos |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| base | bottle cable grid screw | 94.74 | 97.34 | 90.01 | 39.86 | 47.19 | 7.33 | 7.75 | - | - | - | - | - | - | - |
| bce | bottle cable grid screw | 92.95 | 97.27 | 89.71 | 40.09 | 50.19 | 10.10 | 2.00 | 0.0223 | 0.0218 | 0.5878 | 0.2895 | 0.0076 | 0.0006 | - |
| gas | bottle cable grid screw | 97.14 | 97.50 | 90.73 | 41.32 | 47.23 | 5.91 | 5.00 | 0.0504 | 0.0495 | 0.5822 | 0.6758 | 0.0190 | 0.0047 | 0.9995 |
| gas_bce | bottle cable grid screw | 94.05 | 97.54 | 90.52 | 41.83 | 50.02 | 8.18 | 1.50 | 0.0216 | 0.0214 | 0.5813 | 0.2638 | 0.0076 | 0.0006 | 0.9995 |
| baseline_seed_0_instrumented | bottle screw | 93.50 | 97.84 | 91.06 | 40.38 | - | - | 9.00 | 0.0097 | 0.0093 | 0.5878 | 0.4131 | 0.0169 | 0.0027 | - |
| baseline_seed_1 | bottle screw | 92.47 | 97.74 | 90.95 | 42.35 | - | - | 6.50 | 0.0077 | 0.0074 | 0.5878 | 0.3592 | 0.0157 | 0.0026 | - |
| baseline_seed_2 | bottle screw | 98.01 | 98.07 | 91.79 | 42.07 | - | - | 7.00 | 0.0116 | 0.0111 | 0.5878 | 0.4428 | 0.0158 | 0.0029 | - |
| gas_bce_seed_1 | bottle screw | 88.58 | 97.34 | 89.98 | 41.63 | - | - | 3.00 | 0.1266 | 0.1250 | 0.5820 | 0.7115 | 0.0121 | 0.0015 | 0.9995 |
| gas_bce_seed_2 | bottle screw | 87.74 | 96.99 | 87.03 | 39.11 | - | - | 3.50 | 0.0687 | 0.0680 | 0.5817 | 0.8218 | 0.0108 | 0.0017 | 0.9995 |
| matched_gaussian | grid screw | 93.68 | 98.32 | 93.01 | 21.66 | - | - | 10.50 | 0.0666 | 0.0654 | 0.5824 | 0.7362 | 0.0183 | 0.0069 | 0.9995 |
| noise_sigma_0_005 | screw | 68.87 | 92.70 | 72.67 | 4.12 | - | - | 34.00 | 0.1544 | 0.1531 | 0.1959 | 3.9783 | 0.0378 | 0.0102 | - |
| noise_sigma_0_030 | screw | 86.62 | 97.76 | 87.60 | 21.18 | - | - | 14.00 | 0.0017 | 0.0016 | 1.1756 | 0.0642 | 0.0085 | 0.0014 | - |

Compare runs only when they cover the same classes.


## Per class

| run | class | I-AUROC | P-AUROC | legacy PRO | Pixel-AP | collapses |
|---|---|---|---|---|---|---|
| base | bottle | 100.00 | 97.33 | 89.74 | 60.81 | 0 |
| base | cable | 93.55 | 95.72 | 84.82 | 55.87 | 6 |
| base | grid | 98.41 | 97.96 | 93.10 | 22.84 | 7 |
| base | screw | 87.01 | 98.35 | 92.38 | 19.95 | 18 |
| bce | bottle | 100.00 | 97.73 | 91.37 | 67.38 | 0 |
| bce | cable | 99.36 | 97.44 | 87.80 | 63.87 | 0 |
| bce | grid | 98.58 | 97.45 | 91.73 | 19.55 | 0 |
| bce | screw | 73.87 | 96.47 | 87.95 | 9.55 | 8 |
| gas | bottle | 99.76 | 96.98 | 90.28 | 62.52 | 0 |
| gas | cable | 98.69 | 96.59 | 87.12 | 59.64 | 4 |
| gas | grid | 98.58 | 97.70 | 92.20 | 21.02 | 6 |
| gas | screw | 91.54 | 98.72 | 93.33 | 22.10 | 10 |
| gas_bce | bottle | 100.00 | 97.75 | 91.34 | 67.74 | 0 |
| gas_bce | cable | 99.48 | 97.75 | 89.34 | 65.55 | 0 |
| gas_bce | grid | 99.08 | 97.42 | 91.49 | 19.68 | 0 |
| gas_bce | screw | 77.64 | 97.23 | 89.90 | 14.37 | 6 |
| baseline_seed_0_instrumented | bottle | 100.00 | 97.33 | 89.74 | 60.81 | 0 |
| baseline_seed_0_instrumented | screw | 87.01 | 98.35 | 92.38 | 19.95 | 18 |
| baseline_seed_1 | bottle | 100.00 | 97.71 | 91.49 | 65.87 | 0 |
| baseline_seed_1 | screw | 84.94 | 97.78 | 90.40 | 18.82 | 13 |
| baseline_seed_2 | bottle | 100.00 | 97.58 | 90.39 | 63.72 | 0 |
| baseline_seed_2 | screw | 96.02 | 98.55 | 93.19 | 20.41 | 14 |
| gas_bce_seed_1 | bottle | 100.00 | 97.77 | 91.03 | 67.80 | 0 |
| gas_bce_seed_1 | screw | 77.17 | 96.92 | 88.94 | 15.46 | 6 |
| gas_bce_seed_2 | bottle | 100.00 | 97.83 | 91.14 | 68.38 | 0 |
| gas_bce_seed_2 | screw | 75.49 | 96.15 | 82.92 | 9.85 | 7 |
| matched_gaussian | grid | 98.58 | 97.97 | 92.67 | 22.24 | 5 |
| matched_gaussian | screw | 88.79 | 98.68 | 93.35 | 21.08 | 16 |
| noise_sigma_0_005 | screw | 68.87 | 92.70 | 72.67 | 4.12 | 34 |
| noise_sigma_0_030 | screw | 86.62 | 97.76 | 87.60 | 21.18 | 14 |


## Per defect size (mean per-image Pixel-AP)

| run | defect area | images | adapter kNN | discriminator |
|---|---|---|---|---|
| base | <0.5% | 138 | 40.82 | 33.54 |
| base | 0.5-2% | 59 | 62.80 | 50.90 |
| base | 2-8% | 83 | 63.25 | 53.90 |
| base | >8% | 50 | 87.20 | 81.49 |
| bce | <0.5% | 138 | 39.22 | 20.49 |
| bce | 0.5-2% | 59 | 62.22 | 44.28 |
| bce | 2-8% | 83 | 64.18 | 59.95 |
| bce | >8% | 50 | 88.40 | 85.83 |
| gas | <0.5% | 138 | 40.93 | 36.41 |
| gas | 0.5-2% | 59 | 63.00 | 52.07 |
| gas | 2-8% | 83 | 64.09 | 57.91 |
| gas | >8% | 50 | 87.34 | 83.48 |
| gas_bce | <0.5% | 138 | 40.35 | 22.50 |
| gas_bce | 0.5-2% | 59 | 62.01 | 49.62 |
| gas_bce | 2-8% | 83 | 64.29 | 61.67 |
| gas_bce | >8% | 50 | 88.36 | 86.21 |
