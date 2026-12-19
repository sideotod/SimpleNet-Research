2026-12-17 KST | Fixed overnight protocol
Seed 0, 40 meta epochs x 4 GAN epochs, batch 4 WRN50, unchanged original code (code.sha256), evaluation each epoch, no cache or precision change. Train/good only, tests for fixed evaluation only. No test feedback into queue or settings.
1. MVTec AD 2 8 classes, 256 full image, SRS + GD. Compare last to ~/Projects/SimpleNet/results/MVTecAD2_Results/simplenet_mvtec2/baseline/eval_last.csv on test_public, same loader. Verify same postprocessing before comparing.
2. AD 1 15 classes, 329/288, GDSt 0.03 tangential.
3. AD 1 15 classes, 329/288, GDS 0.03 sobolev. Both retain default 0.125 probe fraction.
AD 1 fixed comparators SimpleNet res288, GDr288 and prior K288 smooth (no kNN PRO). Compare all four metrics last and mean epochs 21-40, collapse, per-class wins/ties/losses and worst drop. No class-wise selection. Exploratory single seed. No treating partial runs as a full average. Record errors separately. Two concurrent trainings max including existing S0. Stop new starts by Dec 18 23:59 KST, finish in-flight.
