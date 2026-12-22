# Tuning log (selection on validation folds only)

### E2 cycle 1: learning rate

| setting | mean val IoU | per-fold val IoU |
|---|---|---|
| lr=0.001 | 0.1333 | 0.150, 0.161, 0.088, 0.093, 0.174 |
| lr=0.0003 | 0.0993 | 0.072, 0.160, 0.060, 0.058, 0.146 |

Selected: {'lr': 0.001} (mean val IoU 0.1333)

### E2 cycle 2: focal alpha x gamma

| setting | mean val IoU | per-fold val IoU |
|---|---|---|
| alpha=0.25, gamma=1.0, lr=0.001 | 0.1372 | 0.153, 0.165, 0.087, 0.107, 0.174 |
| alpha=0.25, gamma=2.0, lr=0.001 | 0.1340 | 0.150, 0.161, 0.088, 0.096, 0.174 |
| alpha=0.25, gamma=3.0, lr=0.001 | 0.1447 | 0.135, 0.210, 0.090, 0.117, 0.172 |
| alpha=0.75, gamma=1.0, lr=0.001 | 0.1316 | 0.136, 0.190, 0.088, 0.066, 0.178 |
| alpha=0.75, gamma=2.0, lr=0.001 | 0.1340 | 0.149, 0.187, 0.092, 0.066, 0.175 |
| alpha=0.75, gamma=3.0, lr=0.001 | 0.1412 | 0.150, 0.183, 0.094, 0.106, 0.173 |

Selected: {'alpha': 0.25, 'gamma': 3.0} (mean val IoU 0.1447)

### E2 cycle 3: wind lambda

| setting | mean val IoU | per-fold val IoU |
|---|---|---|
| alpha=0.25, gamma=3.0, lr=0.001, wind_lambda=0.5 | 0.1422 | 0.136, 0.209, 0.091, 0.104, 0.171 |
| alpha=0.25, gamma=3.0, lr=0.001, wind_lambda=1.0 | 0.1453 | 0.144, 0.208, 0.089, 0.114, 0.172 |
| alpha=0.25, gamma=3.0, lr=0.001, wind_lambda=2.0 | 0.1463 | 0.140, 0.213, 0.090, 0.118, 0.171 |

Selected: {'wind_lambda': 2.0} (mean val IoU 0.1463)

### E1 cycle 1: training regime

| setting | mean val IoU | per-fold val IoU |
|---|---|---|
| augment=False, unet_base=32, unet_train=full, weight_decay=0.0 | 0.1050 | 0.112, 0.106, 0.088, 0.100, 0.118 |
| augment=True, unet_base=16, unet_train=crop, weight_decay=0.0001 | 0.1052 | 0.033, 0.167, 0.115, 0.047, 0.164 |

Selected: {'unet_train': 'crop', 'augment': True, 'weight_decay': 0.0001, 'unet_base': 16} (mean val IoU 0.1052)

### E1 cycle 2: learning rate

| setting | mean val IoU | per-fold val IoU |
|---|---|---|
| augment=True, lr=0.001, unet_base=16, unet_train=crop, weight_decay=0.0001 | 0.1052 | 0.033, 0.167, 0.115, 0.047, 0.164 |
| augment=True, lr=0.0003, unet_base=16, unet_train=crop, weight_decay=0.0001 | 0.0858 | 0.020, 0.131, 0.076, 0.135, 0.067 |

Selected: {'lr': 0.001} (mean val IoU 0.1052)
