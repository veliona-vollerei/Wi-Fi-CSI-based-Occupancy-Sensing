# Temporal block drift analysis

Only presence_empty_002 and presence_occupied_002, labeled 1800 s, CSI 384 bytes.
Node 1 and Node 2 separately. Fixed 3 s non-overlap windows, no shuffle.
Each node/label has 600 windows, 6 chronological blocks of 300 s, 100 valid windows per block.

class_gap = absolute difference of the two medians over all 600 windows.
Within-label range = max(block median) - min(block median).
Ratio = class_gap / max(within_empty_range, within_occupied_range).
Zero denominator: infinity for positive gap; 0/0 is NaN. Missing valid blocks: NaN.
Stable descriptive criterion: same direction in 6/6 blocks, disjoint IQR in 6/6 blocks, ratio > 1.
Drift flag: max within-label range >= class gap. These are descriptive rules, not statistical tests.

## Separation / drift

| node | feature | median_EMPTY | median_OCCUPIED | class_gap | within_empty_range | within_occupied_range | separation_to_drift_ratio | same_direction_blocks | IQR_disjoint_blocks | all_blocks_valid | stable_across_6_blocks | drift_at_least_class_gap |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | temporal_motion_energy | 3.672250 | 3.507132 | 0.165118 | 0.568248 | 3.126830 | 0.052807 | 3 | 2 | True | False | True |
| 1 | mean_temporal_std | 3.951292 | 4.010109 | 0.058817 | 0.286454 | 1.882841 | 0.031239 | 3 | 3 | True | False | True |
| 1 | temporal_rms_difference | 8.344200 | 7.808901 | 0.535298 | 0.816708 | 5.773538 | 0.092716 | 3 | 2 | True | False | True |
| 1 | csi_mean_amplitude | 15.564301 | 15.507758 | 0.056543 | 0.370677 | 2.807404 | 0.020141 | 2 | 3 | True | False | True |
| 1 | mean_rssi | -27.964286 | -27.660920 | 0.303366 | 0.068966 | 1.296429 | 0.234001 | 4 | 1 | True | False | True |
| 2 | temporal_motion_energy | 4.378496 | 0.840558 | 3.537937 | 0.891960 | 1.210904 | 2.921732 | 6 | 6 | True | True | False |
| 2 | mean_temporal_std | 4.373213 | 0.956442 | 3.416771 | 0.557022 | 2.072324 | 1.648763 | 6 | 6 | True | True | False |
| 2 | temporal_rms_difference | 9.201033 | 1.300079 | 7.900953 | 0.992039 | 4.304659 | 1.835442 | 6 | 6 | True | True | False |
| 2 | csi_mean_amplitude | 16.356180 | 14.172154 | 2.184026 | 1.495251 | 0.453209 | 1.460642 | 6 | 6 | True | True | False |
| 2 | mean_rssi | -31.962963 | -30.535714 | 1.427249 | 0.942159 | 2.076418 | 0.687361 | 6 | 4 | True | False | True |

## Medians by node / label / block / feature

| node | label | block | feature | median | p25 | p75 | valid_windows |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | EMPTY | 1 | csi_mean_amplitude | 15.483383 | 15.025442 | 16.172385 | 100 |
| 1 | EMPTY | 1 | mean_rssi | -27.965517 | -28.103448 | -27.754151 | 100 |
| 1 | EMPTY | 1 | mean_temporal_std | 3.867377 | 3.485765 | 4.241928 | 100 |
| 1 | EMPTY | 1 | temporal_motion_energy | 3.632721 | 3.120074 | 4.140748 | 100 |
| 1 | EMPTY | 1 | temporal_rms_difference | 8.336531 | 7.507461 | 8.977012 | 100 |
| 1 | EMPTY | 2 | csi_mean_amplitude | 15.571911 | 15.116170 | 16.034626 | 100 |
| 1 | EMPTY | 2 | mean_rssi | -28.000000 | -28.104372 | -27.925926 | 100 |
| 1 | EMPTY | 2 | mean_temporal_std | 3.961031 | 3.598439 | 4.199633 | 100 |
| 1 | EMPTY | 2 | temporal_motion_energy | 3.657356 | 3.094112 | 4.384000 | 100 |
| 1 | EMPTY | 2 | temporal_rms_difference | 8.313398 | 7.567126 | 9.270669 | 100 |
| 1 | EMPTY | 3 | csi_mean_amplitude | 15.400220 | 15.024924 | 15.844843 | 100 |
| 1 | EMPTY | 3 | mean_rssi | -27.931034 | -28.036045 | -27.882184 | 100 |
| 1 | EMPTY | 3 | mean_temporal_std | 3.839443 | 3.488917 | 4.128898 | 100 |
| 1 | EMPTY | 3 | temporal_motion_energy | 3.383890 | 2.817498 | 4.065734 | 100 |
| 1 | EMPTY | 3 | temporal_rms_difference | 7.949247 | 7.035331 | 8.859063 | 100 |
| 1 | EMPTY | 4 | csi_mean_amplitude | 15.373759 | 14.998777 | 15.883076 | 100 |
| 1 | EMPTY | 4 | mean_rssi | -27.964901 | -28.069581 | -27.865517 | 100 |
| 1 | EMPTY | 4 | mean_temporal_std | 3.817084 | 3.492589 | 4.117154 | 100 |
| 1 | EMPTY | 4 | temporal_motion_energy | 3.589313 | 2.899226 | 4.111584 | 100 |
| 1 | EMPTY | 4 | temporal_rms_difference | 8.219959 | 7.035276 | 8.950220 | 100 |
| 1 | EMPTY | 5 | csi_mean_amplitude | 15.744436 | 15.366024 | 16.202597 | 100 |
| 1 | EMPTY | 5 | mean_rssi | -27.965517 | -28.066667 | -27.826047 | 100 |
| 1 | EMPTY | 5 | mean_temporal_std | 4.103538 | 3.831680 | 4.290754 | 100 |
| 1 | EMPTY | 5 | temporal_motion_energy | 3.952138 | 3.240919 | 4.535854 | 100 |
| 1 | EMPTY | 5 | temporal_rms_difference | 8.765954 | 7.628903 | 9.407280 | 100 |
| 1 | EMPTY | 6 | csi_mean_amplitude | 15.629607 | 15.299816 | 16.133692 | 100 |
| 1 | EMPTY | 6 | mean_rssi | -27.931034 | -28.033621 | -27.791256 | 100 |
| 1 | EMPTY | 6 | mean_temporal_std | 4.003954 | 3.768629 | 4.265713 | 100 |
| 1 | EMPTY | 6 | temporal_motion_energy | 3.747773 | 3.202410 | 4.360922 | 100 |
| 1 | EMPTY | 6 | temporal_rms_difference | 8.507941 | 7.688652 | 9.195850 | 100 |
| 1 | OCCUPIED | 1 | csi_mean_amplitude | 16.364948 | 15.670938 | 16.928901 | 100 |
| 1 | OCCUPIED | 1 | mean_rssi | -27.762644 | -28.133333 | -27.266667 | 100 |
| 1 | OCCUPIED | 1 | mean_temporal_std | 4.308599 | 4.141327 | 4.396062 | 100 |
| 1 | OCCUPIED | 1 | temporal_motion_energy | 4.515189 | 4.086853 | 4.868307 | 100 |
| 1 | OCCUPIED | 1 | temporal_rms_difference | 9.642772 | 8.961998 | 10.098947 | 100 |
| 1 | OCCUPIED | 2 | csi_mean_amplitude | 16.892320 | 16.287961 | 17.445598 | 100 |
| 1 | OCCUPIED | 2 | mean_rssi | -28.000000 | -28.301724 | -27.533333 | 100 |
| 1 | OCCUPIED | 2 | mean_temporal_std | 4.338401 | 4.281973 | 4.387795 | 100 |
| 1 | OCCUPIED | 2 | temporal_motion_energy | 4.575233 | 4.058443 | 5.075042 | 100 |
| 1 | OCCUPIED | 2 | temporal_rms_difference | 9.884402 | 9.078775 | 10.451541 | 100 |
| 1 | OCCUPIED | 3 | csi_mean_amplitude | 16.042146 | 14.712063 | 16.759265 | 100 |
| 1 | OCCUPIED | 3 | mean_rssi | -27.766407 | -28.076786 | -27.338978 | 100 |
| 1 | OCCUPIED | 3 | mean_temporal_std | 4.220370 | 3.304583 | 4.334740 | 100 |
| 1 | OCCUPIED | 3 | temporal_motion_energy | 3.827578 | 2.166192 | 4.911541 | 100 |
| 1 | OCCUPIED | 3 | temporal_rms_difference | 8.813246 | 5.323317 | 10.180594 | 100 |
| 1 | OCCUPIED | 4 | csi_mean_amplitude | 15.479818 | 15.161816 | 15.920933 | 100 |
| 1 | OCCUPIED | 4 | mean_rssi | -27.388736 | -27.610530 | -27.102586 | 100 |
| 1 | OCCUPIED | 4 | mean_temporal_std | 3.799456 | 3.349079 | 4.183636 | 100 |
| 1 | OCCUPIED | 4 | temporal_motion_energy | 3.278654 | 2.720553 | 4.030686 | 100 |
| 1 | OCCUPIED | 4 | temporal_rms_difference | 7.340950 | 6.370415 | 8.379569 | 100 |
| 1 | OCCUPIED | 5 | csi_mean_amplitude | 14.640851 | 14.126505 | 15.173242 | 100 |
| 1 | OCCUPIED | 5 | mean_rssi | -28.107143 | -28.787562 | -27.398214 | 100 |
| 1 | OCCUPIED | 5 | mean_temporal_std | 2.858176 | 2.028346 | 3.751445 | 100 |
| 1 | OCCUPIED | 5 | temporal_motion_energy | 2.074281 | 1.397101 | 3.004966 | 100 |
| 1 | OCCUPIED | 5 | temporal_rms_difference | 5.381279 | 3.825183 | 6.845272 | 100 |
| 1 | OCCUPIED | 6 | csi_mean_amplitude | 14.084916 | 13.819797 | 14.481746 | 100 |
| 1 | OCCUPIED | 6 | mean_rssi | -26.810714 | -29.144231 | -26.434421 | 100 |
| 1 | OCCUPIED | 6 | mean_temporal_std | 2.455560 | 1.887018 | 2.918004 | 100 |
| 1 | OCCUPIED | 6 | temporal_motion_energy | 1.448403 | 1.307256 | 2.124468 | 100 |
| 1 | OCCUPIED | 6 | temporal_rms_difference | 4.110863 | 3.729230 | 5.559614 | 100 |
| 2 | EMPTY | 1 | csi_mean_amplitude | 15.933405 | 15.467669 | 16.487064 | 100 |
| 2 | EMPTY | 1 | mean_rssi | -31.824507 | -31.885684 | -31.531415 | 100 |
| 2 | EMPTY | 1 | mean_temporal_std | 4.143646 | 3.869664 | 4.437618 | 100 |
| 2 | EMPTY | 1 | temporal_motion_energy | 4.074761 | 3.473171 | 4.468316 | 100 |
| 2 | EMPTY | 1 | temporal_rms_difference | 8.862465 | 8.005360 | 9.358002 | 100 |
| 2 | EMPTY | 2 | csi_mean_amplitude | 16.079331 | 15.585243 | 16.552317 | 100 |
| 2 | EMPTY | 2 | mean_rssi | -31.862069 | -31.929187 | -31.814815 | 100 |
| 2 | EMPTY | 2 | mean_temporal_std | 4.242520 | 3.989000 | 4.478621 | 100 |
| 2 | EMPTY | 2 | temporal_motion_energy | 4.213962 | 3.716279 | 4.801438 | 100 |
| 2 | EMPTY | 2 | temporal_rms_difference | 9.103759 | 8.318429 | 9.771327 | 100 |
| 2 | EMPTY | 3 | csi_mean_amplitude | 16.122621 | 15.545330 | 16.691366 | 100 |
| 2 | EMPTY | 3 | mean_rssi | -31.934409 | -32.000000 | -31.892857 | 100 |
| 2 | EMPTY | 3 | mean_temporal_std | 4.229526 | 3.908965 | 4.525875 | 100 |
| 2 | EMPTY | 3 | temporal_motion_energy | 4.134092 | 3.529556 | 4.794280 | 100 |
| 2 | EMPTY | 3 | temporal_rms_difference | 8.860548 | 8.143163 | 9.724728 | 100 |
| 2 | EMPTY | 4 | csi_mean_amplitude | 16.165005 | 15.710071 | 16.682718 | 100 |
| 2 | EMPTY | 4 | mean_rssi | -31.932184 | -32.008333 | -31.865517 | 100 |
| 2 | EMPTY | 4 | mean_temporal_std | 4.285150 | 4.030050 | 4.540654 | 100 |
| 2 | EMPTY | 4 | temporal_motion_energy | 4.295508 | 3.576980 | 4.822215 | 100 |
| 2 | EMPTY | 4 | temporal_rms_difference | 9.082451 | 8.089800 | 9.755218 | 100 |
| 2 | EMPTY | 5 | csi_mean_amplitude | 16.746952 | 16.239984 | 17.272247 | 100 |
| 2 | EMPTY | 5 | mean_rssi | -32.448276 | -32.517241 | -32.309682 | 100 |
| 2 | EMPTY | 5 | mean_temporal_std | 4.541915 | 4.342977 | 4.680969 | 100 |
| 2 | EMPTY | 5 | temporal_motion_energy | 4.777556 | 4.159112 | 5.311098 | 100 |
| 2 | EMPTY | 5 | temporal_rms_difference | 9.698534 | 8.959009 | 10.238351 | 100 |
| 2 | EMPTY | 6 | csi_mean_amplitude | 17.428657 | 16.909907 | 18.036721 | 100 |
| 2 | EMPTY | 6 | mean_rssi | -32.766667 | -32.827586 | -32.655172 | 100 |
| 2 | EMPTY | 6 | mean_temporal_std | 4.700669 | 4.571580 | 4.762281 | 100 |
| 2 | EMPTY | 6 | temporal_motion_energy | 4.966721 | 4.254285 | 5.337910 | 100 |
| 2 | EMPTY | 6 | temporal_rms_difference | 9.852587 | 9.082526 | 10.378572 | 100 |
| 2 | OCCUPIED | 1 | csi_mean_amplitude | 14.169373 | 14.103154 | 14.220236 | 100 |
| 2 | OCCUPIED | 1 | mean_rssi | -31.138095 | -31.573733 | -30.474138 | 100 |
| 2 | OCCUPIED | 1 | mean_temporal_std | 0.938775 | 0.825565 | 1.053409 | 100 |
| 2 | OCCUPIED | 1 | temporal_motion_energy | 0.845796 | 0.788766 | 0.894547 | 100 |
| 2 | OCCUPIED | 1 | temporal_rms_difference | 1.284275 | 1.213706 | 1.387542 | 100 |
| 2 | OCCUPIED | 2 | csi_mean_amplitude | 14.206197 | 14.157719 | 14.273929 | 100 |
| 2 | OCCUPIED | 2 | mean_rssi | -31.483315 | -31.863218 | -31.178571 | 100 |
| 2 | OCCUPIED | 2 | mean_temporal_std | 0.909379 | 0.821219 | 0.990405 | 100 |
| 2 | OCCUPIED | 2 | temporal_motion_energy | 0.812724 | 0.783778 | 0.841924 | 100 |
| 2 | OCCUPIED | 2 | temporal_rms_difference | 1.248258 | 1.194862 | 1.317888 | 100 |
| 2 | OCCUPIED | 3 | csi_mean_amplitude | 14.193003 | 14.134395 | 14.413462 | 100 |
| 2 | OCCUPIED | 3 | mean_rssi | -30.964286 | -31.296296 | -30.295000 | 100 |
| 2 | OCCUPIED | 3 | mean_temporal_std | 1.006993 | 0.900969 | 2.456528 | 100 |
| 2 | OCCUPIED | 3 | temporal_motion_energy | 0.865769 | 0.809748 | 1.690956 | 100 |
| 2 | OCCUPIED | 3 | temporal_rms_difference | 1.334352 | 1.226313 | 4.133277 | 100 |
| 2 | OCCUPIED | 4 | csi_mean_amplitude | 14.504346 | 14.129685 | 14.902807 | 100 |
| 2 | OCCUPIED | 4 | mean_rssi | -30.000000 | -30.279477 | -29.689655 | 100 |
| 2 | OCCUPIED | 4 | mean_temporal_std | 2.943204 | 2.005634 | 3.467546 | 100 |
| 2 | OCCUPIED | 4 | temporal_motion_energy | 2.021991 | 1.304983 | 2.722763 | 100 |
| 2 | OCCUPIED | 4 | temporal_rms_difference | 5.552918 | 3.901973 | 6.893358 | 100 |
| 2 | OCCUPIED | 5 | csi_mean_amplitude | 14.051137 | 13.959711 | 14.140901 | 100 |
| 2 | OCCUPIED | 5 | mean_rssi | -30.103448 | -30.845690 | -29.573415 | 100 |
| 2 | OCCUPIED | 5 | mean_temporal_std | 0.870879 | 0.795297 | 1.366445 | 100 |
| 2 | OCCUPIED | 5 | temporal_motion_energy | 0.811087 | 0.778166 | 1.166547 | 100 |
| 2 | OCCUPIED | 5 | temporal_rms_difference | 1.249768 | 1.199992 | 3.133112 | 100 |
| 2 | OCCUPIED | 6 | csi_mean_amplitude | 14.055396 | 13.962090 | 14.438780 | 100 |
| 2 | OCCUPIED | 6 | mean_rssi | -29.406897 | -29.866995 | -29.070813 | 100 |
| 2 | OCCUPIED | 6 | mean_temporal_std | 0.890061 | 0.737532 | 2.557502 | 100 |
| 2 | OCCUPIED | 6 | temporal_motion_energy | 0.829616 | 0.754870 | 1.883906 | 100 |
| 2 | OCCUPIED | 6 | temporal_rms_difference | 1.265689 | 1.174823 | 4.913885 | 100 |

## Signed between-label gaps in each block

| node | feature | block | occupied_minus_empty_median | IQR_disjoint |
| --- | --- | --- | --- | --- |
| 1 | temporal_motion_energy | 1 | 0.882468 | False |
| 1 | temporal_motion_energy | 2 | 0.917877 | False |
| 1 | temporal_motion_energy | 3 | 0.443688 | False |
| 1 | temporal_motion_energy | 4 | -0.310658 | False |
| 1 | temporal_motion_energy | 5 | -1.877857 | True |
| 1 | temporal_motion_energy | 6 | -2.299370 | True |
| 1 | mean_temporal_std | 1 | 0.441223 | False |
| 1 | mean_temporal_std | 2 | 0.377370 | True |
| 1 | mean_temporal_std | 3 | 0.380928 | False |
| 1 | mean_temporal_std | 4 | -0.017628 | False |
| 1 | mean_temporal_std | 5 | -1.245362 | True |
| 1 | mean_temporal_std | 6 | -1.548395 | True |
| 1 | temporal_rms_difference | 1 | 1.306241 | False |
| 1 | temporal_rms_difference | 2 | 1.571004 | False |
| 1 | temporal_rms_difference | 3 | 0.863999 | False |
| 1 | temporal_rms_difference | 4 | -0.879009 | False |
| 1 | temporal_rms_difference | 5 | -3.384675 | True |
| 1 | temporal_rms_difference | 6 | -4.397078 | True |
| 1 | csi_mean_amplitude | 1 | 0.881565 | False |
| 1 | csi_mean_amplitude | 2 | 1.320409 | True |
| 1 | csi_mean_amplitude | 3 | 0.641926 | False |
| 1 | csi_mean_amplitude | 4 | 0.106059 | False |
| 1 | csi_mean_amplitude | 5 | -1.103585 | True |
| 1 | csi_mean_amplitude | 6 | -1.544691 | True |
| 1 | mean_rssi | 1 | 0.202874 | False |
| 1 | mean_rssi | 2 | 0.000000 | False |
| 1 | mean_rssi | 3 | 0.164627 | False |
| 1 | mean_rssi | 4 | 0.576165 | True |
| 1 | mean_rssi | 5 | -0.141626 | False |
| 1 | mean_rssi | 6 | 1.120320 | False |
| 2 | temporal_motion_energy | 1 | -3.228965 | True |
| 2 | temporal_motion_energy | 2 | -3.401237 | True |
| 2 | temporal_motion_energy | 3 | -3.268323 | True |
| 2 | temporal_motion_energy | 4 | -2.273517 | True |
| 2 | temporal_motion_energy | 5 | -3.966469 | True |
| 2 | temporal_motion_energy | 6 | -4.137105 | True |
| 2 | mean_temporal_std | 1 | -3.204872 | True |
| 2 | mean_temporal_std | 2 | -3.333141 | True |
| 2 | mean_temporal_std | 3 | -3.222533 | True |
| 2 | mean_temporal_std | 4 | -1.341946 | True |
| 2 | mean_temporal_std | 5 | -3.671036 | True |
| 2 | mean_temporal_std | 6 | -3.810608 | True |
| 2 | temporal_rms_difference | 1 | -7.578190 | True |
| 2 | temporal_rms_difference | 2 | -7.855501 | True |
| 2 | temporal_rms_difference | 3 | -7.526196 | True |
| 2 | temporal_rms_difference | 4 | -3.529533 | True |
| 2 | temporal_rms_difference | 5 | -8.448766 | True |
| 2 | temporal_rms_difference | 6 | -8.586898 | True |
| 2 | csi_mean_amplitude | 1 | -1.764032 | True |
| 2 | csi_mean_amplitude | 2 | -1.873133 | True |
| 2 | csi_mean_amplitude | 3 | -1.929619 | True |
| 2 | csi_mean_amplitude | 4 | -1.660659 | True |
| 2 | csi_mean_amplitude | 5 | -2.695816 | True |
| 2 | csi_mean_amplitude | 6 | -3.373261 | True |
| 2 | mean_rssi | 1 | 0.686412 | False |
| 2 | mean_rssi | 2 | 0.378754 | False |
| 2 | mean_rssi | 3 | 0.970123 | True |
| 2 | mean_rssi | 4 | 1.932184 | True |
| 2 | mean_rssi | 5 | 2.344828 | True |
| 2 | mean_rssi | 6 | 3.359770 | True |

## Interpretation limits

Label is completely confounded with session identity: one session per label. Consistent separation across blocks does not establish a causal label effect or remove session-specific offsets.
Relative-time overlays do not represent simultaneous measurements. Adjacent windows may be dependent.
Two nodes share collection sessions, so they are not independent session replications.
No classifier, random split, training, or raw-data writes.

## Findings on the current sessions

- Node 2: temporal_motion_energy, mean_temporal_std, temporal_rms_difference and csi_mean_amplitude retain the same direction and disjoint IQRs in all six blocks. Their separation-to-drift ratios are 2.921732, 1.648763, 1.835442 and 1.460642 respectively. OCCUPIED is lower.
- Node 2 mean_rssi is less stable: ratio 0.687361; only four blocks have disjoint IQRs. The OCCUPIED temporal features rise in block 4 (900–1200 s); separation persists but the signal is not stationary.
- Node 1: all five feature ratios are below 1 (0.020141–0.234001). OCCUPIED motion-energy block medians fall from 4.515189 in block 1 to 1.448403 in block 6. The separation direction reverses for several features.
- Node 2 provides the more temporally consistent separation in these recordings, especially motion energy. This does not establish presence-detection reliability on new sessions.
- Session confounding cannot be excluded: each label has only one session. Within-session drift is visible, while a stable between-session offset remains inseparable from a label effect. Repeated/interleaved EMPTY and OCCUPIED sessions would be needed to distinguish them.

Validation: 14 tests PASS on Python 3.12, including UI controls, fixed 3 s temporal blocks when the other feature-window control changes, block boundaries, zero drift and missing values. All 18 raw-file SHA-256 hashes unchanged.
