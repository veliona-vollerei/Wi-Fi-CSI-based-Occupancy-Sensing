# Window feature analysis — smoke report

Dataset: presence_empty_002, presence_occupied_002.
Python 3.12; non-overlap windows of 3.0 seconds, aligned to the start of each labeled 1800-second interval.
Only 384-byte CSI, decoded after the 20-byte header; 192 firmware pair indices, not physical subcarrier frequencies.
STD uses ddof=0. csi_std_amplitude pools all amplitudes within a window; mean_temporal_std averages the 192 per-pair temporal STDs.
IAT/differences never cross window boundaries. All zero pairs are retained. No normalization, random split, classifier, or training.

Smoke test: 11 tests PASS. SHA-256 unchanged for all 18 raw files.

## Window counts

| node | label | windows | temporal_valid | packets_384B |
| --- | --- | --- | --- | --- |
| 1 | EMPTY | 600 | 600 | 17003 |
| 1 | OCCUPIED | 600 | 600 | 17288 |
| 2 | EMPTY | 600 | 600 | 17294 |
| 2 | OCCUPIED | 600 | 600 | 17278 |

## All feature quantiles

| node | label | feature | valid_windows | median | p25 | p75 | p95 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | EMPTY | packet_count | 600 | 28.000000 | 27.000000 | 29.000000 | 30.000000 |
| 1 | EMPTY | mean_rssi | 600 | -27.964286 | -28.068966 | -27.857143 | -27.232957 |
| 1 | EMPTY | std_rssi | 600 | 0.680449 | 0.428531 | 0.874907 | 1.130818 |
| 1 | EMPTY | median_iat_ms | 600 | 97.278918 | 96.581792 | 98.257100 | 101.786913 |
| 1 | EMPTY | csi_mean_amplitude | 600 | 15.564301 | 15.101736 | 16.077472 | 16.802227 |
| 1 | EMPTY | csi_std_amplitude | 600 | 16.135688 | 15.580939 | 16.681644 | 17.361949 |
| 1 | EMPTY | temporal_motion_energy | 600 | 3.672250 | 3.087826 | 4.335743 | 5.160302 |
| 1 | EMPTY | temporal_rms_difference | 600 | 8.344200 | 7.468050 | 9.199826 | 10.228576 |
| 1 | EMPTY | mean_temporal_std | 600 | 3.951292 | 3.596349 | 4.217724 | 4.472231 |
| 1 | OCCUPIED | packet_count | 600 | 29.000000 | 28.000000 | 30.000000 | 31.000000 |
| 1 | OCCUPIED | mean_rssi | 600 | -27.660920 | -28.208744 | -27.068966 | -26.290092 |
| 1 | OCCUPIED | std_rssi | 600 | 0.845698 | 0.572814 | 1.110283 | 1.605595 |
| 1 | OCCUPIED | median_iat_ms | 600 | 97.184280 | 96.339030 | 98.203905 | 101.889453 |
| 1 | OCCUPIED | csi_mean_amplitude | 600 | 15.507758 | 14.511195 | 16.576691 | 17.735994 |
| 1 | OCCUPIED | csi_std_amplitude | 600 | 14.483214 | 12.430206 | 18.549357 | 19.795254 |
| 1 | OCCUPIED | temporal_motion_energy | 600 | 3.507132 | 2.012056 | 4.552040 | 5.435699 |
| 1 | OCCUPIED | temporal_rms_difference | 600 | 7.808901 | 5.337390 | 9.655738 | 10.821528 |
| 1 | OCCUPIED | mean_temporal_std | 600 | 4.010109 | 2.816196 | 4.329690 | 4.467679 |
| 2 | EMPTY | packet_count | 600 | 29.000000 | 28.000000 | 30.000000 | 30.000000 |
| 2 | EMPTY | mean_rssi | 600 | -31.962963 | -32.415184 | -31.837366 | -31.332796 |
| 2 | EMPTY | std_rssi | 600 | 0.422953 | 0.339935 | 0.499712 | 0.857346 |
| 2 | EMPTY | median_iat_ms | 600 | 97.015417 | 96.215112 | 98.026177 | 100.388712 |
| 2 | EMPTY | csi_mean_amplitude | 600 | 16.356180 | 15.757370 | 16.995602 | 18.149313 |
| 2 | EMPTY | csi_std_amplitude | 600 | 16.387471 | 15.813622 | 16.977800 | 17.971889 |
| 2 | EMPTY | temporal_motion_energy | 600 | 4.378496 | 3.743959 | 5.011831 | 5.929198 |
| 2 | EMPTY | temporal_rms_difference | 600 | 9.201033 | 8.391392 | 9.945932 | 11.041824 |
| 2 | EMPTY | mean_temporal_std | 600 | 4.373213 | 4.073980 | 4.613000 | 4.771272 |
| 2 | OCCUPIED | packet_count | 600 | 29.000000 | 28.000000 | 30.000000 | 31.000000 |
| 2 | OCCUPIED | mean_rssi | 600 | -30.535714 | -31.275862 | -29.704672 | -28.933218 |
| 2 | OCCUPIED | std_rssi | 600 | 0.802789 | 0.617558 | 1.061906 | 1.452427 |
| 2 | OCCUPIED | median_iat_ms | 600 | 96.974344 | 96.093562 | 97.989507 | 100.534572 |
| 2 | OCCUPIED | csi_mean_amplitude | 600 | 14.172154 | 14.061926 | 14.319315 | 15.374038 |
| 2 | OCCUPIED | csi_std_amplitude | 600 | 12.708876 | 12.222169 | 13.554676 | 15.853490 |
| 2 | OCCUPIED | temporal_motion_energy | 600 | 0.840558 | 0.786835 | 1.437389 | 3.277756 |
| 2 | OCCUPIED | temporal_rms_difference | 600 | 1.300079 | 1.210130 | 3.986950 | 7.768596 |
| 2 | OCCUPIED | mean_temporal_std | 600 | 0.956442 | 0.838376 | 2.219548 | 3.874716 |

## Descriptive separation

P compares every OCCUPIED window value with every EMPTY window value, with ties weighted 0.5.
Clear descriptive separation means disjoint IQRs and P <= 0.05 or >= 0.95.
This is not classifier accuracy or an estimate of performance on new sessions.

| node | feature | P(occupied > empty), ties=0.5 | IQR disjoint | clear_descriptive_separation |
| --- | --- | --- | --- | --- |
| 1 | packet_count | 0.601290 | False | False |
| 1 | mean_rssi | 0.610172 | False | False |
| 1 | std_rssi | 0.646451 | False | False |
| 1 | median_iat_ms | 0.473675 | False | False |
| 1 | csi_mean_amplitude | 0.490625 | False | False |
| 1 | csi_std_amplitude | 0.437542 | False | False |
| 1 | temporal_motion_energy | 0.440806 | False | False |
| 1 | temporal_rms_difference | 0.431594 | False | False |
| 1 | mean_temporal_std | 0.474161 | False | False |
| 2 | packet_count | 0.492326 | False | False |
| 2 | mean_rssi | 0.943090 | True | False |
| 2 | std_rssi | 0.881332 | True | False |
| 2 | median_iat_ms | 0.488458 | False | False |
| 2 | csi_mean_amplitude | 0.019728 | True | True |
| 2 | csi_std_amplitude | 0.035181 | True | True |
| 2 | temporal_motion_energy | 0.023658 | True | True |
| 2 | temporal_rms_difference | 0.024742 | True | True |
| 2 | mean_temporal_std | 0.023208 | True | True |

Node 2 shows clear descriptive separation for csi_mean_amplitude, csi_std_amplitude, temporal_motion_energy, temporal_rms_difference, and mean_temporal_std. OCCUPIED is lower.
No Node 1 feature meets this descriptive criterion.
There is only one session per label. Adjacent windows may be dependent; session/environment differences may explain some of the separation.
