# Upstream Provenance

- **Upstream Repository**: https://github.com/ruvnet/RuView
- **Upstream Path**: `firmware/esp32-csi-node`
- **Upstream Commit**: `5ef001b4fef3e08433043ebd248e6121f1221528`
- **Version (`version.txt`)**: `0.8.12`
- **License**: MIT (see [LICENSE-RUVIEW-MIT](LICENSE-RUVIEW-MIT))

## Notes & Caveats

- This directory contains the candidate upstream ESP-IDF v5.4 firmware source matching the `esp32-csi-node 0.8.12` version string observed on hardware (`analysis/udp_laptop_check/source_identification.md`).
- Exact binary SHA correspondence with the previously flashed ESP32-S3 device is not proven without the original `sdkconfig` and build records.
- Prebuilt binaries under `release_bins/` in this upstream snapshot report version `0.7.0` (not `0.8.12`); to build and flash `0.8.12`, compile from source using ESP-IDF v5.4 (`build_firmware.ps1` / `build_firmware.bat`) and provision via `provision.py`.
