# RuView v0.8.12 source identification

Official remote: https://github.com/ruvnet/RuView.git
Local clone: D:\RuView (partial clone, sparse checkout firmware/esp32-csi-node).
No tag matching *0.8.12* was found in fetched official tags.
Version introduction: a64e9e98fbf6dd94044182540696cb15fe82ac8b.
Candidate checkout: 5ef001b4fef3e08433043ebd248e6121f1221528, detached HEAD, version.txt=0.8.12. This is the latest first-parent main commit before the device build timestamp when interpreted in Asia/Saigon. Build timestamp is not proof of source identity, and its timezone is not embedded in the device response.
Device observed: esp32-csi-node 0.8.12, Sep 28 2026 16:42:24, ESP-IDF v5.4, logged ELF SHA prefix 6354c4cc5.
Checked bundled S3 binaries at candidate commit: esp32-csi-node.bin, esp32-csi-node-4mb.bin, s3-adr110/esp32-csi-node.bin. All report 0.7.0 / Jun 2 2026, with ELF hashes starting d82eff3194 or 93edfadcac; these do not match device.
Conclusion: candidate source has the requested version string, but exact source/config correspondence with installed firmware is NOT established. Original sdkconfig, partition table/build records, or a source commit provenance record is still missing. Multiple commits carry version 0.8.12.
STOPPED per user instruction. No source modification, firmware build, flash, NVS change, or inference. UDP not retested because destination was not changed.
