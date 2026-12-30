# Data

No recordings are stored here. `presenq prepare-data` downloads them to `data/local`, which git ignores. Sources, licences and roles are in [docs/DATASET_CARD.md](../docs/DATASET_CARD.md).

| File | Content |
| --- | --- |
| [splits/actor_split.json](splits/actor_split.json) | 18 development actors, six held-out actors, six outer folds. A test compares it with the folds that the code makes |
| [manifests/ravdess_video_crc.json](manifests/ravdess_video_crc.json) | size and CRC32 of the 1,080 development videos |
