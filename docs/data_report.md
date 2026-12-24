# Stage 0: data and Kaggle limits (MAH-4)

Measured on Kaggle, December 2026.

| | Train | Test |
| --- | --- | --- |
| Pairs | 12,500 | 500 |
| Size | all 3840 x 2160 PNG | all 3840 x 2160 PNG |
| Disk | 14.07 GB | 0.54 GB |

- Decoding: 0.917 s per pair in one process. Base training without a cache would spend about
  10.2 hours on decoding alone (20,000 steps, two GPUs, 4 workers). The crop cache is needed.
- Crop cache: 10,000 images x 8 crops is at most 14 GB uncompressed, under the 20 GB of saved
  output. 16 crops would be up to 24 GB uncompressed.
  Update (MAH-9): the thumbnails are stored as 16-bit sums to stay lossless, so the uncompressed
  bound for 9,920 images x 8 crops is 17.7 GB. The compressed size is not measured yet.
- Kaggle limits from secondary sources: 12 h per session, about 20 GB in `/kaggle/working`,
  about 30 GPU hours a week. Check the account's Settings page.
- **Open:** peak memory on Kaggle (`memory` block of `inspect_data`).
- **To check:** files average about 0.56 MB, very small for 4K PNG. Compare a few pairs by eye
  with the source before reporting results on this copy.
