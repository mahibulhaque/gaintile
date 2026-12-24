# Stage 1: leakage check

Compared 12500 training and 500 test clean targets.

## Matching method

correlation of 64x36 grayscale target thumbnails, as-is or mirrored, or identical pixels; connected components. Threshold used for the splits: 0.95.
Crops, zooms and shifts of the same scene are not detected.

## Counts

| threshold | train_train_pairs | train_test_pairs | test_test_pairs | shared_backgrounds | largest_group | train_images_dropped |
| --- | --- | --- | --- | --- | --- | --- |
| 0.9 | 176750 | 6200 | 2350 | 621 | 940 | 900 |
| 0.92 | 139550 | 2800 | 2250 | 636 | 630 | 640 |
| 0.95 | 123150 | 800 | 2250 | 661 | 60 | 100 |
| 0.98 | 121150 | 0 | 2250 | 669 | 40 | 0 |
| 0.999 | 119950 | 0 | 2250 | 672 | 40 | 0 |

## Final split sizes

| train | scorer | val |
| --- | --- | --- |
| 9920 | 1980 | 500 |

## Examples

The image sheets are in the Kaggle output (`sheets/`); dataset images are not committed.

| sheet | a | b | similarity |
| --- | --- | --- | --- |
| train_from_0.9.png | train/8918 | train/8934 | 0.9116 |
| train_from_0.9.png | train/10577 | train/8943 | 0.9105 |
| train_from_0.9.png | train/10209 | train/11661 | 0.9101 |
| train_from_0.9.png | train/10195 | train/8959 | 0.9047 |
| train_from_0.9.png | train/10347 | train/8374 | 0.9025 |
| train_from_0.9.png | train/12391 | train/9691 | 0.9011 |
| train_from_0.92.png | train/8917 | train/8988 | 0.9442 |
| train_from_0.92.png | train/10270 | train/11058 | 0.933 |
| train_from_0.92.png | train/10257 | train/10462 | 0.9276 |
| train_from_0.92.png | train/11642 | train/8363 | 0.9249 |
| train_from_0.92.png | train/10322 | train/10583 | 0.9216 |
| train_from_0.92.png | train/10325 | train/9985 | 0.9213 |
| train_from_0.95.png | train/10215 | train/9983 | 0.9668 |
| train_from_0.95.png | train/10327 | train/10354 | 0.9634 |
| train_from_0.95.png | train/10333 | train/10342 | 0.9634 |
| train_from_0.95.png | train/11594 | train/12384 | 0.9532 |
| train_from_0.95.png | train/8972 | train/9966 | 0.9524 |
| train_from_0.95.png | train/8965 | train/9971 | 0.9524 |
| train_from_0.98.png | train/2919 | train/3045 | 0.994 |
| train_from_0.98.png | train/2919 | train/3048 | 0.994 |
| train_from_0.98.png | train/2913 | train/3057 | 0.994 |
| train_from_0.98.png | train/4534 | train/4554 | 0.9826 |
| train_from_0.98.png | train/4532 | train/4546 | 0.9826 |
| train_from_0.98.png | train/4529 | train/4553 | 0.9826 |
| train_from_0.999.png | train/7163 | train/7176 | 1.0 |
| train_from_0.999.png | train/3822 | train/3833 | 1.0 |
| train_from_0.999.png | train/6189 | train/6191 | 1.0 |
| train_from_0.999.png | train/2297 | train/2298 | 1.0 |
| train_from_0.999.png | train/12466 | train/12478 | 1.0 |
| train_from_0.999.png | train/1541 | train/1556 | 1.0 |
| train_test.png | train/8547 | test/455 | 0.9653 |
| train_test.png | train/8557 | test/459 | 0.9653 |
| train_test.png | train/8548 | test/454 | 0.9653 |
| train_test.png | train/12389 | test/469 | 0.9551 |
| train_test.png | train/12398 | test/466 | 0.9551 |
| train_test.png | train/12386 | test/462 | 0.9551 |
