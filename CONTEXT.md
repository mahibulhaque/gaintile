# Domain glossary

Use these words in code, tickets and commit messages.

- **Base**: tiny CNN on the 8x-pooled image; predicts gain and bias maps. Produces **y0**.
- **Refiner**: local network adding a residual to y0 on selected tiles. **Probe** and **paper** sizes.
- **Scorer**: small MLP giving one score per tile.
- **Selector**: rule that picks K tiles (oracle, learned, random, gradient, predicted_error).
- **Tile / core**: a 128 x 128 cell of the output grid. 510 per 4K image, row-major.
- **Halo**: context around a core. **Crop**: core plus halo.
- **Gain (g_i)**: drop in squared error from refining tile i. Can be negative.
- **Budget**: fraction of tiles refined. **K**: the tile count it gives.
- **Oracle**: selection by true gain.
- **Shared background**: pairs whose clean targets are the same picture. Such a group stays in one split.
- **Pipeline**: image in, restored image, selected tiles and scores out. The main test seam.
- **Training run**: model, data, loss and validation handed to the shared loop. Not a spec **stage** (0 to 8).
- **Gate**: a pass/fail condition in the spec that decides whether to continue.

"Gain" also names the base's multiplicative map. Write "gain map" for that one.
