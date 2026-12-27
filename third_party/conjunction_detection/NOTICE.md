# Notice

This directory contains part of *Satellite Collision Detection using Spatial Data Structures*,
version 0.0.1, by Christian Hellwig, published on Zenodo under the
[Creative Commons Attribution 4.0 International](https://creativecommons.org/licenses/by/4.0/)
licence: [doi:10.5281/zenodo.7654304](https://doi.org/10.5281/zenodo.7654304).

`conjunction_detection_cuda/cli/popl.hpp` is by Johannes Pohl and carries its own MIT licence text.

## Changes

The original has been modified. Only the hybrid GPU version is included; the CPU and grid-only
versions and the sample output are left out. In the version included here:

- when the filter finds more candidate ranges than fit, it is run again with buffers of the
  measured size, and it no longer writes past the end of a buffer (`src/collision_detection.cu`,
  `src/kernels/filter.cu`);
- 512 MB of device memory is left free for the CUDA runtime, and allocation errors report the
  requested and available sizes (`src/helper/memory_management.cu`);
- results are written to CSV through a buffer instead of being flushed line by line
  (`cli/main.cu`).

The screening algorithm and its numerical settings are the author's. The author has not reviewed or
endorsed these changes.
