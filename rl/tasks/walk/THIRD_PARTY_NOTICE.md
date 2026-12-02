# Walk training provenance

The walk training port uses the archived HLS1910 moziv2 walk
experiment source (November 2026), including the effective recipe and the
board v3 latency sequence. The source experiment keeps its original
attribution.

This port uses the repository STS3215 calibration, explicit action and
observation joint order, and the 63/80-dimensional checkpoint contract. It adds
resume state, a standalone ONNX exporter and the A–E scratch-training schedule
proposed in the walk reward and curriculum notes.

The original calibrated walk MJCF had SHA-256
`62584f1b717f959f055cc3f24a2d84563b992f92f9893947f39e87eed646d2a2`.
The port uses repository-relative mesh paths and the `walk` model identifier. Policy
weights and generated bundles are local artifacts.
