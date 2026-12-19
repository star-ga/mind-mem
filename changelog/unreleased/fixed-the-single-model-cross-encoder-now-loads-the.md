### Fixed — The single-model cross-encoder (hybrid post-fusion and the recall core) now loads the configured `cross_encoder.model` / `cross_encoder.device`

- The single-model cross-encoder (hybrid post-fusion and the recall core) now loads the
  configured `cross_encoder.model` / `cross_encoder.device`; it previously always loaded
  the default MiniLM cross-encoder whatever was configured.
