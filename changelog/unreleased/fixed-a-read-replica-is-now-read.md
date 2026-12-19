### Fixed — A read replica is now read

- A read replica is now read. A replica store ran its own schema step on its first
  read, a hot standby refuses DDL, and every read fell back to the primary, so
  `block_store.replicas` served nothing. The primary now owns the schema step.
