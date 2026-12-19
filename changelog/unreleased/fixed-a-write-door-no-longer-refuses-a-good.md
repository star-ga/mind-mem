### Fixed — A write door no longer refuses a good write while the replica is behind

- A write door no longer refuses a good write while the replica is behind. The
  read-after-write check (`create_block`, apply create, inbox write, migrate copy,
  `land_batch`), the digest a governed update or delete expects, the holder of a
  taken id and `stored_digest` read the primary through `get_by_id_primary`
  (`mind_mem.read_own_write`). Measured on a streaming replica: with replay paused,
  create, apply create, inbox, migrate copy and `land_batch` refused 5 of 5 good
  writes before and 0 of 5 after; a dropped or changed write is still refused.
  `get_by_id` and `get_all` on the replicated store still serve the replica, so a
  reader with no write of its own can see a copy older than the last write.
  Test cover: each reader that decides a write (`stored_digest`, the apply create
  precheck and `taken_new_ids`, the inbox same-drop check, the migrate copy
  exists branch, the closed-slot list of supersede) has a test on a fake replica
  store that fails when the reader goes back to the replica copy; the doors
  (create, land batch, migrate copy, apply create, update, delete, inbox) also run
  on a live primary with a streaming replica, with replay paused.
