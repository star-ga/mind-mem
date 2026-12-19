### Fixed — An update or delete is now read back from the primary after the write

- An update or delete is now read back from the primary after the write. `write_unchanged`
  refuses (`WriteVerificationError`) a write the primary dropped or changed, and
  `delete_unchanged` refuses a delete that left the row. Before, a dropped update or
  delete returned ok. The closed-slot check of append and supersede lists the active
  blocks from the primary (`get_all_current`), so a record that just landed is seen.
  On Postgres that read-back runs outside the row lock. A write that another door
  replaced a moment later (its row is stamped after ours) is not refused as lost;
  a write that left the row as it was, or an older one, still is. A delete is
  judged the same way against a record another door made again. A dropped delete
  inside `POST /clear` now answers 500 and names the ids it removed before it
  stopped (it was reported `ok`), and a dropped re-stamp of `reindex_dirty`
  stops the run instead of counting as a skip. A failure of the primary schema
  step is no longer counted against the replica's circuit breaker.
