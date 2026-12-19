### Fixed — The temporal hard filter no longer empties recall

- The temporal hard filter no longer empties recall: when the resolved window ("last month")
  excludes every candidate, the unfiltered ranking is kept. Blocks are dated by when they were
  recorded, so an event mentioned later used to become unanswerable ("no record").
