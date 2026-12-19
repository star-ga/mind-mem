### Fixed — A transcript read now ends at the first end of file

- A transcript read now ends at the first end of file, and a dry run creates
  nothing. `read_transcript` asked the file for more bytes after its end, so bytes
  that a writer appended at that moment joined a line the read had already ended,
  or added an empty line, and the line numbers moved. A dry run of the summary CLI
  or the corpus bootstrap created the `summaries/daily` folder in a workspace that
  had none. A seeded corpus of 320 generated transcripts (encoded surrogates and
  other invalid UTF-8 at random offsets, decomposed and composed accents, lines over
  1 MiB, files over 2 MiB with the messages at the end, 1 to 500 messages, LF, CRLF,
  lone CR, a byte order mark, empty lines) now holds `read_transcript`,
  `parse_transcript`, the summary CLI and the bootstrap to an independent reference
  reader: the same messages, count and digest, or the same decode error. A read hook
  renames, rewrites, appends to, truncates or unlinks the file during each read, and
  the result must still be the reference result for the bytes of that one read.
  Integrity tests hash every file and folder before and after each dry run of the
  summary CLI, the capture CLI and the bootstrap, for a new and for an already
  summarised transcript. Error tests require each of them to raise for a missing
  transcript, a folder, invalid UTF-8 and an I/O error in the middle of the read,
  also when the bad transcript is the second of three. Nine more corpus files test
  the JSON grammar of one line: a raw control character inside a string (strict
  JSON skips the line), a repeated `content`, `role` or `message` key (the last
  value wins), `NaN`, `Infinity` and `-Infinity` outside the content, big integers
  and floats with exponents, escaped and raw non-ASCII, nested objects and arrays
  in the content, white space around the line, and a top-level value that is not
  an object. A planted fault in the line parse, one for each `json.loads` option
  and one for each of these cases, must make the read differ from the reference.
