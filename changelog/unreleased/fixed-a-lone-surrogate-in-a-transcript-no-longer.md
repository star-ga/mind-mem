### Fixed — A lone surrogate in a transcript no longer stops a summary or a capture

- A lone surrogate in a transcript no longer stops a summary or a capture. A
  transcript line can hold a JSON-escaped lone surrogate (`\ud800`) in its content
  or role, and a transcript file name an undecodable byte. UTF-8 cannot encode
  either, so the summary CLI, the capture CLI and the corpus bootstrap raised
  `UnicodeEncodeError`, in a dry run too. The rule now: `parse_transcript` and
  `read_transcript` give each lone surrogate as its six-character escape, the text
  the transcript itself holds, and every writer of a transcript path does the same
  (`encodable_text`). Every other character is unchanged. The rule has one known
  ambiguity: a line that holds the six characters `\ud800` as text (the JSON
  `\\ud800`) and a line that holds the lone surrogate itself read the same after
  the write, so the written text does not tell them apart. The corpus now holds
  escaped lone surrogates and two files over 16 MiB with messages after 8 MiB and
  at the very end, one in over 16,000 lines, and the error tests add a transcript
  with mode 000 and a file as a folder of the path; each raise must have the exact
  type, and no entry has an exception handler in its transcript loop.
