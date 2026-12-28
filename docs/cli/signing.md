[Back to the CLI reference](../cli-reference.md)

## Model checkpoint signing

`mm sign-model` signs the manifest with ML-DSA-87 and SLH-DSA-SHAKE-256s (opt-in). Signing is never automatic.

```bash
mm sign-model ./ckpt --generate-key ~/keys/release   # writes release.key.json (0600) and release.pub.json
mm sign-model ./ckpt --key-file ~/keys/release.key.json
mm verify-model ./ckpt --pubkey ~/keys/release.pub.json
```

Beside the files, the checkpoint gets `MODEL_MANIFEST.txt` (one `sha256sum -c` line per file),
`MODEL_SIGNATURE.json` and `MODEL_PUBKEY.json`. Both signatures are over the manifest bytes, in pure
mode with the context `mind-mem/model-manifest/v2`, and are stored as the raw FIPS 204 and FIPS 205
bytes in base64, so other tools can check them. Both files name the signature profile
`pqc-hybrid-ml-dsa-87-slh-dsa-256s`; a file with another profile is `bad_format`.

A checkpoint is valid only when both signatures verify. `mm verify-model` checks the files' format,
then the manifest against the files, then both signatures, and names the result of each. Its error
kinds are `missing_file`, `bad_format`, `unsigned`, `retired_algorithm`, `unsupported_entry`,
`unreadable_entry`, `manifest_mismatch` and `bad_signature`. Without `--pubkey` it uses the folder's
own `MODEL_PUBKEY.json`, which proves the folder is consistent, not who signed it; pass the signer's
public key file to check that. With `--pubkey`, a folder key that holds other keys is noted.

Keep the private key outside the checkpoint: `--generate-key` and `--key-file` refuse a path inside the
folder (`key_in_checkpoint`), and a folder that holds a private key file is not signed
(`private_key_in_checkpoint`). `mm audit-pinned` verifies an entry of `audit_pinned_models` against its
`pubkey`, which must also lie outside the checkpoint:

```json
{"audit_pinned_models": [{"path": "models/ckpt", "verify": true, "pubkey": "keys/release.pub.json"}]}
```

The manifest names files and their content. It does not record an empty folder, or whether a file is a
link to a file with the same content. A file that changes after the check is not seen: verify the copy
that you load.

Every entry under the folder must be a regular file, a link to one, or a folder. A link to a folder,
a dangling link, a pipe, a socket, a name with a control character or a name that is not UTF-8 is
`unsupported_entry`, and so is anything but a regular file at the three names above.

Ed25519 is retired. A folder signed with the old `MODEL_MANIFEST.txt.sig` and `MODEL_PUBKEY.pub`, or
a 32-byte Ed25519 key, fails with `retired_algorithm`. Sign the folder again with a new key; the old
files stay, and the new manifest lists them as ordinary files.

Cost, measured on one core of a 4-core x86-64 machine with CPython 3.13: generating a key pair takes
about 0.3 s, one SLH-DSA-SHAKE-256s signature about 4 s, and one verification of a small checkpoint
(both signatures) about 5 ms. ML-DSA-87 comes from the `cryptography` package and takes about a
millisecond. The SLH-DSA code is plain Python written from FIPS 205 and checked against the NIST
ACVP vectors. Sign on a machine that you control, and keep the private key file there.
