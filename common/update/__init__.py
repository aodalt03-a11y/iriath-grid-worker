"""
Shared primitives for the automatic update system - used by BOTH
master/update/ and worker/update/, never imported the other direction.
See ARCHITECTURE.md "Automatic updates" for the full flow; this package
only holds the parts that don't belong to either side specifically:

  version.py (one level up, common/version.py) - the app version.
  release_pubkey.py  - the pinned Ed25519 public key release artifacts
                        are verified against.
  verify.py           - checksum + signature verification.
  installer.py         - safe tar extraction, atomic version publish,
                        and the os.execv-based self-restart helper.
"""
