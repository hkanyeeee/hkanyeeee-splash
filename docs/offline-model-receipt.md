# Refreshing a sealed model receipt after a device renumbering

This deployment helper is for native Splash builds that require a pinned
`verified.json` for an offline model assembly. On macOS the same volume can
receive a different `st_dev` after a reboot, which invalidates the previous
receipt even when the model files are unchanged.

1. Preserve the original pinned `verified.json` byte-for-byte as
   `verified.baseline.json` (owner read-only) in the same assembly directory.
   Pin its SHA-256 in the deployment launcher, not in the mutable receipt.
2. Install `dev/tools/refresh_model_receipt.py` beside the launcher, outside
   the mutable model assembly. After any existing admission checks, bind the
   output using the packaged runtime's isolated Python:

   ```zsh
   SPLASH_231_RECEIPT_SHA256=$("$RUNTIME/python/bin/python3" -IB "$RECEIPT_HELPER" \
     "$RUNTIME" "$MODEL_ROOT" "$MODEL_RECEIPT_BASELINE_SHA256") || exit 1
   export SPLASH_231_RECEIPT_SHA256
   ```

   The existing Splash engine still checks the receipt and the files itself.
   The helper permits device number changes only. It reuses an exact current
   receipt, otherwise runs the shipped offline full-content verifier and
   atomically replaces the active receipt. Model files are never rewritten.
3. Verify the updated launcher with a real cold start through its normal
   entrypoint. Keep a static launcher pinned to the refreshed receipt for
   same-device rollback. If the gateway uses an audited wrapper/release seal,
   update and audit that seal before changing the launcher; the previous
   launcher hash does not validate the new startup chain.

A changed inode, size, owner, permission, hardlink count, link target or
mtime/ctime is a separate failure, not a safe device renumbering. Do not
regenerate the baseline or weaken those checks to make a start succeed.

Run the isolated regression suite from the checkout root:

```sh
python3 -B -m unittest -v dev.tests.tools.test_refresh_model_receipt
```
