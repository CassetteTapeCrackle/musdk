# Review and release

You own the last check before a model or a connector ships.

## Checklist

1. `musdk check` passes on every dataset in the recipe. For a third-party app, run it with the same
   `MUSDK_APPS=<module>` (or installed `musdk.apps` entry point) the run used, or it exits `2`.
2. `provenance.json` shows every configured stage `ok`, the gate `PASS`, and the active plugin env
   vars (`MUSDK_APPS`, `MUSDK_BACKENDS`, `MUSDK_MODELS`) under `environment`. Installed plugin
   package versions are not recorded there: note them in the release notes if you ship with plugins.
3. The artifact matches its layout and checksums:

   ```sh
   musdk doctor --model <artifact-dir> --backend laya-onnx --verify
   ```

4. The diff has no weights, generated data or run reports in git.
5. Docs and release notes quote only numbers from `provenance.json` or a command run in this
   session, with the command or file next to each number.
6. Licenses: Crivo weights are CC-BY-NC-4.0, so a Crivo artifact is for non-commercial use only. The vendored Laya ONNX scripts are Apache-2.0.
7. The sealed test set has not been run by an agent. A human runs it once with the frozen recipe
   after release review.

## Rules

- Merges, pushes, tags and deletions wait for a human's explicit word.
- A failed check blocks the release. Report it with the command output.
