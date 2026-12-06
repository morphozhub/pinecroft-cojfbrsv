# Photo to Three.js module

Builds one Three.js module for each prompt photo through the competition witness: several drafts, one merge, then a
chain of rewrites, each kept only when its renders match the photo better. Calls and credits stay inside the
per-prompt limits. The module is centered on the origin and scaled by one factor to fit the unit cube. When the photo shows a low
object from above, a last step tilts the finished model about the X axis by the height the photo was taken from (at most
22 degrees), read from outlines; the shape, parts and materials stay the same, and the fit follows the tilt.

Entry point: `main.py` -> `async generate(image, seed, witness) -> str | None`. The plan is `ACTIVE_PLAN` in
`miner404/versions.py`.

## Live run

```sh
uv venv --python 3.13 .venv-live
uv pip install --python .venv-live/bin/python -r requirements.txt
git clone --branch miner-runtime-v0.1.5 --depth 1 https://github.com/404-Repo/404-gen-subnet.git ../404-sdk
```

Create `witness.json` next to `main.py`, with `witness_url` set to `https://witness.subnet404.xyz` and
`proof_parameters` set to the absolute path of `404-sdk/witness-server/verifier/params`. Then:

```sh
.venv-live/bin/python main.py --prompts prompts.txt --seed PUBLISHED_SEED --wallet-name NAME --wallet-hotkey HOTKEY
```

Third-party notices: see `NOTICE.md`.
