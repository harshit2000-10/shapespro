# Contributing to ShapeSpro

Bug reports, test cases and pull requests are welcome.

## Set up
```bash
git clone https://github.com/harshit2000-10/shapespro && cd shapespro
pip install -r requirements.txt
python ShapeSpro.py            # opens the app; --server runs it without a window
```
The solver lives in `fem_em_solver/` (the `femsolver` package), the server in `shapespro/`, the interface in `web/`.

## Tests
```bash
python tests/test_materials.py
python tests/test_precheck.py
python tests/test_verification_fixes.py
python tests/test_app.py          # end-to-end API run, a few minutes
```
Run the ones that touch your change. A physics change needs a test against an analytic or independent reference
(see `fem_em_solver/tests` and `audit/`).

## Pull requests
- One topic per pull request; describe the physics or behaviour change and how you checked it.
- Keep the style of the surrounding code; do not add dependencies without a reason.
- By contributing you agree your code is released under GPL-3.0-or-later.

## Building the installer (Windows)
Needs PyInstaller and Inno Setup 6: `powershell -ExecutionPolicy Bypass -File packaging\build.ps1`.
Releases are built by GitHub Actions when a `v*` tag is pushed.
