# Verify your work

Do not report work as done until you have run the project's checks on everything you created or changed
and they pass. In your final answer, list every check you ran with its exact command and its result (pass
or fail, test counts). If a check cannot run, say exactly why. Never describe work you did not check as
verified.

## Find the project's checks first

Look for the commands the project already uses before choosing your own: its CI workflows
(`.github/workflows/`), `package.json` scripts, `Makefile` / `Taskfile`, `pyproject.toml`, `Cargo.toml`,
`go.mod`, `README` and `CONTRIBUTING`. Prefer their exact commands and configuration.

## What to run

- **Build or compile** the code you touched (e.g. `npm run build`, `npx hardhat compile`, `cargo build`,
  `go build ./...`): no errors.
- **Tests**: run the existing test suite; every test passes. New behaviour ships with tests that exercise
  it, including at least one failing or invalid case, with meaningful assertions.
- **Type-check** where the language has one (`npx tsc --noEmit`, `mypy`, `cargo check`).
- **Format, then lint**, with the project's tools and configuration (`prettier`, `eslint`, `ruff format` /
  `ruff check`, `black`, `rustfmt` / `clippy`, `gofmt` / `go vet`). Fix what they report; do not silence
  warnings with suppression comments.
- **Shell scripts**: `bash -n <script>` and `shellcheck <script>`: no errors.
- **Markdown**: every relative link in a file you wrote or changed points to a file or folder that exists.

Install dependencies inside the project (`npm install`, a virtualenv). Do not use `sudo` or global installs.

## Sub-agents

A sub-agent runs these checks on its own work before it returns, and reports the commands and their
results. The main agent runs them again on each sub-agent's work once it returns, and fixes or sends back
anything that fails.
