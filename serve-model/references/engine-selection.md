# Which engine `max serve` picks

`max serve` chooses its engine once, at startup, before the server accepts
requests, and logs the choice on a line starting with `Engine:`. Read that
line before you debug output, compare runs, or report a number. A serve that
starts fine can be running on either engine, and the fallback is silent, so
it's easy to spend hours debugging the model when the engine changed under it.

## The default and the fallbacks

For a text-generation model, `max serve` defaults to the new MAX Serve engine
on the Cascade server. The first serve of a model exports a pipeline artifact
(a compiled pipeline) and caches it; later serves reuse the cached artifact,
which is why the second start is much faster.

A configuration the new engine can't serve yet falls back to the Python engine
on the Cascade server, and the same endpoints answer either way. Configs that
fall back include:

- A task other than text generation (embeddings, image generation).
- CPU-only serving: the new engine needs a GPU.
- LoRA enabled.
- A custom architecture that doesn't register the decoder graph or name the
  decoder weights the export needs (see "Custom architectures" below).

`--legacy` serves on the previous server: the Python engine behind the older
API server. Pass it when a startup error tells you to. The error that does is
a failed export, which stops startup with no fallback past it.

`--model` pointing at a `max export` artifact (a `.m` directory) is served
by the new engine as-is, with no export step. The Python engine can't read an
artifact, so there is no fallback and `--legacy` is refused.

## Read the `Engine:` line

```bash
grep "Engine:" /tmp/max-serve.log
```

The line names the model, the engine (under its own name), the server, the
architecture, and a short reason. It has three shapes:

```output
Engine: <model> → Mach on cascade (artifact exported: <path>) [<architecture>]
Engine: <model> → Python engine on cascade: <reason> [<architecture>]
Engine: <model> → Python engine on the legacy server: <reason>
```

The first is the default: the new engine serves the model, and the reason
says whether it exported a pipeline artifact or reused a cached one. A line
that names the Python engine means the new engine didn't take the serve:

- `--legacy`: you asked for the legacy server.
- A phrase naming the feature the new engine can't serve (LoRA, a CPU-only
  device, a non-text task): the config fell back to the Python engine, and
  the phrase says why.

## Features that need `--legacy`

Some serving features exist only on the legacy server, and their absence
looks like a bug rather than a server difference:

- `/v1/decisions` returns a 404 without `--legacy`:
  <https://max.modular.com/serve/decisions/>.
- Image and video inputs are also documented as requiring `--legacy`:
  <https://max.modular.com/serve/image-to-text/>. The `/metrics` endpoint is
  served without `--legacy`, but some metric families currently require it:
  <https://max.modular.com/serve/metrics/>.

## Artifacts and the cache directory

- `max export` compiles a pipeline and writes a `.m` artifact directory,
  taking the same model and pipeline options as `max serve`:
  <https://max.modular.com/cli/export/>.
- Serve an artifact directly with `max serve --model <artifact>.m`.
- The artifacts `max serve` exports itself land under
  `~/.cache/modular/artifacts` by default. Point `--artifact-cache-dir` or
  `MAX_SERVE_ARTIFACT_CACHE_DIR` elsewhere when that directory's disk usage
  or staleness matters: <https://max.modular.com/environment-variables/>.

## Custom architectures

The new engine serves a custom architecture only when the port registers the
decoder graph and names the decoder weights for the export (weight rules in
the `SupportedArchitecture`). A port that doesn't falls back to the Python
engine with the reason on the `Engine:` line. The serve still works, so a
benchmark or a debugging run can proceed on the wrong engine. For the weight
side, see <https://max.modular.com/develop/weight-adapters/> and
<https://max.modular.com/develop/serve-custom-model-architectures/>.
