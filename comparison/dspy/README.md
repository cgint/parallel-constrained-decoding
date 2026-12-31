# Readable DSPy tasks for the three benchmark datasets

Three small, independent DSPy implementations. Each one is two files you can read top to bottom:

| Dataset | Task | Signature | Runner |
|---|---|---|---|
| BANKING77 | one of 77 intents | `banking77/signature.py` (`Banking77Intent`) | `banking77/run.py` |
| CLINC150 | one of 151 intents, including `oos` | `clinc150/signature.py` (`Clinc150Intent`) | `clinc150/run.py` |
| GoEmotions | 28 Boolean emotion labels | `goemotions/signature.py` (`GoEmotionsLabels`) | `goemotions/run.py` |

This is new code, kept separate from the published historical benchmark (`comparison/multi_field/`, `benchmarks/`), which is unchanged.

## Same behaviour as the previous code, on purpose

The previous implementation is `DSPyStructuredAdapter` in `comparison/multi_field/adapters.py`, which builds its signature at run time. The classes here are the same task written out by hand. They are required to behave identically, so they copy the previous code even where it could be improved:

- **Prompt.** Each class docstring is the instruction sent to the model: `Return every field as a native JSON value matching its declared type.` The input and output descriptions and the label order are the historical ones. The plain-language explanation of each task is in the comment above the class.
- **Request.** `test_parity.py` in each directory runs the previous adapter and the new runner on the same case and compares the complete outgoing request (model, messages, `response_format`, every other field, every attempt). They are equal. No network is used.
- **Status.** Same rules and error codes as the previous code (see below).

What is not guaranteed: a live model can answer differently between two identical requests, even at temperature 0. See `STATUS.md` for what was actually run.

## Run

Always from the repository root (the local `comparison/dspy` directory must not shadow the installed `dspy` package):

```bash
python -m comparison.dspy.banking77.run  --model gemini/gemini-3.5-flash-lite --limit 5 --out comparison/dspy/results/banking77-smoke
python -m comparison.dspy.clinc150.run   --model gemini/gemini-3.5-flash-lite --limit 5 --out comparison/dspy/results/clinc150-smoke
python -m comparison.dspy.goemotions.run --model gemini/gemini-3.5-flash-lite --limit 5 --out comparison/dspy/results/goemotions-smoke
```

- `--model`, `--limit` and `--out` are required. There is no default model.
- `--api-base` is optional, for an OpenAI-compatible server.
- `--repetitions` (default 1) and `--warmup` (default 0) follow the historical protocol: the first `warmup` cases are predicted once and discarded, then every selected case is predicted in each repetition. Each row records its `repetition`.
- From Python: `run(model=..., limit=..., out=..., lm_kwargs={...})`. `lm_kwargs` goes to `dspy.LM`. The defaults are `temperature=0` and `cache=False`; a value in `lm_kwargs` overrides them, and the summary records the values actually used.
- The previous code accepted `NAME@HOST:PORT` as a model string. Here you pass the equivalent yourself: `model="openai/NAME"`, `lm_kwargs={"api_base": "http://HOST:PORT/v1", "api_key": ...}`, plus `"extra_body": {"chat_template_kwargs": {"enable_thinking": False}}` for thinking off.
- Credentials come from environment variables or `lm_kwargs`. Only the names of `lm_kwargs` keys are written to results, never their values.
- The runner makes one predict call per record. DSPy and the provider library may retry a failed request and may send a second request in JSON mode if a structured-output request fails, so the number of HTTP requests can be higher. A paid model costs money; nothing here runs a model on its own.

## What a run does

1. Downloads the public dataset files to `<out>/source` and records their SHA256. The hashes are recorded, not enforced.
2. Selects `--limit` test records with the same deterministic selection helpers as the historical benchmark.
3. Checks that the labels written in the signature equal the labels in the loaded data, in the same order, and stops with a `ValueError` if they differ. The order matters because it is part of the prompt.
4. Creates one `dspy.LM`, one `dspy.Predict`, one `dspy.JSONAdapter`, and predicts each record inside `dspy.context`. Only the text goes to the model; gold labels are used for scoring only.
5. Writes `<out>/predictions.json` and `<out>/summary.json`.

## Reading the summary

Each record gets one status, by the previous code's rules:

- `ok` — a complete, valid answer.
- `invalid` (`invalid_provider_object`) — DSPy returned an object, but it does not fit the schema.
- `error` (`dspy_provider_error`) — anything that raised an exception.

With the installed DSPy 3.2.1, `error` includes more than failed calls: an answer that cannot be parsed, a missing field, a label outside the vocabulary and a value that cannot be read as a Boolean all raise inside DSPy and therefore count as `error`. A value such as the string `"yes"` is converted to `true` by DSPy and counts as `ok`. (The previous code looks for `dspy.AdapterParseError` to report `invalid` / `dspy_adapter_parse_error`; DSPy 3.2.1 has no such top-level name, so that branch never fires. The new code uses the same lookup.)

Quality is computed over `ok + invalid`. `error` records are excluded. **A model that answers outside the vocabulary is therefore not counted as wrong; it is left out.** Always read the score together with the counts (`attempted`, `ok`, `invalid`, `error`, `evaluated`). This is inherited behaviour, kept for comparability.

- BANKING77, CLINC150: `top1_accuracy`
- GoEmotions: `micro_f1` (reported as `null` when nothing was evaluated), `all_field_exact_record_match`, `hamming_loss`

## Dependencies

- `dspy` 3.2.x (`requirements-comparison.txt`).
- CLINC150 real runs also need `pyarrow` to read the parquet test file. It is imported only when the file is read; without it the run stops with a clear message before any model call. No pandas needed.

## Tests

Offline, no network, no model calls, standard `unittest`:

```bash
python -m unittest \
  comparison.dspy.banking77.test_run  comparison.dspy.banking77.test_parity \
  comparison.dspy.clinc150.test_run   comparison.dspy.clinc150.test_parity \
  comparison.dspy.goemotions.test_run comparison.dspy.goemotions.test_parity \
  comparison.dspy.test_parity comparison.dspy.test_parity_smoke
```

`test_run.py` drives the real `dspy.Predict` and `dspy.JSONAdapter` with a fake language model. `test_parity.py` compares the new runner with the previous adapter. A few tests use local copies of the real dataset files under `comparison/results/` and are skipped when those are absent.

## Paired live comparison with the previous code

Two small tools run the new runner and the previous adapter against a real OpenAI-compatible endpoint, on the same cases and source bytes. Both call the model twice per attempt, so run them only when that is intended. Both refuse to start while `OPENAI_API_KEY` is set: the previous adapter would forward that key to the endpoint. With it unset, old and new send the placeholder `unused`.

**Full comparison, one arm per call** (`parity.py`). Before any model call it checks the fetched source files (SHA256), the ordered case IDs and the limit/repetitions/warmup against a retained historical result directory, and stops on any difference. Then it runs the new side completely, then the old side, strictly serially:

```bash
env -u OPENAI_API_KEY python -m comparison.dspy.parity --dataset banking77 \
  --endpoint-model NAME@HOST:PORT --no-thinking --limit 200 --repetitions 3 --warmup 1 \
  --out comparison/dspy/results/full-banking77-off \
  --historical comparison/results/power-b77-qwen-off
```

Leave out `--no-thinking` for thinking on. Output under `--out`: `new/` (the runner's own files), `old_rows.jsonl`, `progress.log`, `backend.json` (the server's model list at start) and `parity.json`.

How to read `parity.json`:

- `rows_equal` / `rows_compared`: attempts where old and new have the same status, error code and prediction, matched by case and repetition. `rows_both_ok_equal` counts only those where both answered; equal errors are listed separately in `rows_equal_but_not_ok` and are not evidence of parity. Every unequal row is kept in `mismatches`.
- `old` / `new`: status counts and quality per side.
- `historical`: how today's rows compare with the retained run. This is drift of the backend over time and applies to the old code as well; it is not old/new parity. The same model name does not prove the same weights.
- `valid`: false if rows are missing or unpaired, or the sources or case IDs changed during the run.

Nothing is retried or dropped. If the new side crashes midway its rows are lost, because the runner writes its files at the end; the old side is written row by row.

**Quick check** (`parity_smoke.py`): the same idea for a handful of cases, without the cohort check:

```bash
env -u OPENAI_API_KEY python -m comparison.dspy.parity_smoke --dataset banking77 \
  --endpoint-model NAME@HOST:PORT --no-thinking --limit 5 \
  --out comparison/dspy/results/parity-banking77 --historical comparison/results/power-b77-qwen-off
```
