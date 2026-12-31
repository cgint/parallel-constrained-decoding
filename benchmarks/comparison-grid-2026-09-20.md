# Comparison grid — results (2026-09-20, updated 2026-12-31)

**Grid complete: 27 cells (9 arms × 3 datasets), all n=600 (limit 200 × reps 3), zero missing.**
Jev row added 2026-09-23 (`jev-1.13.0`); MOBIUS-1 Flash FP8 row added 2026-12-30
(`vllm-sr/mobius-1-flash-FP8`, rev `1605cd40`, served via `vllm-srun 0.2.0` on a LAN NVIDIA GB10
host, `--batch-window-ms 0`); Gemini 4 Hydrogen (`gemini/gemini-4-hydrogen`) and Gemini 4 Neon
(`gemini/gemini-4-neon`) rows added 2026-12-31 (DSPy harness, API default thinking). Selected
200-case ID sets and dataset SHA-256 hashes are byte-identical across all nine arms (selection:
fixed-seed random sample for banking77/clinc150, deterministic label order for goemotions;
3 repetitions, 1 warmup).

## The grid (quality = micro-F1 or top-1; latency = p50 client ms)

| arm | **banking77** | **goemotions** | **clinc150** |
| --- | --- | --- | --- |
| dspy · qwen3.8-27b · thinking ON | 0.843 @850ms | 0.376 @8068ms | 0.903 @1079ms |
| dspy · qwen3.8-27b · thinking OFF | 0.842 @168ms | 0.369 @7051ms | 0.875 @222ms |
| rlcd (3×n=600) | 0.290 / 0.290 / 0.290 @2032–2399ms | 0.120 / 0.120 / 0.120 @219–322ms | 0.310 / 0.310 / 0.310 @3815–4523ms |
| laya | 0.345 @**31ms** | 0.378 @**126ms** | 0.430 @**91ms** |
| dspy · Gemini 3.5 Flash-Lite | 0.860 @704ms | 0.384 @1062ms | 0.912 @4458ms |
| **dspy · Gemini 4 Hydrogen** | 0.898 @1941ms | 0.459 @3778ms | **0.960** @1809ms |
| **dspy · Gemini 4 Neon** | 0.908 @4421ms | 0.500 @9230ms | **0.960** @4326ms |
| jev | 0.827 @687ms | 0.229¹ @418ms | 0.727 @427ms |
| **mobius-1-flash-FP8** | **0.965** @478ms | **0.501**² @1416ms | 0.955 @686ms |

**Deployment legend** — Latency is client-side p50 ms measured from the Apple Silicon Mac runner. **Mac (MLX, in-process):** rlcd, laya — no network hop. **LAN service:** dspy·qwen3.8-27b via the LiteLLM router (`pluto`) to a LAN backend (spark/twins machine), and mobius-1-flash-FP8 via `vllm-srun` directly on a LAN host. **Cloud API:** dspy·Gemini arms, jev — internet round-trip.

¹ Jev goe cell: 28 booleans via the Noul primitive, threshold p ≥ 0.5 (documented default for
symmetric yes/no cost; not tuned). Raw per-field probabilities are persisted in the run's
diagnostics (`comparison/results/power-goe/jev/`), so the cell can be re-derived at any threshold.

² MOBIUS-1 Flash FP8 goe cell: 28 booleans in one `/v1/decisions` request via the `noul`
primitive at untuned default threshold p ≥ 0.5 (raw `noul_scores` persisted in diagnostics).
All 1,800/1,800 requests returned `ok`, 100% schema-valid, and identical across all 3 repetitions.
Note: `vllm-sr/mobius-1-flash` `EVALUATION.md` lists BANKING77 and CLINC150 on the Jev Decision
Index (no training-mix disclosure for split overlap); GoEmotions is not listed there. A head-to-head
BANKING77 check (`n=200×1`, same cohort) against `mobius-1-flash-INT4` gave 0.960 @556ms vs FP8
0.965 @478ms, so FP8 is the reported variant.

## Verdicts

1. **RLCD quality collapse is systematic, not noise.** Identical scores across 3 independent reps
   on all three datasets (0.290 / 0.120 / 0.310) — the lowest cell in every dataset:
   b77 0.290 vs laya 0.345, Jev 0.827, LLM arms 0.842–0.860; goe 0.120 vs Jev 0.229, laya
   0.378, LLM arms 0.369–0.384; clinc 0.310 vs laya 0.430, Jev 0.727, LLM arms 0.875–0.912.
   The engine's speed advantage (single-pass parallel
   decode) cannot compensate: on these presets its selection strategy is simply picking wrong.
   The gloss-asymmetry hypothesis (77-way token-softmax over bare identifiers) remains the leading
   candidate explanation — still untested mechanistically.
2. **Thinking-ON is not worth it on b77** (0.843 vs 0.842 at 5× latency) **but matters on clinc**
   (0.903 vs 0.875, 0.028 macro-level gain at 5× latency) and is neutral on goe (0.376 vs 0.369).
3. **Laya = fastest by 6–25× everywhere, quality mid-pack.** On goe it matches qwen/gemini (0.378
   vs 0.376/0.384). On b77/clinc it trails the LLM arms by 2–2.6×. Latency: 31–126ms vs 168ms–8s.
4. **Gemini 4 Hydrogen and Neon (added 2026-12-31) jump sharply over Gemini 3.5 Flash-Lite
   and take #1 on CLINC150** (`0.960` tied, vs 3.5 Flash-Lite `0.912`), with `0` errors across
   all 3,600 calls. On GoEmotions, Neon reaches `0.500` (+11.6 pts over 3.5 Flash-Lite, tying
   MOBIUS-1 Flash FP8's `0.501`) and Hydrogen hits `0.459` — at `1.8–9.2 s` p50 with API default
   thinking and ~$12.43 (Hydrogen) / ~$31.29 (Neon) estimated spend for the full `n=600`×3 sweep.
5. **Self-hosted decision-model breakthrough — `mobius-1-flash-FP8` (added 2026-12-30) still
   holds #1 on BANKING77 (`0.965` @478ms, +5.7 pts over Neon / +6.7 pts over Hydrogen at 4–9×
   lower latency) and ties Neon at #1 on GoEmotions (`0.501` vs `0.500`, 6.5× faster)** while
   trailing Hydrogen/Neon by just 0.5 pts on CLINC150 (`0.955` vs `0.960`, 2.6–6.3× faster) —
   all 100% deterministic across 3 reps and 100% schema-valid on a single self-hosted LAN GPU.
   Caveat: banking77/clinc150 appear in Mobius's published Jev Decision Index table; goemotions
   does not.
6. **Among general-purpose self-hosted arms (no cloud API):** qwen-OFF (168–222ms, 0.842–0.875
   on the two intent datasets; LAN-served via the LiteLLM router (`pluto`) to a LAN backend) is
   the strongest LLM arm; laya dominates latency (31–126ms); RLCD
   as-shipped is not competitive on quality for these presets.
7. **Jev (closed API, added 09-23) is never the top arm** (0.827 @687ms on banking77: trails
   mobius-1-flash-FP8's 0.965 @478ms, qwen-OFF's 0.842 @168ms, and all Gemini arms 0.860–0.908).
   On clinc150 it trails all LLM arms and Mobius (0.727 vs 0.875–0.960), and on goemotions it sits
   above local RLCD (0.229 vs 0.120) but well below all LLM arms (0.369–0.500) and Mobius (0.501).
   All Jev cells measured n=600, 100% in-enum/in-schema across every request.
