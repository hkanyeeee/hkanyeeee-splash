# Local M2 Max server

This checkout's `local/m2max-bf16-24g` branch starts from upstream main
`9124ff2c` (Splash 1.6). Its Apple7/8 kernels come from
[paperniuk/splash, `apple7-m1-1.5`](https://github.com/paperniuk/splash/tree/5e0098eda1f7334bc99a5ab5196fcdcaa65f809f),
ported to main's kernel calibration, paged attention and chunked expert interfaces.
The older `origin/local/m4max-q6k` branch is not the base.

The machine is an Apple M2 Max with 30 GPU cores, 32 GiB unified memory and
macOS 27.2. The target remains the existing file:

```
/Users/hewenxin/gguf_models/Qwen3.8-27B-GGUF/Qwen3.8-27B-UD-Q4_K_M.gguf
```

The DFlash2 draft is `incoai/Qwen3.8-27B-DFlash2`, revision
`015e795645c74b1a0eeef3b570031fb62e769bc5`, in the Hugging Face cache. Startup
uses the prepared local files offline. No copy of the target weights is needed.

## Qwen4 deployment profile (2026-12-16)

The local gateway serves `qwen4-35b-a3b` on port 1234 through Splash
1.8.2 on loopback port 2235. The Qwen4-35B-A3B UD-Q4_K_XL weights use
the F16 vision projector and Inco DFlash2 revision `c5a91526`. Build with
`SPLASH_RUNTIME_LANES=2 SPLASH_PREFILL_ROWS=2048`. The server uses a
25 GiB governed budget, 262,144 tokens of context, a 32 MiB PLE cache,
two concurrent requests and a 32 GiB persistent cache per release.

For the replay behavior tested in section 9 the production launcher
selects `SPLASH_LOCAL_BF16_DRAFT_WINDOW=1`, `--verify-rows all`,
`--cached-states exact`, `--kv-format bf16` and `--state-format bf16`.
The first request starts with an empty cache on upgrade. Rolling back
to the prior launcher also requires a cold start after old KV cleanup.
The following Qwen3.8 settings describe an earlier deployment.

## Earlier Qwen3.8 deployment

The production launcher now uses a 25 GiB governed memory budget, BF16 KV/state,
two runtime lanes and the local `mmproj-F16.gguf` vision projector. Image and PDF
input are enabled. At this configuration the live auto-planner reports 103353
tokens of total context and a shared KV capacity of 103360 tokens. The native
vision weights account for 930250752 bytes. Default reasoning effort remains
`xhigh`; ANE prefill and the M2 Max kernel optimizations are unchanged.
Both the gateway idle expiry and Splash idle-release are disabled, matching
the resident policy on 231. Explicit unload, FIFO switching and failure recovery remain active.

Text, image and inline-PDF requests passed through the production port 1234.
On the earlier 26 GiB deployment, an over-window 119706-token prompt returned `400 context_length_exceeded`
without submitting inference. This is a planner and smoke/boundary validation,
not a new full-window or maximum-image/concurrency stress test. `--max-memory`
is the governed budget, not an OS-wide cap or a guarantee of zero swap under
other workloads. Earlier measurements below describe their dated configurations.

## Runtime changes

- Apple7/8 get simdgroup matrix kernels and FP32 activation tables; Apple9/10
  retain main's calibration and selection.
- Dense and sparse attention use register kernels on Apple7/8.
- Prefill ends command buffers between layers on Apple7/8 and splits long
  attention dispatches into bounded pieces.
- The Apple7/8 kernels use main's current projection and expert buffer layouts.
- Host steps use the plain path on Apple7/8, where the GPU spin can race ahead
  of earlier work.
- The local launcher enables generated-prefix checkpoints at natural decode
  boundaries, with optional state allocation admitted by the memory governor.

`dev/local/run-server.sh` holds the local arguments. Its default is port 1234,
bound to all IPv4 interfaces as the previous llama-server was. It accepts the
previous client alias `qwen3.8-27b-mtp-98`, and `qwen3.8-27b`; Splash uses DFlash2
speculation even when a client uses the old alias.

The configuration uses a **24 GiB Metal budget, BF16 KV, BF16 recurrent state,
text only, and one admitted request**. KV is not INT8-quantized. ANE prefill
calibration is enabled; the disk prefix cache is disabled. The RAM prefix cache remains active.
Idle weights are released after ten minutes. Additional simultaneous generation
requests receive 503 instead of running another model lane.

`--max-memory` limits Splash's governed allocations, not the sum of process RSS.
Validation records Metal allocations, the native physical footprint and the HTTP
process separately. KV uses BF16 with zero quantization scales. The arenas use
199.6 MB of prefill scratch and 84.1 MB of decode scratch.
A near-limit test exposed missing continuation-state headroom: the old plan
advertised 91,001 tokens but stalled at 90,112 of a 90,778-token prompt while
trying to reserve its next-turn state. Memory planning now leaves one cached
state beside the active lane before sizing the KV pool. This reserve stays
elastic, so the allocator can actually use it; it is also reflected in streamed
model feasibility and status as `continuation_state_bytes`. Regression tests
cover a full KV pool plus that state, the minimum budget and overflow.
At 24 GiB startup calibration chose ANE share 15/34 (44.1%), taking 24.3 ms
per 512-row FFN layer against the GPU alone's 36.0 ms. Its local FFN check
reported 1.5% relative RMS difference on the ANE's part. The resulting context
plan is 102,265 tokens, versus 106,073 with the ANE off. The same cold 3,989-token
prompt with ANE took 22.9 seconds overall (178.8 prefill tokens/s), with correct
retrieval and a 1.36-second cached followup.

The near-limit test passed on 2026-11-06:

| Request | Prompt tokens | Cached tokens | Total time | Decode tokens/s |
| --- | ---: | ---: | ---: | ---: |
| Cold archive retrieval | 101,987 | 0 | 904.30 s | 35.90 |
| Cached followup | 102,053 | 101,952 | 2.73 s | 41.99 |

Both replies recovered the codes at the beginning, middle and end of the archive.
Cold prefill took 903.15 seconds (112.92 tokens/s). The limit includes prompt and
generated tokens: a prompt above 102,265 was rejected with HTTP 400 and
`context_length_exceeded`. The test sampled 23.999 GiB of governed allocations,
23.534 GiB of native physical footprint, and 458 MiB of frontend RSS at their
respective peaks. System pressure reached `warning`, with available host memory
as low as 1.86 GiB; thermal state stayed `nominal`. Swap did not grow (388.38 MiB
initially, 380.38 MiB at the end). ANE remained active with zero reruns. This is
a tested near-capacity configuration; memory pressure depends on other running
applications.

A cold 3,989-token BF16 prompt retrieved all three codes in 28.4 seconds:
142.7 prefill tokens/s and 63.0 generated tokens/s. Its followup reused 3,968
tokens and finished in 1.36 seconds. An overlapping generation request was
rejected with HTTP 503 (`frontend_overloaded`), as intended.

The local wrapper exports `SPLASH_RUNTIME_LANES=1` and
`SPLASH_PREFILL_ROWS=512`. These build settings reduce the native execution
limit and prefill scratch; ordinary `make` retains main's four-lane, 2048-row
defaults. Metal's four-slot buffer ABI is preserved, with unused slots bound
to lane zero. Decode arenas still reserve any padding required by a selected
projection tile. Cached draft windows rebuild in pieces without shortening
the draft model's trained 2048-token window. A 512-row ANE profile calibrates
against two different GPU row counts even though it has only one ANE function.
Startup also warms Apple7/8's 16-row and 32-row short-prompt kernels. Their first
Metal compilation otherwise blocks the serving loop long enough to trigger its
30-second watchdog; the full-size and one-row warmups miss these variants.

For comparison runs, `SPLASH_LOCAL_MEMORY=23G` lowers the budget and
`SPLASH_LOCAL_ANE=off` keeps the GPU alone (`auto` enables startup calibration).
ANE computes its share of the FFN with W8A8 weights/activations; KV storage
continues to use BF16 in either case.

## Build and validation

```
make -j4 SPLASH_RUNTIME_LANES=1 SPLASH_PREFILL_ROWS=512
# General CPU suite uses the default execution profile:
make -j2 BUILD=build/default-check test-engine-cpu
make architecture-check
```

The focused Metal checks include `gguf-projection`, `norm-table`, `gdn-decode`,
`q8-flash-attention`, `q8-chunked-prefill` and the backend command-buffer tests.
Run them with `MTL_SHADER_VALIDATION=1`. Local checks write temporary artifacts
under `build/local-validation/`; these artifacts are not committed. The recorded
results below survive the 2026-11-06 cleanup of those generated files.
The full CPU suite and architecture check passed. Metal validation passed all
44 projection formats, dense/sparse attention including 131,072-token histories,
chunked prefill and 47 backend checks. Modern-GPU selection remained unchanged
across 2,873 test groups. Memory planning and both the default and local execution
profiles have focused regression coverage.

`dev/local/context_probe.py` uses the HTTP token-count endpoint to construct a
prompt near a requested token count, checks secret-code retrieval at its beginning,
middle and end, and repeats the question in a cached followup. It writes the
requests, responses, timings and status/physical-memory samples. For example:

```
.venv/bin/python dev/local/context_probe.py --port 8000 --tokens 32000 \
  --output build/local-validation/context-32k
```

## Service management

The installed LaunchAgent is `~/Library/LaunchAgents/com.user.splashserver.plist`,
copied from `dev/local/com.user.splashserver.plist`. It starts at login and is
kept alive by launchd. The API base is `http://127.0.0.1:1234/v1`. Logs are
`~/Library/Logs/Splash/server.log` and `server.err`.
Deployment checks covered Chinese SSE output, default medium reasoning, and
explicit memory release followed by a 4K prompt and cached continuation. Weight
restore took 10.92 seconds, ANE program reload 0.03 seconds; resumed prefill was
178.6 tokens/s, with no restore failures or ANE reruns. The first startup after
the short-prompt fix took 175 seconds including Metal compilation. A subsequent
LaunchAgent restart became ready in 17 seconds; the old native process exited,
and the replacement answered a short prompt successfully. The installed agent
is enabled and the original llama-server agent is disabled.

```
launchctl print gui/$(id -u)/com.user.splashserver
launchctl kickstart -k gui/$(id -u)/com.user.splashserver
curl http://127.0.0.1:1234/health
```

The old llama-server agent is stopped and disabled. Its plist and wrapper are
preserved at `~/Library/LaunchAgents/com.user.llamaserver.plist` and
`~/.llama_server.sh`. To switch back:

```
launchctl bootout gui/$(id -u) ~/Library/LaunchAgents/com.user.splashserver.plist
launchctl disable gui/$(id -u)/com.user.splashserver
launchctl enable gui/$(id -u)/com.user.llamaserver
launchctl bootstrap gui/$(id -u) ~/Library/LaunchAgents/com.user.llamaserver.plist
```

## M4 Max branch review

The follow-up review compares `origin/local/m4max-q6k` (`79a42fdd`) against
its base `031a25a6`. It is a selective port onto main. Device guards in that
branch describe where an experiment was enabled; they do not establish that
an earlier GPU cannot execute it. The standalone probes below bypass those
policy guards and execute the kernels on this M2 Max.

| M4 change | Outcome on this M2 deployment |
| --- | --- |
| Final-message checkpoint | Adapted to main's rolling checkpoint and memory governor; template-derived metadata replaces hardcoded vocabulary/token IDs. |
| Keep a message checkpoint on disk under pressure | Not enabled: this deployment has zero disk-cache quota. Main's normal disposable-state reclamation remains in use. |
| Generated-prefix checkpoint and GDN prefix kernel | Not ported. The within-cycle GDN prefix kernel requires FP32 recurrent state and fixed geometry. The separate natural decode-boundary checkpoint has no FP32 guard and is a candidate for BF16 validation; the original review conflated these two paths. See the updated-branch review below. |
| Parallel gate/up kernels | Run correctly on M2 in the tested formats, but the M4 BF16-table implementation loses to the current FP32-table path. Retain the current path. |
| Page32 attention rescale flags | All four M4 variants run correctly on M2; the current register-attention path is faster in every measured case. Retain it. |
| Short-prefill staged64 tuning | Runs on M2, but at 33/48/64 rows the measured Q4_K gate/up takes about 4.77 ms at its best split, versus 1.71 ms on the current prefill tile. Keep the 32-row crossover. |
| 44 GiB override | Not ported: it was for a 48 GiB M4 Max. Current main already honors this machine's explicit 24 GiB budget. |

For text chat prompts of at least 4096 tokens, the frontend renders the history
before the final message without a generation prompt. It sends a hint only
after verifying that both the rendered text and token IDs match the complete
prompt's prefix. Unsupported partial templates and image requests use the
existing policy. The internal protocol is version 13; frontend and native
binary must be upgraded or rolled back together.

The engine rounds the hint down to a KV page. When it is ahead of the last
planned progress checkpoint and at least a draft window beyond the restored
state, it moves that last point to the message boundary. It keeps the existing
rolling state lifetime, pin handling and pressure reclamation. It does not
retain an additional checkpoint beside the usual last checkpoint and replay
state. If a long final message already has later progress checkpoints, the
hint does not replace them. This preserves recovery granularity and the
24 GiB allocation policy.

`dev/local/message_cache_probe.py` records paired cold chats and edits of their
final message. Each pair uses a fresh cache salt, identical prompt content and
generation settings across builds. The unchanged target and draft weights,
BF16 formats, 512-row prefill, single lane and ANE calibration are held fixed.
Raw responses and status snapshots were written under
`build/local-validation/m4-port/` and removed during the cleanup below.

The two paired 7,785-token trials produced identical answers across builds:

| Request | Baseline mean | Message-checkpoint mean | Cached tokens |
| --- | ---: | ---: | ---: |
| Cold conversation | 43.664 s | 43.541 s | 0 in both |
| Replace the final message | 21.462 s | 1.623 s | 4,096 → 7,616 |

The edit reused 3,520 additional tokens. Its latency fell 92.4% in this fixture;
the complete cold-plus-edit pair fell 30.65%. This is avoided prefill work on a
specific edit pattern, not a 13× increase in general model inference speed.
The initial control with only a single differing token at the very end already
hit the baseline replay state; its roughly 0.47-second result was recorded
separately as `baseline-probe`, and is not credited as a benefit of the new feature.

The updated service also passed a 101,993-token cold request and its
102,045-token follow-up, retrieving all three codes from the archive's start,
middle and end. Cold prefill was 112.88 tokens/s; the follow-up reused 101,984
tokens and completed in 1.73 seconds. Five-second samples peaked at 23.940 GiB
charged and 23.512 GiB native footprint, with no capacity failure, Metal
failure, native restart or ANE rerun. Host pressure reached warning and minimum
available memory was 1.71 GiB; swap fell from 380.38 to 372.38 MiB. These results
support the tested single-lane 24 GiB setup, including its existing reclamation
policy, rather than a claim of unlimited host-memory headroom.

### M2 execution of the M4 kernels

Temporary probe sources and full logs were generated under
`build/local-validation/m4-port/kernel-probe/` and removed during cleanup.
The M4 kernels remain available in commit `79a42fdd`. The old M4 sources compile
against the current ABI without algorithm changes, with Metal 4 and the same
macOS 26.4 deployment target as production. An initial attention build that
omitted that target hit a pipeline stack-space error; rebuilding with the
production target made all four variants executable. This was a build-setting
issue, not evidence of a missing M2 hardware feature.

Gate/up probes use eight rows, four K splits, 512×2048 for an FP64 reference
check and 17408×5120 for a model-sized check and timing. Original Q5_K/Q5_K,
Q6_K/Q6_K and Q8_0/Q8_0 M4 kernels produce bitwise-identical output to the BF16-table
two-pass reference at both sizes. Probe-only Q4_K/Q4_K and IQ4_XS/IQ4_XS
instantiations of the same template do too. The latter is this model's most
common gate/up format pair (20 of 64 layers). Timings include table preparation and use six distinct
weight pairs, 20 alternating-order rounds, and GPU command timestamps. These
are operator measurements, not whole-model generation speeds.

| Format | M4 parallel, BF16 table | Current M2, FP32 table | Existing M2 one-pass candidate |
| --- | ---: | ---: | ---: |
| IQ4_XS | 0.550 ms | 0.481 ms | 0.457 ms |
| Q4_K | 0.609 ms | 0.523 ms | 0.504 ms |
| Q5_K | 0.758 ms | 0.625 ms | 0.593 ms |
| Q6_K | 0.764 ms | 0.642 ms | 0.622 ms |
| Q8_0 | 0.717 ms | 0.611 ms | 0.580 ms |

The existing FP32 one-pass implementation also matches the M2 two-pass output
bitwise. Its small operator-level gains do not yet establish an end-to-end
benefit across this model's mixed gate/up formats; this review does not change
its calibration policy.

Attention probes exercise BF16 KV, 24 query heads, four KV heads and dimension
256, with eight verify rows or 33 prefill rows, at histories of 511, 4096 and
32768 tokens. All four M4 variants and both baselines pass the FP64 error bounds
(36 cases). At 32768 tokens, the fastest M4 variant takes 4.099 ms for verify
versus 1.357 ms on the current M2 path, and 16.469 ms for prefill versus 5.264 ms.
At shorter histories the current M2 path also wins. The result distinguishes
hardware capability, numerical correctness and performance: the tested M4
kernels are supported, but are not the best kernels for this M2 deployment.

Validation of the message-checkpoint change includes all 1,064 server tests,
the native CPU suites (including protocol interoperability and checkpoint
resume tests), the paired edit benchmark, and the near-limit retrieval test
above. The kernel probes do not modify the deployed metallib or its selection
policy.

## Disk cleanup (2026-11-06)

After deployment, removed approximately 661 MiB of generated files:

- Duplicate default-profile builds, test executables, benchmark binaries,
  baseline copies, raw prompts and responses, and status samples (463 MiB).
- This session's pip download cache (67 MiB), Metal shader-validation cache
  (105 MiB), and unused ANE calibration programs and old calibration records
  (21 MiB).
- Temporary scripts, patches, stack samples and logs, Python/linter caches,
  and the stopped port-8000 test server's records (5 MiB).

Kept the deployed executable and metallibs with their incremental build inputs,
the Python environment, prepared model/tokenizer metadata, target and DFlash2
weights, the active ANE program and calibration, and the current service records
and logs. Shared system Metal caches that predate this work were left intact.
The figures above are rounded allocated file sizes, rather than a measurement
of APFS physical space reclaimed. Numerical results and implementation tests
remain in Git; the uncommitted raw experiment artifacts have been deleted.

## Updated M4 branch review (2026-11-06)

Fetched `origin/local/m4max-q6k` from `79a42fdd` to `7b4f28f5`. Its common
main ancestor with this checkout is `9124ff2c`; the main code introduced by
the M4 merge is already present here. The three new branch-specific commits
are `6654c3c2` (main adaptation), `2bbbdcf6` (generated-state admission) and
`7b4f28f5` (long-prefix attention reduction). This review reads the implementation
and regression tests; it does not establish new M2 runtime measurements.

The most useful unported feature is **natural-boundary generation caching**.
In `runtime/model/Runtime.cpp`, `keepsGenerationWindow()` checks the dense
model geometry and absence of auxiliary state, without requiring FP32. It
maintains the draft window using only accepted rows, then captures state when
a decode cycle starts on a 32-token boundary, after at least 64 generated
tokens and with at least 128 tokens since its previous generated checkpoint.
This can let a follow-up reuse part of a long assistant answer. Our existing
message-prefix checkpoint instead helps edits to the final input message;
it does not implement generated-prefix publication.

Only `usesAlignedGeneration()` requires FP32: it reconstructs a page boundary
inside a decode cycle with `verify_gdn_prefix_f32`. The natural-boundary path
already existed in `79a42fdd`; overlooking its distinction from the aligned
path was an error in the earlier review, not a newly removed precision guard.
Lack of a guard is not proof of BF16 numerical correctness. A port should first
validate accepted/rejected rows and window wraparound, cancellation, duplicate
publication, restoration, long answers and follow-ups on this M2.

The generated-cache port must include **pre-submission state admission** from
`2bbbdcf6`: `Engine::prepare()` reserves optional checkpoint buffers under the
request's memory claim and passes them to the model. If memory refuses, decoding
continues without the checkpoint. Its regression test uses the real governor
through the fake allocator and checks both acceptance and refusal. This matters
at our 24 GiB limit; copying the earlier allocation inside `decodeAsync()` would
miss main's new allocation contract. Our current prefill capture already uses
engine admission, and we have no generated-cache path exposing that earlier bug.

The attention fix records a **full-model long-prefix regression** when a
288-row tail after 65,536 tokens changed from one to seven reduction splits.
It restores the accepted policy for 40-core Apple9. Our Apple8 register kernels
also have a separate occupancy rule, so copying that device's split constant
would not reproduce its execution. The useful lesson is to require fixed-prompt
full-model output/logit or task-quality comparisons, including these tail shapes,
alongside kernel speed and numerical tests. Our successful 102K retrieval test
is useful coverage but does not establish full-model parity for every split rule.

Other reviewed differences:

- The M4 gate/up and attention kernel files, GDN prefix kernel and
  `LOCAL_OPTIMIZATION.txt` are byte-identical to `79a42fdd`. The old measurements
  do not constitute new-main measurements; the earlier M2 operator comparison
  still applies to these unchanged kernels.
- M4 keeps both an earlier recovery checkpoint and a message checkpoint. Our
  version moves the last progress checkpoint to bound memory, derives its hint
  from the actual template and token prefix, and avoids hardcoded token IDs.
  Retaining both is a memory/coverage tradeoff, not an automatic upgrade at 24 GiB.
- Disk rescue requires a disk tier; this deployment has a zero disk-cache quota.
  The 44 GiB override and staged64 crossover are specific measured policies for
  that deployment. Neither supplies a missing requirement for our current setup.
- The Swift test changes isolate locale, asynchronous page loading and reduced
  motion preferences. They improve test stability, without changing inference.

Recommended next implementation: natural-boundary generated-prefix caching,
with pre-submission admission and graceful refusal, retaining BF16 KV/state and
the 24 GiB limit. Benchmark complete long-answer/follow-up pairs against the
current build, including capture overhead and memory pressure, before deployment.
This audit changes documentation only; the serving implementation stays at
`36edabdc` and its existing measured kernel policy.

## Natural-boundary generation cache (2026-11-06)

Ported the natural decode-boundary cache and pre-submission state admission
from `origin/local/m4max-q6k` at `7b4f28f5`. The local launcher enables it with
`SPLASH_LOCAL_GENERATION_CACHE=1`; set it to `0` for isolated comparisons.
Other launchers retain the disabled default. This path keeps BF16 KV and
recurrent state, the 24 GiB memory limit, one runtime lane, 512-row prefill and
ANE offload. It retains this checkout's M2 kernel choices and template-derived
message checkpoint.

The opt-in is scoped to the validated dense model geometry (248,320 vocabulary,
5,120 hidden width, 48 recurrent layers, no auxiliary state). Accepted draft
rows update the existing compressed context window; rejected proposals do not
overwrite older slots. This uses main's existing draft-window representation;
it does not introduce KV or recurrent-state quantization. At a natural 32-token
page boundary, after at least 64 generated tokens and 128 tokens since the
previous capture, the engine may reserve a new snapshot. The model copies the
old window before submission and seals the corresponding recurrent state after
the GPU completes. Rolling publication replaces an unpinned previous generated
checkpoint. Admission refusal skips the optional capture and allows decoding
to continue. No aligned within-cycle reconstruction or FP32 conversion is used.

Validation before deployment:

- Full default-profile CPU suite: engine 397 passed, zero failed; engine
  simulation and the other CPU suites also passed. Added lifecycle coverage
  checks bounded rolling publication, deduplication, follow-up restoration and
  cancellation. The real governor with a fake allocator checks admitted and
  refused captures produce the same complete output.
- Metal draft-attention suite passed with `MTL_SHADER_VALIDATION=1`. The added
  oracle compares the entire context window against prefill storage for every
  accepted count from 0 through 8, including rejected slots and wraparound at
  positions 0, 2,043, 2,047 and 65,535, across the supported test shapes.
- Architecture check, whitespace check and lint for the reproducible
  `dev/local/generation_cache_probe.py` passed.
- Real API checks also passed for a 128-integer JSON-schema-constrained answer
  (four generated checkpoints; follow-up restored 1,024 tokens), and a streamed
  answer disconnected after a checkpoint. The cancelled request drained;
  its follow-up restored 1,664 tokens and returned the expected answer, with
  no failed requests.

The same candidate binary was tested in OFF / ON / ON / OFF order, restarting
and warming the server each time. Each round used an uncached 4,072-token prompt,
a 1,171-token answer copying an explicit integer array, then a 5,276-token
follow-up retrieving three codes from the prompt. Temperature was zero and
there were no other submitted requests. All answer and follow-up bytes matched
across the four rounds; draft proposal and acceptance counts also matched.

| Mode | Long answer (s) | Follow-up (s) | Pair (s) | Follow-up cached tokens |
| --- | ---: | ---: | ---: | ---: |
| OFF, round 1 | 38.712 | 7.879 | 46.591 | 4,064 |
| ON, round 2 | 38.745 | 1.591 | 40.336 | 5,184 |
| ON, round 3 | 38.737 | 1.590 | 40.327 | 5,184 |
| OFF, round 4 | 38.710 | 7.887 | 46.596 | 4,064 |

Mean pair latency fell from 46.594 to 40.331 seconds (13.4%); follow-up latency
fell 79.8%. The long answer added 0.030 seconds (0.08%), too small for a broad
throughput claim from these four rounds. Each enabled long answer published
nine generated checkpoints. This workload demonstrates reuse of a long answer;
short outputs or decode cycles that miss aligned page boundaries may benefit
less or not at all.

The near-limit run used a 99,481-token cold prompt and produced the same
1,171-token answer byte for byte in 897.359 seconds (873.254 seconds prefill,
24.094 seconds decode). Under host memory pressure, the governor reclaimed
the cached states before the follow-up. That follow-up therefore re-prefilled
its 100,685-token prompt, taking 889.175 seconds with zero cached tokens. All
three retrieved codes were correct, and the answer bytes matched the short
fixture. Across both requests, 5-second samples recorded peaks of 23.945 GiB
governed memory and 23.518 GiB native physical footprint, with host available
memory as low as 1.862 GiB. Pressure reached `warning`; there were 37 refused
reservations but no request failures. Swap stayed at 243.88 MiB. ANE remained
active without reruns. This is a limitation of caching at near-capacity host
pressure: the 24 GiB budget permits the request, but does not promise that its
reusable states remain resident. The 4K measurements above must not be read as
a near-limit speedup claim.

The final build (`src-6bebb4632dad68b23e48d32c05e551939b988e94c3eeaac2ec1ff037ebcd947b`)
was deployed through the existing LaunchAgent on port 1234. Its 4K production
smoke test published nine generated checkpoints and restored 5,184 tokens for
the correct follow-up in 1.591 seconds. BF16 KV/state, 24 GiB, ANE split prefill,
the 102,265-token plan and ten-minute idle release remain configured. A smaller
1,023-token prompt with a 531-token answer also returned correct results but
published no generated checkpoint, illustrating the natural-boundary limitation.

After validation, removed approximately 317 MiB of duplicate candidate/CPU
builds, raw test requests and responses, temporary scripts and logs, unused ANE
calibration programs/records, shader-validation cache and Python bytecode.
The deployed build and its incremental inputs, current ANE program/calibration,
model files, Python environment and active service records remain. This is the
sum of allocated file sizes, not an APFS physical-space measurement. The probe,
regression tests and numerical results are retained in Git.

## Qwen4-35B-A3B follow-up for M2 Max (2026-12-14)

Static review of `65be7237` for Apple8 and DFlash2. These are open hypotheses
in suggested implementation order. No server runs or measurements were made.

1. **Prefill across two chunks.** In `Qwen4ExpTarget::defersCombine`, investigate
   fusing grouped MoE output into the next layer's norm. Use each chunk's
   hidden output view because `Qwen4Steps` shares branch scratch across chunks.
   Preserve PLE, loop, capture and layer-range boundaries.
2. **Decode at small row counts.** Try a combined staged norm specialization
   of `hyper_norm_quarter_row<2048, true, true>` in `hyper_connection.metal`.
   Check register pressure, threadgroup limits and barrier ordering on Apple8.
   Retain the separate combine path in `HyperConnection::addNorm` as a baseline.
3. **Greedy single-lane decode.** Compare pure lookup, draft and mixed proposals
   by expected time per emitted token using `Runtime.cpp` lookup acceptance
   history and step costs. Include repetitive code and low-match prose.
4. **Long prefill.** Explore exact tiled top-512 selection in
   `BlockIndexer::addSelect`. Preserve tie ordering and causal boundaries.
5. **Streamed experts.** Use the ranked warmup as a prior and evaluate separate
   prefill and decode access histories when expert reads cause stalls.
6. **Long decode.** Explore compact QSA lists from tree ranking while preserving
   per-row masks, lane boundaries and the ordering expected by paged attention.
7. **Prefill grouping.** Evaluate group size and partial final chunks against
   expert residency, scratch memory and SSD reads in `QwenTarget::addPrefillLayers`.

For future validation, hold weights and KV precision fixed. Check numerical
parity and greedy outputs before comparing time to first token, prefill rate,
emitted tokens per second and accepted tokens per verification cycle.

### Qwen4 combine and norm experiments (2026-12-16)

Tested items 1 and 2 above against `03915495` on the 30-core M2 Max. The
gateway is back on the original build. The candidate changes the following
two paths without changing the weights, KV format or scratch allocation.

- A grouped MoE can leave its output in each chunk's hidden view for the
  next mix. The producer records that view before the next layer chooses
  its grouping. This matters when the last layer switches back to per-chunk
  experts. Shared branches in multi-chunk commands, tails of 64 rows or
  fewer, range boundaries and intervening stream readers retain the explicit
  combine. Single-chunk execution still permits fusion into the final mix.
- The staged norm can add the branch itself at hidden width 2048 on this
  GPU for 1–7 and 11–22 rows. Both staged pipelines reported 1024 threads
  per threadgroup and 16,528 bytes of static threadgroup memory. The existing
  device and threadgroup barrier orders the previous injection weights'
  reads before their replacement. Eight rows showed alternating fast and
  slow runs, winning only 12 of 24 pairs. Nine and ten rows saved less than
  0.6 µs in the sweep. Keep the separate dispatch for all three sizes.

An isolated GPU probe alternated order over 24 pairs per run, four runs.
At 2048 rows it saved 214–230 µs per combine plus norm (range of paired
medians), at 16 rows 1.72–2.00 µs. Both sizes won all 96 pairs. FP32 streams
and injection weights and BF16 normalized rows matched bit for bit.

#### Full model

Used the same local UD-Q4_K_XL weights and DFlash2 draft, 26 GiB budget,
32 MiB PLE cache, BF16 KV and state, exact cached states, two runtime lanes
and 2048 rows per chunk. Each launch had an isolated cache and one request
at a time. The probe used fresh cache salts, temperature zero, seed 42 and
reasoning off. All prompts had zero cached tokens.

Time to first token in ms from `metrics.request_latency.ttft_ms`, with the
default automatic verify policy. A denotes the baseline, B the candidate.
Each column is a fresh launch, in run order.

| Prompt tokens | A1 | B1 | B2 | A2 |
| ---: | ---: | ---: | ---: | ---: |
| 2080 | 1998.5 | 1981.7 | 1976.2 | 2015.0 |
| 2336 | 2249.7 | 2238.1 | 2238.5 | 2248.6 |
| 4096 | 3854.6 | 3833.4 | 3840.3 | 4091.2 |

The slower B still finished prefill 10–17 ms ahead of the faster A on
these three prompts. At 4096 tokens the candidate reported 1067–1069
prompt tokens/s against 1001–1063 for A. The second baseline slowed down
markedly even on short requests. Host memory pressure often reached
warning. Treat the small prefill improvement as preliminary.

All four runs retrieved the three codes and copied the text exactly. The
automatic policy changed proposal counts and free-form prose even between
the two baselines. The strict comparison flagged these differences. Copy
throughput varied from 125 to 266 tokens/s on the baseline alone. These
runs do not establish a sustained decode speedup.

A separate pair with `--verify-rows all` matched all six raw replies,
token counts, draft proposals, accepted tokens and cycle counts. Each
retrieval accepted 24 tokens in 7 cycles, copy 67 in 5 and prose 58 in 37.
The last baseline status snapshot was stale and initially tripped the
submission check. Its server log recorded six completions. Compared the
saved responses directly and excluded this pair from performance estimates.
The probe now retries stale status snapshots.

For a repeatable output comparison, launch each build separately with
`--verify-rows all`. Run the first command on A and the second on B.

```sh
.venv/bin/python dev/local/qwen4_hyper_probe.py --port 34296 --output build/a.json
.venv/bin/python dev/local/qwen4_hyper_probe.py --port 34296 --output build/b.json --reference build/a.json
```

The normal and bitwise Qwen4 kernel suites passed. With
`MTL_SHADER_VALIDATION=1`, `qwen4-kernels METALLIB --hyper-norm` passed.
The complete instrumented suite stops on both builds at
`block_indexer_select` (1024 threads requested, 640 supported under
instrumentation). The architecture check reports 36,522 production lines
in the unchanged `runtime/engine` directory against its 36,500 budget.

The full default-profile `test-engine-cpu` passed, including 570 engine
tests, 14 simulations and all 5,565 kernel-selection groups. The golden
uses four default lanes. Comparing a two-lane build directly to it gave
4,095 differing groups. The two-lane 2048-row model execution plan test
passed. The probe passed Ruff and the fixed-row responses passed offline
replay with a simulated stale snapshot followed by fresh counters.

### 3. Greedy single-lane proposals (2026-12-16)

Built a private trace executable on top of changes 1 and 2. Alternated
policies on the same loaded model, twice per case, with fresh cache salts.
Draft disabled prompt lookup. Mixed kept DFlash2 and offered the prompt
chain to its tree. Lookup verified the chain alone whenever one existed,
falling back to Draft without a match. The normal policy used lookup alone
for matches of at least eight tokens with eleven or more proposals. The
trace hooks and policy switches stayed out of the runtime sources.

Observed decode cycles for identical code answers, both runs included.
The series generated the next numbered lines up to the 96-token limit.

| Workload | Normal | Draft | Mixed | Lookup |
| --- | ---: | ---: | ---: | ---: |
| Copy 14 numbered lines | 9 / 9 | 16 / 16 | 16 / 16 | 9 / 9 |
| Copy 24 identical lines | 21 / 21 | 15 / 15 | 20 / 20 | 23 / 23 |
| Continue a number series | 17 / 16 | 13 / 13 | 14 / 13 | 25 / 25 |

For a given step shape, estimate ms per emitted token by total cycle wall
time divided by total retained tokens. Pool the four policies, counting
full steps only. These are descriptive costs. The strategies reached
different positions and encountered different expert reads.

| Workload | Draft or mixed, 8 rows | Lookup, 16 rows | Mean retained at 16 rows |
| --- | ---: | ---: | ---: |
| Numbered copy | 15.32 | 7.35 | 15.16 |
| Identical lines | 13.86 | 24.36 | 4.69 |
| Number series | 14.45 | 92.57 | 1.25 |

Only one 16-row lookup step occurred across eight prose replies. The 261
eight-row draft or mixed steps averaged 2.72 tokens. Prose varied even
between the two normal runs. An eight-repeat word-copy prompt elicited
refusals across policies and was excluded from the code comparisons.

The streamed-expert cost line fits at most eight rows for a single lane.
It has no samples for lookup-only steps. Keep the timing comparison
offline and use request-local acceptance for the decision. On the 30-core
Apple8 Qwen4 path under automatic verification, a lookup-only step that
retains fewer than eight tokens lets the mixed tree handle subsequent
8–15 token matches. A longer successful lookup clears that history.
This leaves the shared draft estimates alone.

Repeated lines exposed a second issue. The longest match first pointed at
the prompt's separator, then at a copy only five tokens behind the anchor.
When a match spans at least 32 tokens and its last 32 contain at least
three complete periods, propose one full block aligned to the anchor.
The target still verifies every token. A shorter output budget or thinking
cutoff never gets extended. Sampling, forced chains, constrained requests,
multiple lanes and `--verify-rows all` retain their original policy.

#### Full model checks

Ran the uninstrumented builds separately with automatic verification,
three repetitions each. A includes changes 1 and 2. B adds change 3.
Each row lists ms per decode token in request order, computed as
`predicted_ms / (predicted_n - 1)`. The first token belongs to prefill.

| Case | A cycles | B cycles | A ms/token | B ms/token |
| --- | --- | --- | --- | --- |
| Numbered copy | 9 | 9 | 17.80, 5.78, 7.29 | 22.75, 20.99, 16.68 |
| Identical lines | 21 | 13 | 24.35, 17.65, 28.12 | 29.62, 26.16, 21.77 |
| Same lines capped at 96 tokens | 18 | 12 | 16.93, 36.88, 17.83 | 26.53, 35.75, 31.92 |
| Number series | 16 | 14 | 18.14, 14.29, 23.04 | 45.13, 43.17, 41.86 |
| Prose | 38, 37, 39 | 39, 37, 39 | 61.80, 36.91, 46.49 | 119.82, 107.89, 113.08 |

All six raw choices per code case matched, including the finish reason.
The capped answer was an exact prefix. The six prose replies differed.
All requests had zero cached prompt tokens. Thermal state stayed nominal,
with frequent memory pressure warnings.

Independent launches gave inconsistent throughput even on the unchanged
numbered copy. From ready to the last status, streamed-expert decode read
16.23 GB on A and 11.13 GB on B. Total host work fell from 1.32 s to 0.81 s
while summed GPU resume intervals rose from 26.35 s to 61.15 s.
`MetalBackend` measures each interval from completion of a host step to
the next command buffer's GPU start. These counters do not establish a
cause for the difference.

#### Paired check on one load

To reduce launch variability, toggled only the new decision in a private
build at the first lookup of each request. After one numbered-copy warmup,
ran four adjacent pairs per case, alternating AB and BA. Each request had
a fresh cache salt. Both arms shared the loaded weights and adaptive
history. All 24 choices matched the corresponding baseline choices exactly,
including finish reason and output length. The table gives ms per decode
token and the median of the four paired reductions, `1 - B / A`.

| Case | A ms/token | B ms/token | Median reduction | B faster |
| --- | --- | --- | ---: | ---: |
| Identical lines | 44.48, 33.79, 42.79, 37.01 | 26.09, 19.77, 25.21, 26.82 | 41.2% | 4/4 |
| Capped at 96 | 39.14, 36.45, 46.89, 43.98 | 27.02, 29.88, 30.35, 39.54 | 24.5% | 4/4 |
| Number series | 42.60, 40.13, 37.85, 38.18 | 39.45, 34.17, 34.93, 31.11 | 11.3% | 4/4 |

The identical lines consistently took 21 versus 13 cycles, the capped
version 18 versus 12 and the series 15–16 versus 13–14. Across four pairs
the identical lines read 2.90 versus 1.66 GB of experts. For the series
the reduction was smaller, 2.63 versus 2.32 GB. This supports a local
improvement on these repetitive inputs. The four pairs share one session
and the independent launches varied widely. General throughput and prose
speedups remain unproven.

For the uninstrumented check, run the following on each isolated server
with `--verify-rows auto`, saving each repetition separately. Compare
`choice` for the code cases and the speculation counters separately.
The probe also records streamed-expert reads and host-step timing deltas.
The strict `--reference` check includes identical speculation counters
and is intended for `--verify-rows all`.

```sh
.venv/bin/python dev/local/qwen4_hyper_probe.py --lookup --port 34295 --output build/lookup-a.json
```

The 239-cycle lookup fixture and suffix tests passed on both profiles.
The new tests cover a prompt separator, a broken run, the three-repeat
boundary and the phase of the next token. The two-lane verify budget and
model execution plan tests passed, as did default-profile execution plans,
model execution plans, draft context and model boundary tests. Both probe
modes passed offline response replay with a stale snapshot and retry.

### 5. Streamed experts and GPU resume time (2026-12-16)

Followed up on the resume intervals in experiment 3. On Apple8
`checkHostStepSpin` disables the GPU spin. A load runs on the host while a
separate Metal command buffer computes the already resident experts.
The `resume_ms` interval starts when the host finishes and ends when the
buffer *after* those passes starts. It can include useful GPU work.

A private build captured each buffer's GPU start and end, including the
resident passes. For 5,720 timed expert steps in the normal configuration
(including one warmup, 40 loads per decode cycle), the median resume was
356 µs. From the later of host completion and the end of the resident
passes to the next buffer, the median was 1 µs and p99 was 167 µs.
Maximum resume was 904 µs. This session did not reproduce the earlier
100+ ms spikes.

With the same model loaded and fixed verification, varied prediction and
whether resident passes overlap host work. The numbered copy took nine
cycles and the same 130 output tokens in every run. Each entry lists the
two measurements in ms per decode token. The warmup is excluded.

| Resident passes | Predict next routes | Skip prediction |
| --- | --- | --- |
| Overlap host work | 3.67, 3.68 | 3.57, 3.58 |
| After host work | 4.01, 4.01 | 3.93, 3.96 |

Serializing the passes reduced the numbered copy's summed resume counter
from 191 ms to 39 ms while slowing the request. Keep the existing overlap.
Neither normal run needed an expert on demand, yet the store read 448
and 436 MB predicting routes. These are bytes read through the expert
reader, which can hit the filesystem cache. They do not measure physical
SSD traffic.

#### Pause prediction on consecutive hits

Only enable this policy for the 30-core Apple8 Qwen4-35B-A3B store.
After as many consecutive hit-only decode loads as the model has expert
blocks (40 here), omit next-block routing and speculative reads when
encoding a single-lane decode. Demand loads, recycling, resident passes
and prefill prediction stay in place. A miss, prefill load, shrink or
release clears the count. A graph already encoded still runs its chosen
policy. The runner and encoder share only a relaxed atomic hint for this
decision. A missing slot resets the hit count even when a successful
prefetch has already staged the expert.

#### Paired measurements

One instrumented launch, `--verify-rows all`, 9,017 slots, one request at
a time. Warmed each case once, then ran AB, BA, BA, AB on the same loaded
weights. A always predicted as before. B enabled the pause. Every request
had a fresh cache salt and zero reused prompt tokens. All 24 measured
replies matched their warmup choices and speculation counters. All routed
experts were resident on the measured requests. Time is ms per decode
token, with the median paired reduction. Read volume is mean MB per
request for decode alone.

| Case | A ms/token | B ms/token | Reduction | A MB | B MB |
| --- | --- | --- | ---: | ---: | ---: |
| Numbered copy | 3.684, 3.692, 3.694, 3.701 | 3.588, 3.600, 3.645, 3.638 | 2.1% | 423.6 | 22.8 |
| Identical lines | 8.490, 8.519, 8.481, 8.555 | 8.308, 8.282, 8.334, 8.337 | 2.3% | 731.0 | 19.9 |
| Prose | 15.616, 15.647, 15.690, 15.624 | 14.409, 14.374, 14.549, 14.381 | 7.8% | 875.9 | 18.2 |

B was faster on all 12 pairs and reduced decode read volume by 94.6–97.9%.
The gain applies to warm routes. Under automatic verification, a separate
uninstrumented launch passed all six lookup probe checks including the
length limit. The four code choices matched experiment 3. Free-form prose
again varied. The first numbered copy needed 203 experts and read 882 MB,
so the warm results give no estimate for a changing working set.

The instrumented launch had nine resume intervals above 100 ms during
startup. Median host work for those steps took 1.05 ms. The resident
buffer's Metal `kernelStartTime` to `kernelEndTime` interval took 116.8 ms
at the median. From that buffer's GPU end to the next GPU start took
about 1 µs. The longest resume among 24,120 timed expert steps in the
41-step serving commands was 4.78 ms. The earlier serving spikes remain
unexplained. This change targets redundant reads.

For a per-build check, launch each binary with fixed verification and
run one command on each. The unsuffixed cases are warmups. Compare
`expert_decode.read_bytes`, `read` and `prefetched` alongside timings for
the numbered repetitions. The public probe does not toggle the runtime
policy inside a server.

```sh
.venv/bin/python dev/local/qwen4_hyper_probe.py --expert-repeats 4 --port 34301 --output build/expert-a.json
.venv/bin/python dev/local/qwen4_hyper_probe.py --expert-repeats 4 --port 34301 --output build/expert-b.json --reference build/expert-a.json
```

The two-lane Metal expert-store suite passed. The focused test also
checked shrink, release and restore, including bitwise output comparison
with resident weights. The default-profile store and factory compiled.
Ruff and offline replay of all three probe modes passed.

### 4. Exact Top-512 selection in sparse prefill (2026-12-16)

On the 30-core Apple8 path, use the tiled selector for Top-512 with at
least 256 rows per score batch and at most 32,768 complete blocks through
the end of the sequence. A short final batch keeps the original selector.
Prepare both pipelines at startup. The existing score kernel, decode tree
selection policy and attention block lists stay in place.

The new selector scans four contiguous FP32 scores per thread with 256
threads per row. Each of the 256 histogram bins has four copies to spread
updates from equal scores. The passes inspect 8, 8, 8 and 7 bits, covering
the same 31 non-sign bits as the original selection. A packed load allows
a score view aligned only to a float. A scalar tail reads the final zero
to three scores up to the row's own causal boundary. The kernels share
the bitmap writer, including earlier-block precedence on ties, the tail
bit and clearing the padding read by attention. Static threadgroup memory
fell from 24,720 to 4,144 bytes.

A scalar four-pass prototype slowed down near 32,768 blocks. Loading
four scores at a time recovered the loss. A batch of 16 rows still lost
at longer histories, hence the small-batch fallback. Keep histories past
the measured range on the original path as well.

#### Selection timings

Compare the two selectors on identical scores, excluding scoring and
attention. Alternate order after two warmups, time four dispatches per
GPU command, and compare the full output buffers on the first warmup and
last sample. All checked bitmaps matched. Test five distributions of
nonnegative scores including zeros, narrow clusters, 16-way ties, a mix
of zeros and scores below five, and random finite FP32 bit patterns.

| Rows | Complete blocks at batch end | Faster pairs | Faster medians |
| --- | --- | ---: | ---: |
| 256 and 2048 | 513, 514, 520, 544, 573, 576, 640, 704 | 1280/1280 | 80/80 |
| 256 | 768, 1024, 1536, 2048, 4096, 8192, 16384, 32768 | 640/640 | 40/40 |
| 512, 1024 and 2048 | 8192, 16384, 32768 | 446/450 | 45/45 |

The four losses were at 512 rows and 32,768 blocks with integer scores
from 0 to 15. A separate repeat there won 24/24. At 65,536 blocks an
early scratch cap reduced the requested 256 rows to 128. With the full
256 rows, the mixed and integer distributions regressed by 1.2% and 6.6%
respectively, losing all 16 pairs each. This sets the upper guard.

Median GPU time in microseconds for one 2048-row dispatch on the mixed
distribution (24 pairs through 8192 blocks, 10 pairs beyond that).

| Blocks | 768 | 1024 | 1536 | 2048 | 4096 | 8192 | 16384 | 32768 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Original | 281.1 | 541.3 | 582.5 | 611.4 | 778.2 | 1093.6 | 1723.4 | 2924.6 |
| Tiled | 48.9 | 86.0 | 113.0 | 131.3 | 220.7 | 410.8 | 867.4 | 2029.2 |

The focused `--qsa-tiled` test passed with Metal shader validation.
It compares against a CPU sort by descending score then ascending block,
including equal scores, a nonzero row offset, a float-aligned score view,
poisoned future scores and untouched padding. Dispatch tests cover the
32,768/32,769 boundary and a short final batch. Both the ordinary and
bitwise Qwen4 kernel suites passed without instrumentation. The default
profile also passed the model execution plan tests.

#### Full model

One fresh launch per build with local-26G, two lanes, 2048 prefill rows
and `--verify-rows all`. The baseline includes the earlier experiments.
The candidate ran before tightening the upper guard. These requests
reached at most 4096 blocks, so the guard change preserves their dispatch.

```sh
.venv/bin/python dev/local/qwen4_hyper_probe.py --qsa --port 34303 --output build/qsa-a.json
.venv/bin/python dev/local/qwen4_hyper_probe.py --qsa --port 34303 --output build/qsa-b.json --reference build/qsa-a.json
```

| Prompt tokens | Baseline TTFT (ms) | Candidate TTFT (ms) | Retrieval on both |
| ---: | ---: | ---: | --- |
| 2080 | 2003.4 | 1983.3 | Pass, 32-row fallback control |
| 2336 | 2233.6 | 2231.1 | Pass |
| 4096 | 3839.4 | 3823.6 | Pass |
| 8192 | 7763.7 | 7755.9 | Pass |
| 16384 | 15886.2 | 15753.7 | Fail, both returned `[]` |

All six raw choices including warmup matched, as did token counts and
speculation counters. Neither run reused prompt tokens, restarted or
created pipelines during serving. Both probes exited with the 16,384-token
retrieval assertion intact. The candidate also reported memory pressure
at that length. Investigate this shared failure separately. The control
moved by 20 ms, more than any successful retrieval on the tiled path.
These single observations do not establish an end-to-end speedup.

### 6. Compact QSA lists for tree decode (2026-12-16)

Tree ranking writes a bitmap and an ancestor mask per row. Paged attention
reads one list per eight-row tile, combining hits from several independent
ranking threadgroups. A direct append from those groups would need a way
to combine equal block IDs, establish ascending order and synchronize
across groups. Keep the existing dispatch boundary and compact the
bitmaps in a single scan on the 30-core Apple8 decode path when the
longest lane's history through its row bound is at most 4096 blocks or
over 8192. Keep the original scan in between (two threads per word),
where savings were small and cold 24K decode regressed in two runs.
Warm both pipelines before serving.

The original 256-thread list builder counts the hits in each thread's
range of words, then rereads those words to emit the list. The new
512-thread variant processes consecutive words in rounds. Each thread
holds the row bits across a prefix sum, using the sum of preceding rounds,
SIMD groups and lanes for its output offset. For short histories, two,
four or eight threads can split a word into disjoint bit ranges. On a
one-row tile the low byte of every listed entry is 1. This shortcut fixed
a small regression in the first prototype at 6144 blocks.

Both variants use the same bounds for the lane, tile, causal history
and list stride. Empty tiles write zero counts. The layout, row masks,
device scratch size and number of dispatches stay unchanged. The function
constant is set explicitly for both pipelines. Prefill and other devices
keep the original scan.

#### List correctness and timing

The CPU reference checks the complete ordered entries, counts, truncation
and untouched guards for both scans. A mixed batch covers one row,
partial tiles, two full tiles and a sparse tile whose last token ends the
1,048,576-token window. The BF16 attention test compares the output of
both list builders bit for bit on two lanes and also checks the scalar
reference. The focused test passed with and without shader validation.

```sh
MTL_SHADER_VALIDATION=1 "$BUILD/engine-tests/paged-attention-plan" "$BUILD/engine-tests/production-and-test.metallib" --block-lists
```

The full paged attention suite passed before the one-row shortcut.
Qwen4 kernels (ordinary and bitwise), KV block cache and model execution
plan tests passed. After adding the history guard, the focused checks
above also tested both dispatch boundaries and warming both pipelines.
The repository architecture check still reports 36,522 lines
against a 36,500 budget in the unchanged runtime/engine directory.

For the microbenchmark, use a stride of 4104 list entries and two warmups,
then alternate the order of the two pipelines for 16 pairs. Each GPU
command runs 48 copies of the same dispatch. Compare the entire buffers,
including padding, and all counts at the first warmup and last iteration.
Test independent random sets, sets sharing 400 of 512 blocks and identical
consecutive sets, each with a tail bit. Vary the history from 513 to
262,144 blocks at 15 sizes with 1, 5, 8 or 16 rows in one lane and 8 or
16 rows per lane in two lanes. The padded 8194-word mask stride passed
all comparisons and the compact scan was faster in 4320/4320 pairs.

With 8193 words per mask, repeat the same grid. Also test 2049 words
through 65,536 blocks with one or eight rows in a single lane. Across
these two strides all 348 medians improved, 5564/5568 pairs were faster
and all checked buffers matched. Representative median microseconds per
dispatch at 8193 words, one eight-row lane sharing 400 blocks follow.

| Blocks | 1024 | 2048 | 6144 | 16384 | 32768 | 65536 | 131072 | 262144 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Original | 8.43 | 7.76 | 5.99 | 8.25 | 10.88 | 22.83 | 77.10 | 147.52 |
| Compact | 4.85 | 5.53 | 5.71 | 5.66 | 6.77 | 9.48 | 15.46 | 26.60 |

#### Full model

Compare the build after experiment 4 with the unguarded candidate under
the same local-26G settings with fixed verification. Use fresh cache salts.

```sh
.venv/bin/python dev/local/qwen4_hyper_probe.py --qsa-decode --port 34304 --output build/lists-a.json
.venv/bin/python dev/local/qwen4_hyper_probe.py --qsa-decode --port 34304 --output build/lists-b.json --reference build/lists-a.json
```

Each cell reports elapsed decode milliseconds per token after the first.
The three retrievals returned the expected codes. The continuation cases
ask for an explanation after a vocabulary sample, testing output parity.
The 24,576-token continuation does not test the failed 16,384-token
retrieval from experiment 4.

| Prompt | Output tokens | Verification cycles | Original | Compact |
| --- | ---: | ---: | ---: | ---: |
| Retrieve 2080 | 32 | 7 | 13.229 | 13.003 |
| Retrieve 4096 | 32 | 7 | 11.156 | 10.893 |
| Retrieve 8192 | 32 | 8 | 12.499 | 12.388 |
| Continue 4096 | 96 | 33 | 17.892 | 17.836 |
| Continue 8192 | 96 | 37 | 17.776 | 17.703 |
| Continue 24576 | 96 | 35 | 17.050 | 18.788 |

All seven raw choices including warmup matched exactly, along with the
speculation counters and KV identity. Both builds reported memory pressure
on all six measured requests. For the last request, aggregate expert
resume time rose from 476 to 606 ms. As in experiment 5, this interval
includes GPU work and cannot identify the cause by itself.

Reverse launch order and run only the 24,576-token continuation, first
without reuse and then six times with the same cache salt. Cold decode
again took longer with compact lists (18.930 to 19.425 ms/token). For
the six hits per build, the median went from 17.339 to 16.869 ms/token.
These timings include variable host resume intervals. Neither result
isolates the list builder.

Both builds reused 24,544 tokens on every hit. On each build all six hits
gave the same response, but the cold and cached answers diverged after
246 characters. Verification took 35 cycles cold and 38 cached. Matching
cache states across builds gave identical answers and counters for all
seven requests. Keep the cold-versus-cached comparison failing until
the shared discrepancy is understood. The following probe reproduces
the comparison and saves each response before reporting the failure.

```sh
.venv/bin/python dev/local/qwen4_hyper_probe.py --qsa-cache-repeats 6 --port 34305 --output build/long-a.json
.venv/bin/python dev/local/qwen4_hyper_probe.py --qsa-cache-repeats 6 --port 34305 --output build/long-b.json --reference build/long-a.json
```

#### Guarded build and reproducibility

Run the same seven fresh requests again after restoring the original
list path at 4097–8192 blocks. The first six choices and speculation
counts matched. Decode took 13.086, 11.128 and 12.455 ms/token for the
retrieval cases and 18.022 and 18.052 for the first two continuations.
The final 24,576-token answer diverged after 31 characters, taking 38
cycles. This is a third answer with no prefix reuse, so exclude its time
from the comparison. There were no new pipelines during serving.

The first two runs each processed 51,261 input rows in 17 prefill
batches, with three capture cuts and three state captures. The guarded
run processed the same rows in 16 batches, with two cuts and four state
captures. A capture cut can end a command early when the engine cannot
reserve an internal checkpoint (`Engine.cpp`, `reserveCaptures`). The
totals are for the whole suite and do not prove which request changed or
what caused the different output. The probe now records per-request
deltas for these counters.

Isolate the same continuation with three cold requests per build, using
a new salt for each. Sample the scheduler's cumulative prefill counters
during the requests. The guarded build ran first.

| Build | Prefill batches by request | Capture cuts / internal captures, total | Verification cycles |
| --- | --- | --- | --- |
| Guarded | 7, 7, 7 | 3 / 0 | 35, 35, 35 |
| Original | 7, 7, 6 | 2 / 1 | 35, 35, 38 |

Every seven-batch case finished with 32 rows after a batch ending at
24,544. Their choices and speculation counters matched the original
35-cycle answer. The last original request went directly from 20,480 to
24,576 rows and reproduced the guarded suite's third answer and counters
exactly. The cold repeat check failed on the original build. Thus both
cold outputs occur without the new list path. These observations link
output drift to prefill boundaries, without proving which computation
diverges. Before changing group size in experiment 7, compare the same
last 4096 rows in one command versus 4064 plus 32, including the state
captured at 24,544 and the first differing logits.

```sh
.venv/bin/python dev/local/qwen4_hyper_probe.py --qsa-cold-repeats 2 --port 34307 --output build/cold.json
```

The list kernel improvement is repeatable. A stable improvement in
end-to-end token latency has not been established. All measurements
above used local test binaries.

### 7. Prefill grouping and exact checkpoints (2026-12-16)

Keep the group size at two chunks while isolating the mismatch above.
Use the same 24,576-token continuation, exact BF16 states and 96 output
tokens. A local diagnostic build copied selected intermediate rows and
the full first-token logits before returning to the host. The copies
and command changes were confined to the test build. Exclude its timings
from speed comparisons.

Compare four runs. The first five 4096-row commands were the same for
the three cold requests. The split was forced only at 24,544. The two
full-chunk controls omitted cache publication and inserted a scratch
GDN checkpoint after 2016 rows of the final chunk to preserve the BF16
scan boundary. They model the compute path of an internal checkpoint.
Only the second request below reused a published state.

| Final prefill | Cached tokens | First-token logits differing from split | Common answer prefix with split, characters |
| --- | ---: | ---: | ---: |
| 4064 rows then 32, cold | 0 | 0 | full |
| Reuse the split, then 32 | 24,544 | 0 | 246 |
| 4096 rows, usual mixer projections | 0 | 248,320 | 31 |
| 4096 rows, GPU mixer projections on last 2048 only | 0 | 248,320 | 31 |

#### Before the checkpoint

At zero-based positions 22,528 and 24,543, the first mixer input
matched exactly. Of 12,352 live columns in the first GDN projection,
657 and 675 differed respectively. All differences were within the
first 7168 columns (5120 on the ANE and 2048 on the CPU for a full
chunk). Ignore the 192 padding columns. At 24,544 the first recurrent
state differed in 156,061 of 524,288 elements. With only the last
chunk's mixer projections on the GPU, both sampled projection rows and
all three sampled GDN layers' checkpoint states and convolution histories
matched the split byte for byte.

The GDN Metal test now checks the 2016-row block scan followed by a
32-row ordinary scan on the 30-core M2 Max. With identical inputs, an
internal checkpoint and a split matched exactly in their BF16 state,
convolution carry, intermediate rows and outputs.

#### After the checkpoint

Even with GPU projections the first tail row's normalized hyper streams
matched but its first mixed row differed in 7 of 2048 elements. The
first-token logits differed by up to 3.204. Moving projections alone
cannot give parity. A separate 32-row synthetic comparison of the loaded
and streamed norms gave identical BF16 normalized rows with and without
a combined branch, with small differences in FP32 injection weights.

The M2 sparse attention test now checks the 2048-row and 2016 + 32
paths against the same KV pages, QSA masks and staged inputs. It checks
both 128-tile dispatches, exact prefix agreement, a scalar reference,
tail accuracy and exact repeatability of the tail. With the test masks
at 24,576 tokens, 92,770 of 131,072 tail elements differed, maximum
absolute error 0.0009765625. A full chunk used one history split per tile
and the tail used 32. A diagnostic override of just that split count to
one gave zero differences. This isolates an attention effect on fixed
inputs. The full model already differs before its first attention layer.

#### Cold split versus prefix reuse

The split, full-chunk control with the usual projections, and cached
request reproduced the three distinct choices from experiment 6.
Tracing a second split and its hit gave the same two choices again.
Both requests selected the same initial token from identical FP32
logits. All 2,359,296 bytes of the draft window also matched. Yet the
K and V rings of all five draft layers differed. The first two verify
trees and their anchor logits matched. At position 24,584 the third
tree had four different token IDs in eight rows. The anchor logits
differed by up to 0.316, with the same argmax. The visible text diverged
later.

In `DFlashDraft::addContextPrefill`, the draft projects BF16 hidden
rows to K and V and also stores a compressed copy of the rows. In
`addContextRebuild`, it projects rows decoded from that copy. The window
uses four bits per element and an FP16 scale and minimum per 64 values.
Exact recurrent state caching leaves this draft representation unchanged.

Run two further controls on fresh isolated servers. Each run used the
same split and one hit at 24,544. Both kept the target weights, BF16 KV
and state formats fixed.

| Draft context used for projection | Cold / hit cycles | Cold / hit accepted proposals | Same choice as original cold split |
| --- | ---: | ---: | --- |
| Usual prefill and restore | 35 / 38 | 61 / 58 | yes / no |
| Reload the compressed window after each store | 31 / 31 | 64 / 64 | no / no |
| Restore the original BF16 projection inputs | 35 / 35 | 61 / 61 | yes / yes |

For the last control, copy the normalized draft rows at positions
[22,496, 24,544) before the KV projection into a separate 8 MiB test
buffer. Use those rows instead of the decompressed rows at rebuild.
The five layers' draft rings, stored window, initial logits, and each
cycle's input tokens, lane layout, tree, final hidden rows and anchor
logits matched the original cold split byte for byte across all 187
files, as did the 96-token response and speculation counters. The
compressed round trip also matched across cold and hit (167 files),
but changed the original answer. Exclude its lower cycle count as a
speedup.

The BF16 control held a single checkpoint in memory. It did not change
the persistent format or test eviction, concurrent requests or generation
checkpoints. A BF16 window replacing the 2.25 MiB compressed one would
add 5.75 MiB per window for this draft. Account for this in state admission
and cache identity before evaluating it as a runtime option. More memory
can itself change the prefill boundary. Keep grouping and cache formats
unchanged until both sources of drift are addressed. The local probe
compares every hit with the cold request and later hits with the first
hit, including the reused token count between hits.

The local two-lane 2048-row GDN Metal test, paged attention CPU plans
and Metal `--block-lists` checks passed. The diagnostic overrides above
were only used in isolated builds.

#### Opt-in BF16 draft windows on Qwen4 (2026-12-16)

Set `SPLASH_LOCAL_BF16_DRAFT_WINDOW=1` in the environment of the isolated
Qwen4 engine before startup to store the original BF16 context rows.
The default remains Q4. This option controls only the draft window.
`--cached-states exact` independently controls the target recurrent state.
The model descriptor selects the format once. The same selection applies
to the planner, prefill, internal checkpoints, accepted decode paths,
restore and the cache namespace. The existing Q4 cache keys are preserved.

On the 2048-wide draft with a 2048-token window, the runtime reported the
following sizes in MiB. A cached state includes a target cell as well as
the window. Staging is a separate buffer when the disk tier runs.

| Allocation | Q4 | BF16 |
| --- | ---: | ---: |
| One draft window | 2.25 | 8 |
| One lane | 75.375 | 81.125 |
| One continuation state | 33.8125 | 39.5625 |
| Disk staging buffer | 33.8125 | 39.5625 |
| Two warm lanes at startup | 150.75 | 162.25 |

Tested with the same 26 GiB limit, original weights, BF16 KV and target
state, exact cached states, two lanes, 2048 prefill rows, 32 MiB PLE cache,
32 GiB persistent cache and `--verify-rows all`. No diagnostic tensor copies
or forced prefill cuts were active. Both initial cold requests took seven
prefill batches and one cut. Both produced the same 96-token answer to the
24,576-token continuation. Both formats used the same cache root and salt.
They opened different namespaces. Q4 started cold after BF16.

With BF16, the cold request, six serial hits and three more hits after a
restart all reproduced the original split answer, 233 proposals, 61
accepted and 35 cycles. On restart the first request recovered 24,544
tokens from disk, then processed the remaining 32. Two subsequent restarts
also preserved that answer and the counters. Q4's six hits took 38 cycles
and diverged after 246 characters. After restart Q4 took 35 cycles and
diverged after 189 characters. Equal cycle counts alone cannot establish
parity.

For a latency comparison, cap generation at 32 tokens and run Q4 first,
then BF16. Each process first restored the full-length case from disk,
then served eight serial hits. All 16 short choices matched, with 64
proposals, 21 accepted and 11 cycles. The table reports medians.

| Draft window | First token, ms | Decode for 32 tokens, ms |
| --- | ---: | ---: |
| Q4 | 133.18 | 469.39 |
| BF16 | 133.87 | 469.46 |

This comparison shows no measurable speed advantage. The longer answers
differed across formats, so their times cannot establish a speedup.

#### Two-lane cache hits

On fresh launches, restore from disk, take a serial hit, run three pairs
of identical simultaneous requests and take another serial hit per format.
Each request reused 24,544 tokens and generated 96. Each pair shared 29–36
two-lane decode batches. All six concurrent responses per format differed
from that format's serial hit, including both lanes in each pair. The
serial hit after the pairs matched the one before them. No engine restarted.
BF16 resolves the observed serial restore mismatch for this split. The
two-lane discrepancy occurs with both window formats. Keep the option
off by default. The follow-up below traces the first differences with
the prefix and accepted path held fixed.

The probe saves replies and paired batch counts before failing on a
mismatch. To run it on an isolated two-lane server with a fresh salt, use

```sh
.venv/bin/python dev/local/qwen4_hyper_probe.py --port 34308 --qsa-cache-repeats 2 --qsa-cache-pairs 3 --output build/window-pairs.json
```

#### Decode buffer bounds on Apple7 and Apple8

The resource tests exposed a separate issue during three-lane warmup.
For a 48-row projection with 2048 BF16 inputs, the arena provided 196,608
bytes. The MMA prefill kernel needed 262,144 bytes. The same rounding
problem occurs when 96 rows would expand to 128. Decode now uses the
staged kernel at 33–48 and 65–96 rows and retains the MMA prefill option
at 49–64 and 97–128 rows. Prefill and the two-lane measurements above
are unchanged. The execution plan tests check both sides of each boundary.

The profiling tools now use the requested lane count for expert staging
and reserve a cached continuation alongside a live lane. Compare the
tools with a GPU-only server. On this M2 Max, enabling the Neural Engine
added 260,096,000 bytes to the test model's arenas. The resource test
checks both planners one byte below the threshold for loading all experts.
It compares planned bytes before the server borrows idle KV memory.

#### Keeping two concurrent cache hits consistent with serial hits (2026-12-16)

Use the same restored prefix for each comparison. The lighthouse question
has 24,576 prompt tokens and the camera question 24,575. Both reuse 24,544
tokens and generate 96 at temperature zero with `--verify-rows all`.
Compare each answer with its own serial hit on that launch, including the
complete choice, token counts, draft proposals, acceptances and cycles.

**Expert grouping.** With identical questions, the first divergent layer
had matching FFN inputs, expert IDs and routing weights. Every changed
routed output there belonged to an expert with at most two rows in the
serial step and more than two in the pair. The column and staged MMA
kernels round differently. The two-lane K-quant M8 path now counts each
lane separately and splits a tile only when pooling changes that choice.
It uses the existing descriptor allocation when it covers one tile per
routed row. Single-lane grouping and prefill keep their previous behavior.

With this change the identical-question test matched all 12 concurrent
choices across the two draft window formats. A separate diagnostic build
compared 44 overlapping lane steps, 352 verify rows and 87,408,640 target
logits bit for bit. Tokens, trees, hidden states, logits and retained masks
all matched. Timings below exclude tensor tracing.

**Draft vocabulary.** The two questions exposed a second issue. Before
either fix, all four concurrent answers in the BF16 control differed.
After the expert fix, 11 of 12 matched. One differed after 464 of 465
characters. At position 24,661 the draft hidden states still matched
but extra candidates appeared. At 24,663 the last two verify rows changed.
The other request's 64-token window had widened the shared vocabulary.
The head now computes the columns needed by the batch once, and each
lane selects its top 16 from the tokens it would consider alone. The
last shard handles the trailing range of a restricted lane.

The Metal tests cover expert row splits of 1+3, 3+1 and 2+2, both orders
of restricted and unrestricted lanes, a compact and a whole head, tied
scores, padding and the last vocabulary token.

To exercise both schedules on an isolated server, run

```sh
.venv/bin/python dev/local/qwen4_hyper_probe.py --port 34315 --qsa-cache-repeats 2 --qsa-cache-pairs 8 --qsa-cache-mixed --output build/mixed-pairs.json
```

The probe alternates serial and parallel order and delays the camera
request by 46 ms in half the parallel rounds. Its time includes that
delay. It reports a pair with zero two-lane batches as a failed overlap
check. It also checks cold versus restored answers separately and saves
results before reporting mismatches. A fresh salt can give a different
prefill split from the restored prefix used for these measurements.

**Memory budget and overlap.** At 26 GiB the server often paused growth
while admitting the second request. Only seven of eight Q4 pairs and one
of eight BF16 pairs had any two-lane decode. Those 16 overlapping answers
matched serial. Across all eight submissions per format, including the
serialized ones, throughput relative to serial was 1.13× for Q4 and 0.99×
for BF16. A Q4 pair sharing just one decode batch took 3.51 s against
3.17 s serial. Keep the admission checks enabled.

At 25 GiB, the original binary and the patched one produced the same
serial Q4 choices and speculation counters from the same disk cache.
All four responses in the original binary's two overlapping pairs differed
from serial. The table compares the patched binary with its own serial
requests. Each round generates 192 tokens in total. Times are medians
of eight wall-clock measurements. Throughput divides all generated tokens
by the total time across the eight rounds.

| Draft window | Matching paired answers | Paired batches per round | Serial seconds | Paired seconds | Serial tok/s | Paired tok/s | Throughput ratio |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Q4 | 16/16 | 30–32 | 3.051 | 2.508 | 62.68 | 76.41 | 1.219× |
| BF16 | 16/16 | 32–33 | 3.098 | 2.532 | 61.83 | 75.88 | 1.227× |

Every 25 GiB round completed faster in parallel. Ratios ranged from
1.190× to 1.230× for Q4 and 1.208× to 1.264× for BF16. The engine
remained healthy with no restart, and all end-of-round pressure and
thermal snapshots were normal and nominal. These are aggregate throughput
ratios for two warm requests on this M2 Max. The original concurrent
outputs differed, so their times cannot measure the speed of the patch.
The results do not establish a single-request latency improvement or
parity for automatic verify budgets, sampling or larger batches.

**Remaining difference.** The six-batch cold prefill with no capture
cuts diverged from a cache hit after 85 characters even with BF16.
For Q4, the lighthouse request took 38 cycles cold, 37 on the in-memory
hit and 36 after restoring from disk. The two binaries agreed on the
disk-restored serial reference. Keep the draft window default at Q4.
The next experiment compares that state before and after serialization.

### 8. Matching RAM and disk restores on Qwen4 (2026-12-16)

The gateway's active Splash 1.8.2 launcher for Qwen4 now passes
`--max-memory 25G`. The running engine reported a limit of 26,843,545,600
bytes and a maximum context of 262,144 tokens. The deployed binary stayed
at `03915495`. The cache changes below ran only on the isolated build.

For the lighthouse continuation above, hold the 24,544-token checkpoint
fixed within each comparison. The Q4 checkpoint held 33,095,680 bytes
of target state and a 2,359,296-byte draft window. Both matched at
capture, publication, RAM restore, disk read and final restore. The whole
35,454,976-byte slot matched the concatenated buffers. The five layers'
draft K/V rings and initial logits also matched between the two restores.

The first different target output arose when a request finished a
32-token KV page. With six prefill batches it appeared at position 24,576
in the first attention layer, with equal inputs and identical selected
block masks. Forcing a split at 24,544 moved the first different target
output to 24,608. On a RAM hit the writer had exchanged a newly computed
page for a cached page with the same tokens. The other request had used
a different prefill split or verify tree. After restart those extra pages
were absent. The disk restore recovered 767 prefix pages.

Keep the writer's pages in a diagnostic build and compare with the
original disk restore. For each run compare the final draft window,
five K/V rings, initial logits and every step's input tokens, tree,
final hidden rows and anchor logits. All files in both runs matched.

| Cold prefill | Original RAM cycles | Disk cycles | Writer keeps pages, RAM cycles | Matching files |
| --- | ---: | ---: | ---: | ---: |
| Six batches, internal capture | 37 | 36 | 36 | 156/156 |
| Seven batches, split at 24,544 | 38 | 35 | 35 | 152/152 |

For Qwen4-35B-A3B with exact cached states on Apple GPU family 8, a
resident request now shares a completed page only if the full K/V,
scales and pooled keys match byte for byte. This check runs only on a
candidate swap. A different page stays with its writer until release,
which can increase memory use while the request runs. Spill-mode writers
keep the existing policy. The on-disk format is unchanged.

**Validation at 25 GiB.** The build without tracing ran each draft format
with two lanes, 2,048 prefill rows and `--verify-rows all`. For each format,
two RAM hits, the first hit after restart and two further hits agreed on
the complete answer, token counts and speculation counters. The first
request after restart read all 24,544 reused tokens from disk. Q4 also
matched the original disk reference. Each request generated 96 tokens.

| Draft window | Drafted | Accepted | Cycles | Mixed paired answers matching serial | Paired batches per round | Aggregate paired / serial throughput | Range across four rounds |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Q4 | 243 | 59 | 36 | 8/8 | 30–32 | 1.266× | 1.008–1.798× |
| BF16 | 240 | 61 | 35 | 8/8 | 31–34 | 1.133× | 0.994–1.314× |

Both timing paths used the same build. The spread includes one BF16
round slower than serial. These runs establish agreement for the tested
pairs and cannot isolate the cost or benefit of comparing pages.

**Reproduction.** Run the first command against an isolated server with a
persistent cache. It writes the cache salt and results even when the
cold comparison fails. Restart that server with the same cache and
settings before running the second command.

```sh
.venv/bin/python dev/local/qwen4_hyper_probe.py --port 34319 \
  --qsa-cache-repeats 2 --output build/ram-hits.json

.venv/bin/python dev/local/qwen4_hyper_probe.py --port 34319 \
  --qsa-cache-repeats 2 --qsa-cache-restart \
  --reference build/ram-hits.json --output build/restart-hits.json
```

Replay of the captured responses verified that the restart check rejects
a RAM-only first hit and a changed answer. The first command still reports
a mismatch and exits nonzero on the six-batch cold case. Both formats
took 38 cycles cold and shared only the first 85 characters with their
respective cache hits. The next comparison should trace the cold path and
the restored path across the 24,544-token boundary, holding the draft
format and page-sharing policy fixed.

### 9. Matching cold prefill to prefix replay (2026-12-16)

**First difference.** Hold the new page comparison and the BF16 draft
window fixed. At zero-based position 24,544 the cold request and its
RAM hit produced identical normalized streams. The first layer's mix
differed in 7 of 2,048 values. All 248,320 initial logits differed, by
up to 2.389, despite the same top token. This comparison used the actual
internal checkpoint. The cold request still took 38 cycles against 35
on the hit.

Ending the cold command at 24,544 left the same 32 rows for the final
prefill as on a cache hit. All 770 comparable traces agreed on the live
data. Four packed GDN rows differed only in their 192 padding columns.
The initial logits, draft rings, verify trees, 96-token choice and
speculation counters matched. Both requests proposed 233 tokens and
accepted 61 in 35 cycles. The split changes the cold computation itself.
The new and old cold answers shared 31 characters.

**Scope.** On Apple GPU family 8 with Qwen4-35B-A3B, exact cached states
and the opt-in BF16 draft window, the scheduler ends initial prefill at
the last planned replay point if a command would cross it. An earlier
waiting request can still shorten the command. Replay of generated
history uses the existing policy. The split can add a prefill command,
including on short prompts. A separate persistent namespace prevents
loading a checkpoint produced inside an unsplit command. The Q4 default
keeps its original scheduling and namespace.

**Checks without tracing.** Use the 25 GiB configuration from section 8
with `SPLASH_LOCAL_BF16_DRAFT_WINDOW=1` in the engine environment and
`--verify-rows all`. Each case uses its own cache salt, temperature zero
and 96 output tokens. The test compares the complete choice, token counts
and speculation counters. Only hits should agree on the reused token count.

| Prompt tokens | Reused tokens in RAM | Tail rows | First request after restart |
| ---: | ---: | ---: | --- |
| 130 | 96 | 34 | Recomputed |
| 513 | 480 | 33 | Recomputed |
| 2,048 | 2,016 | 32 | Recomputed |
| 2,080 | 2,048 | 32 | Restored from disk |
| 4,097 | 4,064 | 33 | Restored from disk |
| 8,191 | 8,160 | 31 | Restored from disk |
| 24,576 | 24,544 | 32 | Restored from disk |

The three short prefixes fall below `WriteBehind::kMinimumTokens` for
ordinary points. The strict restart probe flagged zero reuse on those
three. Their recomputed answers and speculation counters matched cold.
For the four longer prefixes the first request read all reused tokens
from disk. The cutoff applies to the prefix, so a 2,048-token prompt
can miss while a 2,080-token prompt hits.

For a different length, add `--qsa-prompt-tokens N` to the first command
in section 8. The restart probe reads the length from the reference.
To measure two questions on the 24,544-token prefix, add
`--qsa-cache-pairs 6 --qsa-cache-mixed` to the restart command. It
alternates question order and serial versus concurrent execution.

**Throughput.** The first run used a fresh cache with the split enabled.
The second added the policy to the persistent namespace and ran alongside
the first directory. Both runs agreed on every cold answer and RAM hit.
The second repeated disk recovery for the four eligible lengths. The
24,576-token cold case took seven prefill batches in each run, up from
six in section 8. Its prompt times were 25.00 s and 24.68 s.

After restart, run six mixed pairs per build, generating 96 tokens per
request. Both questions matched their own serial answers and speculation
counters across builds. All 12 concurrent rounds beat their serial
controls, with 31–33 shared decode batches per round. Seconds are medians.
Throughput uses the total generated tokens divided by total wall time.

| Run | Matching paired answers | Serial seconds | Paired seconds | Serial tok/s | Paired tok/s | Ratio |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| First | 12/12 | 3.066 | 2.555 | 62.39 | 75.05 | 1.203× |
| Separate namespace | 12/12 | 3.134 | 2.601 | 60.92 | 73.80 | 1.211× |
| Combined | 24/24 | 3.122 | 2.587 | 61.65 | 74.42 | 1.207× |

The 1.177–1.256× range measures warm concurrent versus serial throughput
with the same split policy. It gives no speed estimate for the split
itself. Mixed cold prefills, different prefix histories, sampling and
automatic verification budgets remain untested here.

**Engine tests.** The default four-lane suite passed 571/571. Compiling
the same suite with two lanes produced 54 failures with and without
the replay change, with identical failing test names. For example,
`testCacheSaltsShareNothing` expects four requests resident at once.
The added replay test passed in both builds. It checks the generation
prompt offset, a cache hit, the default policy and a prompt without a
reusable page. The runtime resource suite passed, including the new
namespace comparison.
