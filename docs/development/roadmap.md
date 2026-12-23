# tentib — Roadmap

> **Open work only**, in the order to do it. An agent can pick up the next item from this
> repo alone. What shipped is in [`../../CHANGELOG.md`](../../CHANGELOG.md); the current
> version, test counts, deps and consumers are in [`state.md`](state.md). The ecosystem map
> at agnosticos `docs/development/planning/integer-native-ml.md` is background, not required.
>
> Some headings carry a release line (1.4.x, 1.5.x, 1.6.x, 1.7.x). Those are the names other
> documents use for these topics. The order on this page is the order of work.

## What tentib is

**tentib** = `bitnet` reversed: the sovereign **integer-native / ternary (1.58-bit)** ML
reference. BitNet b1.58 weights collapse to **{−1, 0, +1}**, so `weight · activation`
becomes **add / subtract / skip, no multiply**. attn11 proved learning is expressible in
an everything-is-i64 language; tentib takes the i64 claim to the **weights themselves**.

Discipline (non-negotiable): **Cyrius-native, no BLAS / libc / autodiff;
finite-difference-gated** (prove the *surrogate*, not the discontinuity); **benchmarked
vs a named reference**; **honest-scale** (b1.58's "matches fp16" is a ≥3B result, so
report the small-scale quality gap, never hide it).

## What it stands on

- **rosnet** (f64 latent tensors + `linear_fwd` / `linear_bwd`), **tyche** (PRNG),
  **akshara** (the byte-vocab tokenizer).
- Latent weights stay f64; only the linear layers are ternary, quantized inside the
  forward. Embeddings, RMSNorm, GELU and the attention core stay f64.

## How a version is cut

- **SemVer under the 1.x freeze** ([`../api.md`](../api.md)): a minor **adds** symbols and
  never changes a frozen signature or semantics; a patch is fixes, docs and pin sweeps.
  Anything that breaks the freeze waits for **2.0.0** (backlog below).
- **Every change** follows [ADR 0002](../adr/0002-hardening-preserves-bits.md): an
  optimization is bit-identical on valid input (golden-dump proven), and guards sit at
  call entry, never inside a kernel loop. New backward code is FD-gated; new kernels are
  bit-identity-gated in the suite and the fuzz harness.
- Bump `VERSION` + the CHANGELOG section, all gates green (`cyrius audit` clean, suite
  and fuzz on both targets), then **the user commits and tags**.
- The ordering below is proposed. Each version is an independently cuttable bite; adjust
  granularity with the maintainer.

```sh
cyrius deps && cyrius test                                     # the suite
CYRIUS_DCE=1 cyrius build tests/tentib.fcyr build/fuzz && ./build/fuzz
cyrius build --aarch64 tests/tentib.tcyr build/test_a64        # then run it under qemu-aarch64
cyrius distlib --all                                           # after any src/ change
./scripts/bench-history.sh                                     # benchmarks, on an idle machine
```

---

## Start here

### 1. Unpack the 2-bit weights in vector registers (1.5.x)

**What is wrong.** `_tmf_simd2` (`src/kernel.cyr`) serves from weights stored 2 bits each,
but it unpacks them one byte at a time through a 256-entry table (`pk_lut`). On the
Raspberry Pi 4 one 768×768 layer at one row takes 3.29 ms, against 350 µs from the 1-byte
(i8) store (9.4×). A cached decode step takes 1.93 ms against 0.810 (2.4×).

The notes in this repo say the fix waits for a byte shuffle in cyrius. **It no longer
waits.** `iv_and`, `iv_or`, `iv_xor`, `iv_shr`, `iv_shl` and `iv_tbl8` shipped in cyrius
6.7.22, and tentib pins 6.7.24.

**Approach.** Keep the artifact's bytes and format version 1. Change only the order of the
activations. A weight row is `Kp = (K + 3) / 4` bytes with four codes each, so reorder the
activation codes once per call into four planes: plane p holds inputs p, p+4, p+8 and so
on, `Kp` bytes long. Fill the padding with 128, the offset of activation 0 (its weight is
0, so it adds nothing). A weight row then unpacks with one shift and four lookups:

```cyrius
iv_shr(hi, src, 4, Kp, 1);               # the high half of every code byte
iv_tbl8(w,          T0, src, Kp);        # weights of plane 0
iv_tbl8(w + Kp,     T1, src, Kp);        # plane 1
iv_tbl8(w + 2 * Kp, T0, hi,  Kp);        # plane 2
iv_tbl8(w + 3 * Kp, T1, hi,  Kp);        # plane 3
```

`T0[i] = map[i & 3]` and `T1[i] = map[(i >> 2) & 3]`, with map 0 → 0, 1 → 1, 2 → 0xFF,
3 → 0. One `iv_dp8` over `4 * Kp` bytes, minus 128 × (the sum of the whole weight row),
is the accumulator. These verbs take an exact count, so there is no scalar tail at any K.
Unpack each row once and dot it with all M activation rows, as the loop does today.

This was chosen over a table-lookup (TL1 / TL2) kernel because that one was also built and
is slower here. The numbers are under "Looked at and not worth it".

**Steps.**
1. Write the new kernel beside `_tmf_simd2`, with `T0` and `T1` as two 16-byte tables.
2. Grow the scratch. `_pk2_store_init` (`src/serial.cyr`) gives `pk_xu8m` T × kf bytes and
   `pk_wrow` kf + 3. The new kernel needs T × 4·Kp bytes for the activations and 5·Kp for the
   row (four planes and the shifted half), with Kp taken at K = kf.
   `_tx_compact_alloc_bytes` must give the same total. The suite (`k2_matches`), the fuzz
   harness and the bench allocate this scratch themselves, as M × K + 16 and K + 16 bytes.
   That is too small now, and nothing would report it, so change those too.
3. Sum the **whole** weight row for the 2-bit store: `_pk_load`'s 2-bit branch counts only
   `k2 < K16` today. Leave `tsimd_pack_w` alone; it is frozen, and its `wsum` covers the
   16-lane span. The suite, the fuzz harness and the bench hand that 16-lane sum straight
   to `_tmf_simd2`, so give them a small whole-row helper.
4. Compare the two kernels at K = 1 to 64 and at the four bench sizes. Then switch over,
   and delete `_tmf_simd2`, `pk_lut` and `_pk_lut_build`, also from the list of internal
   names in `docs/api.md`.

**One test will fail, and should.** The suite pins a compact load at 1,279,464 bytes
(`t151_compact` in `tests/tentib.tcyr`), and `docs/benchmarks.md` quotes that figure. The
larger scratch changes it. Update both on purpose, in the same commit.

**Done when:**
- the new kernel is bit-identical to `ternary_matmul_free_simd` at every K from 1 to 64 and
  M from 1 to 3, and the suite and the fuzz harness pass on x86_64, under qemu-aarch64 and
  on the Pi 4;
- a mutant that swaps `T0` and `T1` fails the suite;
- the golden dump is byte-identical. The tool for it is not in the repo (ADR 0002), so write
  one first and record the unchanged source; the
  [2026-11-09 audit](../audit/2026-11-09-audit.md) lists what it covers;
- `docs/benchmarks.md` shows 768×768 at M = 1 below 3× the i8 time on x86_64 (expect about
  2×, not parity), and a measured figure for the Pi 4.

**Tried** (2026-12-22, busy x86_64 host, so only the ratios count). This kernel was written
twice, separately, in scratch copies. Both were bit-identical; the larger check had no
mismatch over 210 shapes (K 1–70, M 1–3) on x86_64 and under qemu-aarch64, and a planted
table swap failed. At M = 1, from 128 to 768 square, today's kernel took 4.2–8.0× the i8
time and the new one 1.9–2.4×. At 768 square: i8 68–71 µs, today's kernel 555–579 µs, the
new one 148–157 µs. A third copy, written from this page alone when the machine was quieter,
was also bit-identical on both targets and took 65 µs, against 31 for i8 and 249 for today's
kernel (2.1× and 8.1×). It has not run on the Pi 4.

**Needs** nothing else. On x86_64 `iv_tbl8` needs SSSE3, and `iv_dp8` already needs SSE4.1.
The kernel is internal, so it can ride a patch.

### 2. Repair and re-baseline the benchmark record

The maintainer decides when to publish it. Do it after item 1 if both land together, so the
board runs once.

**What is wrong:**
- The 1.5.1 table in `docs/benchmarks.md` prints seven placeholder names (`X86_L128` to
  `X86_LOAD`) where the x86_64 numbers belong. `bench-history.csv` (at the repo root) has
  only Pi 4 rows for 1.5.1, and nothing for 1.5.2.
- The main tables, the README figures and `docs/api.md`'s performance contract are the
  2026-07-06 run. Dated notes carry the later numbers.
- 1.5.2's toolchain move slowed the i8 kernel on x86_64, and no document says so. The same
  source built with cyrius 6.7.18 and 6.7.24, in interleaved pairs on a busy machine
  (2026-12-22): about −3% at 128 square, +11% at 256, +14% at 512, and +14% to +22% at 768.
  So roughly 11 to 22% on layers of 256 and up; take the final figure from the quiet run.

**Why it slowed.** Since cyrius 6.7.19 `iv_dp8` widens with `pmovzxbw` / `pmovsxbw` and
`pmaddwd`, so it is exact for every input. The older `pmaddubsw` could saturate. Ternary
weights never could, so tentib pays for exactness it already had. cyrius measured +13% on
its own kernel.

**First step.** On an idle x86_64 machine run `scripts/bench-history.sh`, then
`BENCH_HOST=pi BENCH_LABEL=rpi4 ./scripts/bench-history.sh`. Replace the July tables instead
of adding another dated note.

**Done when:** `docs/benchmarks.md` holds no `X86_` token, `bench-history.csv` has x86_64
and `rpi4` rows for the same version, the slowdown has its one line, and the README and
`docs/api.md` quote that run.

---

## After that

### 3. Make the 2-bit load public, for hoosh (1.5.x)

**Why.** `_tx_pack_deserialize_compact` (`src/serial.cyr`) loads a model with the 2-bit
store, and `tx_fwd_packed`, `tx_dec_step` and `tx_pack_serialize` already serve from it.
It is internal, so no consumer may call it. hoosh's roadmap names it: adopt it "when tentib
makes it public, as an opt-in for large models". At the bench config the weights drop from
229,376 to 57,344 bytes. It is worth it where memory decides, not speed.

**Approach.** Exposing it is the maintainer's call, in a minor. Add one entry point beside
`tx_pack_deserialize_serving` with the same checks and return codes, and a byte-count query
beside `tx_serve_alloc_bytes` that wraps `_tx_compact_alloc_bytes`. Do not add a flag to
the existing call: [ADR 0004](../adr/0004-serving-only-load-is-a-new-entry-point.md)
settled that a different allocation is a new entry point.

**First step.** Name the two functions with the maintainer, add their rows to
`docs/api.md` with the memory and speed trade, and put the public call behind a switch in
`examples/serve.cyr`.

**Done when:**
- the example serves the bench artifact through the public call with the same digest as the
  i8 path;
- the fuzz harness covers its refusals, and its output is bit-identical to the i8 load's;
- `docs/benchmarks.md` compares it with the i8 path at the four layer sizes and whole-model,
  and states the resident weight memory;
- `dist/tentib.cyr` is regenerated.

**Needs** item 1, so the first public numbers are the good ones. When it ships, tell hoosh:
its roadmap still says the decode costs 2–3× "until cyrius has a vector byte shuffle", and
adopting it there takes a tag bump and the new call.

### 4. Size the Pi 4 target around real ternary models (1.6.x)

**Goal.** A Pi-class figure for a model somebody would use, on the board at hand: a
**Raspberry Pi 4 Model B** (Cortex-A72, 4 × 1.5 GHz, 2 GB, `ssh pi`), for seema. The bench
config is measured already (`docs/benchmarks.md` §6: packed serving 1,241 tok/s, a cached
decode step 1,249 tok/s). Those are toy sizes.

**What was wrong with the old target.** It was a 2B chat model, said to fit 2 GB at 2 bits.
It does not fit and would be too slow (see "Looked at and not worth it"), and no family
model needs that size.

**Approach.** Take the sizes from two published ternary embedding models whose arithmetic is
tentib's: ternary weights with one scale per tensor, and int8 activations by absolute maximum
per token. An embedder has no output head and no decode loop, only one forward over the text.

| | 0.6B | 270M |
|---|---|---|
| layers | 28 | 18 |
| ternary weights | 440.4 M | 100.3 M |
| weights at i8 / 2-bit | 440 MB / 110 MB | 100 MB / 25 MB |
| token table | 151,936 × 1,024 | 262,144 × 640 |
| token table as f64 / fp16 | 1.24 GB / 311 MB | 1.34 GB / 336 MB |
| estimate, one Pi 4 core, i8 kernel | 0.26 s per token | 0.06 s per token |

The linear layers in each block, in → out:
- [0.6B](https://huggingface.co/microsoft/bitnet-embedding-0.6b): 1024→2048, 1024→1024 twice,
  2048→1024, 1024→3072 twice, 3072→1024;
- [270M](https://huggingface.co/microsoft/bitnet-embedding-270m): 640→1024, 640→256 twice,
  1024→640, 640→2048 twice, 2048→640.

The estimates are arithmetic from one measured layer (768×768 in 350 µs, 1.68 billion
multiply-adds per second). They leave out attention, the norms and the token table.

**First step.** Add a bench file with the 270M's shapes and random ternary weights through
`tsimd_pack_w`, and report ms per token for its 18 layers on the board. Speed does not
depend on the weight values, so nothing has to be downloaded.

**Then** split each layer's output rows across the four cores: the kernel is limited by
instructions there, not by memory bandwidth. That needs `thread` in the stdlib list of
`cyrius.cyml` and one scratch buffer per thread.

**Done when:** `docs/benchmarks.md` has a table for both shapes on the Pi 4 with resident
bytes and ms per token, for i8 and 2-bit weights, at one core and at four, with the cost of
starting or handing work to threads on its own line. It names the board (model, CPU, clock,
RAM), the pin, and the f64 path on the same board. The two passages there that promise a 2B
model on 2 GB are corrected.

**Needs** item 1. *Serving* such a model on the board needs more: the artifact stores the
token table as f64, and 1.24 GB of table leaves no room on 2 GB. A smaller table format
comes first. Microsoft stores the table as
[fp16](https://raw.githubusercontent.com/microsoft/BitNet/main/docs/bitnet-embeddings-i2s-guide.md)
and [recommends a 6-bit format](https://github.com/microsoft/BitNet/blob/main/src/README.md).

**Tried.** `tx_*` cannot stand in for these models: it is one block with one attention head,
learned positions and GELU. Only the per-layer kernels carry over.

### 5. Draft a request for a faster integer dot in cyrius

**What is wrong.** On the Pi 4 the i8 kernel does 1.68 billion multiply-adds per second at
768×768, about 1.1 per clock. A 2026
[TU Delft bachelor thesis](https://repository.tudelft.nl/file/File_8b892aee-dc3c-4557-88b5-8a1c241cc43a)
measured a hand-written multiply-add kernel from 2-bit weights on the same core at about 3.4
per clock (11.7 to 12.3 GOPS at 1.8 GHz, N = 1,024 to 4,096, one multiply-add counted as two
operations). The sizes differ, so give both. The gap is in the generated code:
`EMIT_IVEC_DP8` (cyrius `src/backend/aarch64/emit.cyr`) reloads both pointers from the frame
for every 16 bytes and feeds four `smlal` into one accumulator.

**Approach.** Three separate asks:
- **aarch64, the existing `iv_dp8`:** keep the pointers in registers, and use two to four
  accumulators.
- **aarch64, a new signed × signed verb** built on `smull` / `sadalp`. It cannot replace
  `iv_dp8`, whose first operand is unsigned, because base ARMv8.0 has no mixed-sign multiply.
  tentib would then drop its +128 activation offset on aarch64.
- **x86_64, a cheaper form for weights that cannot saturate `pmaddubsw`.** cyrius already
  built and rejected one, splitting `a` into `a & 0x7F` and `a & 0x80` (30.67 µs, slower than
  the exact kernel). Ask for something else, such as a second verb that documents the limit.

It speeds up the i8 path, the 2-bit path and every other `iv_dp8` user together, so it is
worth more on the board than any lookup-table kernel.

**First step.** Write the draft in tentib's [`proposals/`](proposals/) with the two
measurements and one reproducer (a 768×768 layer). Check the newest cyrius source first. The
maintainer files it in cyrius; an agent does not write in that repo.

**Done when:** the proposal is in both repos, with a target that can fail: at least 2
multiply-adds per clock at 768×768 on the Pi 4, with tentib's suite still bit-identical.
Nothing in tentib waits on it.

---

## Maintenance — any patch

- **Toolchain and dep pin sweeps**, by the procedure in `state.md`.
- **Re-prove the GPU tile path on hardware** at the current pin. `/bin/gputern` last returned
  exit 95 (all tiles on the gfx90c, bit-exact) on 2026-07-23. CI covers the host fallback and
  the `--agnos` build, not the device. In the same run, time the tile path against
  `ternary_matmul_free_simd` at one layer size. No such timing exists, and the GPU item below
  waits on it.

---

## Waiting

Each item names what it waits for. Do not start it earlier.

- **Serve a published ternary model through tentib's kernels.** tentib has never run weights
  it did not train, and mneme, daimon and hoosh have no local text embedder.
  - *Waits for* the import, which belongs in anukulana: imports stay out of tentib
    ([ADR 0001](../adr/0001-tentib-scope.md)). Microsoft publishes these models only as GGUF
    files with `I2_S` tensors, and anukulana's reader (`src/gguf.cyr`) refuses that type.
    anukulana's roadmap has the item, "Read the I2_S ternary tensor type in GGUF", with the
    packed layout, and names tentib as its first user. A single projection waits only for
    that. The whole model also needs a head dimension of its own (on rupantara's roadmap; its
    Wq is C × C today), a norm before each projection, int8 activations scaled per token, and
    Qwen's tokenizer in akshara.
  - *Who would ask:* anukulana. mneme names another model in code today (all-MiniLM-L6-v2),
    so which embedder it wants is still open.
  - *tentib's part:* `tsimd_pack_w` and `ternary_matmul_free_simd` are public already. Add one
    example that loads a single projection, packs it and matches a reference product.
  - *Done when* one projection of the real file goes through `ternary_matmul_free_simd`
    bit-identical to `ternary_matmul_free`, and the whole model's vector for a fixed sentence
    matches the reference implementation within a stated cosine distance.
  - *Which model:* the 0.6B. Its base, [Qwen3-0.6B](https://huggingface.co/Qwen/Qwen3-0.6B),
    is Apache-2.0, and the card says MIT. The 270M is about four times cheaper to run but is
    built on Gemma3, whose [terms](https://gemma.ai/resources/terms/) bind derivatives and are
    not mentioned on its card; use it only if the maintainer accepts that.
    [TriLM 99M](https://huggingface.co/SpectraSuite/TriLM_99M_Unpacked) (Apache-2.0) is a weak
    fallback: its paper does not mention quantized activations, so tentib's int8 path would
    change its output by an unmeasured amount.
- **A token table in the artifact (1.4.x).** The byte vocabulary covers byte-level models
  only. A model trained on akshara's BPE needs its tokenizer beside the file today. A new
  flags bit would mark a section that carries one: either akshara's own serialized tables,
  opaque to tentib and checked only for length, or a plain id → bytes table (decode only;
  encode needs the merges).
  - *Waits for* a tentib model trained on akshara's merges that somebody wants served. None
    exists. hoosh would ask; it requires V = 256 until then.
  - *Which form* is a question for that first consumer. Prefer the plain table: a flat table
    is easy to bound, and hoosh has to check it like any other untrusted field.
  - *Gate:* the format doc specifies it, the decoder bounds and checks it like every other
    field, and the fuzz harness's decoder mutations (P10) cover it.
- **GPU ternary kernels via mabda (1.7.x).** Today `ternary_matmul_free_gpu` tiles the
  integer accumulate onto the AGNOS `#82` dispatch (8×8 i32 tiles), which is AGNOS-only. The
  scope is the ternary kernel through mabda (rosnet's GPU bundle is the precedent; also
  ai-hwaccel), then whole-model offload of the seven BitLinears. Integer accumulation is
  associative, so the result must be bit-identical to the CPU kernel on every device.
  - *Waits for* a GPU path in the ML family that beats its CPU path at the same layer size,
    transfers included. None does yet: on the same integrated GPU attn11's kernels are 2–4×
    slower than the CPU and tarka's plain matmuls about 5–20× slower per call. Those are f64
    and f32 kernels; tentib's integer path has not been timed (Maintenance above). No tentib
    workload needs it.
  - *Gate:* device-verified bit-identity at ragged shapes; the no-device fallback contract
    tested on a host (rosnet's `gpu_host` pattern); and a measured win over
    `ternary_matmul_free_simd` at 512 square or larger.
- **A second ARM data point.** A Pi 5 (Cortex-A76, which has `SDOT`) is the only reason to add
  an `SDOT` path, which would keep the current one as the A72's fallback. *Waits until* such a
  board happens to be at hand. Nothing here asks for one.
- **Power.** Unmeasured, since there is no meter on the board. Do not cite "a 2B model at 5–7
  tok/s under ~15 W": agnosticos withdrew it for want of a source.
- **Research watch: the matmul-free token mixer** (Zhu et al., *Scalable MatMul-free Language
  Modeling*, 2024): a ternary recurrence in place of attention. A sibling experiment, not
  committed. *Waits for* the maintainer to want it.

---

## Looked at and not worth it

- **Table-lookup kernels in the TL1 / TL2 shape.** They look attractive on paper and lose
  here. One built from today's cyrius verbs took 250–275 µs at 768 square on x86_64, 3.6–3.9×
  the i8 time, against 148–157 µs for item 1's unpack (2026-12-22, busy host). The vector
  verbs go memory to memory, so the extra widening steps cost more than the multiply they
  save. On this exact Pi core the
  [thesis](https://repository.tudelft.nl/file/File_8b892aee-dc3c-4557-88b5-8a1c241cc43a)
  got only 1.09–1.14× over multiply-add with a tuned lookup kernel, table build included.
  bitnet.cpp itself keeps a lossless 2-bit multiply-add format (`I2_S`)
  ([arXiv:2502.11880](https://arxiv.org/html/2502.11880v1)).
- **Five trits per byte** (≈1.6 bits, a `tpack3` / `tunpack3` codec). It saves 20% of the
  weights over 2 bits and needs a base-3 decode per byte. The intrinsics it waited for exist
  now, but the weights are not the large part: in both models of item 4 the fp16 token table
  is bigger than the 2-bit weights (311 MB against 110, 336 against 25).
- **A 2B chat model on the Pi 4.** At the published
  [2B shape](https://huggingface.co/microsoft/bitnet-b1.58-2B-4T) the f64 token table alone
  (128,256 × 2,560) is 2.63 GB, and 0.66 GB as fp16. At the measured rate the weights give
  about 0.8 tok/s on one core. No consumer asks for it. For scale, a Pi 5 with 8 GB
  [measured 6.43 tok/s](https://learn.adafruit.com/local-llms-on-raspberry-pi/bitnet), with no
  power figure.
- **Batched prefill.** A prompt fed through `tx_dec_step` already costs one full forward over
  it: 2.35 ms for 32 steps against 2.33 ms at the bench config.
- **Vec-LUT** ([arXiv:2512.06443](https://arxiv.org/abs/2512.06443)). Its gain is for many
  tokens in parallel, and tentib's 32-row forward pays only about 7% for 2-bit storage.
- **A matched-recipe quality ablation in tentib** (Adam and a schedule as new `tx_*` entry
  points). attn11 has already run the single-variable test: experiment X022 in its
  `docs/development/experiments.md`, the same model and 2,000 steps, f64 0.254 against ternary
  0.228 bits per byte. Its limits: one seed, 39,488 parameters, a 190-byte corpus the model
  memorizes, f64 activations, only the attention and MLP weights ternary, and attn11 itself
  says it is no general claim. If someone wants the int8-activation half, attn11 is still the
  place, because its trainer has the matched recipe.

## 2.0.0 backlog — breaking changes (collected, not scheduled)

*Waits for* the maintainer to break the 1.x freeze. hoosh is the consumer that would gain:
its roadmap names the kept memory and the one route per process. Take the three items in one
cut, so outputs move once. **Done when** two models of different shapes serve in one process,
and freeing one returns its memory.

- **Model handles instead of module-global state.** Every family (`tx_*`, `blk_*`,
  `ki_*`, `pk_*`) is module-global, so a process holds one model. Every call re-passes
  V, T, C, F, which the 1.1.2 dims guards have to police. Re-calling an `*_init` leaks the
  previous buffers (the bump allocator never frees); a server that reloads models keeps
  every one of another shape it has loaded (hoosh 2.11.0: 802,376 bytes per load at T = 30,
  C = 16; a same-shaped reload has kept nothing since 1.4.0), holds one decode cache, and
  must serialize every call. Outputs land in globals (`tx_logits`, `ki_logits`). An
  arena-owned, freeable handle fixes all four, allows more than one model per process, and
  changes every `tx_*` signature.
- **Compute the STE weight mask in the forward.** `bl_backward_wonly` divides `W/γ` again
  for every weight, and the forward already computed it. Keeping it changes the frozen
  signature (a new entry point in a 1.x minor is the non-breaking alternative).
- **Full-precision numeric constants.** The GELU constant is `0.7978845608`, 10 digits of
  √(2/π) = 0.79788456080286…; every output's bits depend on it, so the exact double
  changes every output.

## Not on this roadmap (scope boundaries, [ADR 0001](../adr/0001-tentib-scope.md))

- **Rotation-PTQ of imported checkpoints** (QuaRot / SpinQuant): quantize-the-import is a
  different technique; it belongs with the Type-3 weight-import reference.
- **Scale claims**: b1.58's parity with fp16 at ≥3B params is cited, not re-demonstrated.

## Small corrections to make

Found on 2026-12-22 in other files of this repo. They can ride any patch.

- **cyrius has a byte lookup and vector shifts** since 6.7.22. `docs/benchmarks.md` (the 1.5.1
  note), `docs/development/state.md` (the 1.5.1 entry and "Next") and the comment above
  `pk_lut` in `src/kernel.cyr` still say it does not. Change them with item 1.
- **`iv_dp8` is no longer `pmaddubsw`.** Since cyrius 6.7.19 it is `pmovzxbw` / `pmovsxbw` +
  `pmaddwd`: exact for every input, SSE4.1. The saturation argument is not needed any more
  (the K ≤ 2²² bound on the i32 sum still is), and "zero multiplies" was never true of the
  instruction. Places: the comments above `tsimd_pack_w` and `ternary_matmul_free_simd` in
  `src/kernel.cyr`, that function's row in `docs/api.md`, the SIMD group's comment in
  `tests/tentib.tcyr`, and `docs/benchmarks.md` §4.
- **The 2B claim** ("on the Pi 4's 2 GB") is in `docs/benchmarks.md` twice: the 1.5.1 note's
  last paragraph and the end of §6. Correct both with item 4.
- **`docs/benchmarks.md` §5** should cite attn11's X022 with the limits listed above.
- **`docs/development/state.md`:** "Next" repeats an older version of this file, and should only
  link here. "Dependencies" says akshara 1.3.1 and cyrius 6.7.18 in its closing paragraph; the
  manifest has 1.3.3 and 6.7.24.
- **`README.md`** gives akshara 1.3.1 in its deps line; the manifest has 1.3.3. `README.md` and
  `CLAUDE.md` describe this file as "1.2.x – 1.x.x"; it is now ordered by what to do next.

## References (for the open work)

- **b1.58**: Ma et al., *The Era of 1-bit LLMs* (2024), arXiv:2402.17764 (the recipe and the
  scaling claims to cite).
- **bitnet.cpp**: Microsoft's CPU inference kernels (TL1 / TL2 / I2_S),
  [arXiv:2502.11880](https://arxiv.org/html/2502.11880v1). Its
  [README](https://github.com/microsoft/BitNet/blob/main/src/README.md) recommends spreading
  one weight unpack over several activation rows, as item 1 does.
- **Ternary kernels on a Pi 4B**: a TU Delft bachelor thesis, June 2026
  ([PDF](https://repository.tudelft.nl/file/File_8b892aee-dc3c-4557-88b5-8a1c241cc43a)).
- **TriLM**: [arXiv:2407.12327](https://arxiv.org/html/2407.12327).
- **STE**: Bengio, Léonard, Courville (2013), arXiv:1308.3432, the surrogate the FD gates
  validate.
- **Scalable MatMul-free LM**: Zhu et al. (2024), arXiv:2406.02528 (the research watch).
- In-repo history:
  [`proposals/2026-06-23-cyrius-integer-simd.md`](proposals/2026-06-23-cyrius-integer-simd.md)
  (the 0.4.1 design, shipped).
