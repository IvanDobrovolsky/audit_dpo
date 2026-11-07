# Providers, determinism and hard limits

Companion to [`docs/protocol.md`](protocol.md) (§3 judges, §5 determinism, §7 cost), updated 2026-11-06 for the
panel in the pre-analysis plan (PAP) submitted on 2026-11-04: one Claude, one Gemini and one Llama judge. Prices are
per million tokens (input/output). v1.2 prices are OpenRouter list prices on 2026-11-04, as used in the PAP; v1.1
prices, endpoints and model status were checked on 2026-10-03 and 2026-10-04 from provider pages and APIs. Re-check
everything at freeze. **[to verify]** marks anything not yet checked for the new panel. No key, key location or
account detail belongs in this repository.

## 1. Roles, models and routes

Exact model IDs, versions, routes and provider pins are **to pin before freezing** (`docs/protocol.md` §3.1, §10).

| Role | Candidate model | Provider and endpoint | List price | Notes |
|---|---|---|---|---|
| Claude judge | Claude Haiku 5.5 | Anthropic API (Message Batches), or OpenRouter with `only:["anthropic"]` | $0.10/$0.50 | The Anthropic account had **no credit** on 2026-10-04, so Experiment 1 sent Claude through OpenRouter pinned to `anthropic`. Direct Anthropic needs prepaid credit first. Temperature, thinking default, retirement date: [to verify] |
| Gemini judge | Gemini 3.1 Flash-Lite | OpenRouter (a Google AI Studio or Vertex endpoint, §6), or the Gemini API paid tier | $0.25/$1.50 | v1.1 notes: settable temperature (deprecated parameter), thinking only down to MINIMAL, shutdown 2027-05-07 [agent-reported; re-check for the pinned version] |
| Llama judge, candidate a | Llama 3.3 70B Instruct | OpenRouter, one pinned 16-bit provider with seed and logprobs | $0.20/$0.52 | v1.1 pinned `novita/bf16` ($0.135/$0.40 then, 12,288-token context). Current provider and price: [to verify] |
| Llama judge, candidate b | Llama 4 Scout | OpenRouter, one pinned provider | $0.10/$0.30 | Endpoints, precision, seed and logprob support: [to verify] |
| Bracket (workshop; not a judge) | `gpt-4.1-2025-04-14` | OpenAI Batch | unchanged | The labeller's family, by design. Dated snapshot |
| Evaluator of trained models | not chosen (`docs/protocol.md` §10) | | | Must not be a panel model, so not Gemini 3.1 Flash-Lite |
| Literature citer sweep | Google Scholar | SerpAPI, free plan | $0 (§8) | |

The Llama judge is chosen between the two candidates by the Stage 1 judge checks (`docs/protocol.md` §3.1); only the
chosen one runs the census. Llama 3.3 needs the Meta licence accepted on Hugging Face for the pinned tokenizer and
template; the same for Llama 4 Scout is [to verify].

**v1.1 roles (history).** Experiment 1 ran J1–J3; GLM and the evaluator were deferred.

| Role | Model, pin | Provider and endpoint | Why |
|---|---|---|---|
| J1 | Mistral-Small-3.2-24B-Instruct-2506@95a6d26c, BF16 | OpenRouter, `only:["parasail/bf16"]` | The only BF16 endpoint with seed and top-20 logprobs ($0.09/$0.30). Apache-2.0 |
| J2 | `claude-haiku-4-5-20251001` | Planned: Anthropic Message Batches ($0.50/$2.50). Used: synchronously through OpenRouter, provider `anthropic`, $1/$5 | Strongest judge evidence among the v1.1 candidates (RewardBench κ 0.873) |
| J3 | Llama-3.3-70B-Instruct@6f6073b4, BF16 | OpenRouter, `only:["novita/bf16"]`; `coreweave/fp16` for **all** calls only if S0 found a request too long for Novita | The only 16-bit endpoints with seed and logprobs. Novita $0.135/$0.40, 12,288-token context; CoreWeave $0.71/$0.71, 128k |
| J3 alternate | GLM-4.5-Air@a24ceef6 | OpenRouter `novita/bf16`, reasoning off ($0.13/$0.85) | Calibration only; no logprobs |
| Evaluator | `gemini-3.1-flash-lite` (version `3.1-flash-lite-05-2026`) | Gemini API, paid tier with Prepay, Batch ($0.125/$0.75); or OpenRouter (§6) | The only cheap Gemini with a settable temperature |

See [`experiment_01_judge_panel/report.md`](../experiment_01_judge_panel/report.md).

## 2. Rejected options

| Option | Why not |
|---|---|
| SambaNova (Llama host) | Precision undisclosed, speculative decoding, billed in arrears with no cap, ToS §1.5(g) bars publishing benchmarks, about 4× Novita's input price |
| xAI Grok (judge, evaluator) | Closed weights. Logprobs "silently ignored". Retired slugs silently served by grok-4.3. Musk testified "Partly" to distilling OpenAI |
| Other Gemini/Gemma (Gemini judge; v1.1 evaluator) | 2.5 Flash-Lite: Vertex announced its retirement for 2026-10-20. 3.5 Flash-Lite and Flash 3.6+: temperature is ignored. 3.5 Flash: 6× the price. Gemma-4-31B: strong first-position bias (`docs/protocol.md` §3). Vertex: same price as the Gemini API, no advantage |
| OpenAI on the panel | GPT-4 wrote the UF labels, so under 6/6 it would veto exactly the reversals the study is looking for |
| gpt-4-0613 / GPT-6 Sol as bracket | gpt-4-0613 shuts down 2026-10-23; GPT-6 Sol has no dated snapshot |
| Perplexity | Aliases only, no dated pins; Sonar rerouted to the Agent API |
| Kimi, DeepSeek, GLM-5.x | Documented distillation from, or judging with, the Claude family or the labeller's family (`docs/protocol.md` §3) |
| Mistral-Small-3.2, GLM-4.5-Air | Experiment 1's J1 and v1.1's alternate; not in the PAP panel, so using either is a logged deviation |

## 3. Determinism and availability (to Feb 2027)

| Role | Temperature | Seed | Logprobs | Precision | Availability risk |
|---|---|---|---|---|---|
| Claude judge (Haiku 5.5) | 0.0 [to verify] | none [to verify] | none [to verify] | undisclosed | Retirement date and notice period [to verify]. Haiku 4.5 had ≥ 60 days' notice |
| Gemini judge (3.1 Flash-Lite) | 0 (parameter deprecated, still accepted in Oct 2026) | best effort | [to verify] | undisclosed | Low to medium. Shutdown 2027-05-07 [agent-reported]. Thinking can't be fully off: use MINIMAL with **≥ 256 output tokens**; empty output = INVALID |
| Llama judge (3.3 70B) | 0, always sent (OpenRouter default 0.3; model config 0.6) | yes | top 20 | bf16 at the v1.1 endpoint | Medium. v1.1's `novita/bf16`: 95.7% uptime over one day (2026-10-03); no structured output. Current endpoints [to verify] |
| Llama judge (4 Scout) | 0, always sent | [to verify] | [to verify] | [to verify] | [to verify] |
| Bracket | 0 | beta | top 20 | undisclosed | Low. ≥ 6 months' notice |

Experiment 1's judges, for the record: J1 Mistral (high availability risk, one endpoint), J2 Haiku 4.5 (could retire
by about Dec 2, 2026), J3 Llama 3.3 at `novita/bf16`, GLM without logprobs (`docs/protocol.md` §3.2).

**Every OpenRouter call** pins its route and disables fallbacks: `only`, `allow_fallbacks:false`,
`require_parameters:true`, `quantizations` (open-weight models), `max_price`, `zdr:true`, `data_collection:"deny"`,
compression plugin off, the `X-OpenRouter-Metadata: enabled` header, and an explicit temperature. Form of the block
for the Llama judge (provider and prices to pin):

`{"only":["<provider>/bf16"],"allow_fallbacks":false,"require_parameters":true,"quantizations":["bf16"],"data_collection":"deny","zdr":true,"max_price":{"prompt":<pinned>,"completion":<pinned>}}`

v1.1's frozen block for J1, for reference:
`{"only":["parasail/bf16"],"allow_fallbacks":false,"require_parameters":true,"quantizations":["bf16"],"data_collection":"deny","zdr":true,"max_price":{"prompt":0.09,"completion":0.30}}`

**Every Llama call asserts:**
- logprobs were returned and the first token is the top-1 (proof that decoding was greedy);
- `X-OpenRouter-Metadata` shows one attempt at the pinned provider, with no pipeline stage;
- `prompt_tokens` equals the local render.

Claude and Gemini calls through OpenRouter assert the second item; Gemini calls also assert the echoed model version.
Seeds prove nothing about determinism; the R1 retest measures it.

## 4. Hard limits

**Projected spend for the v1.2 panel** (`docs/protocol.md` §7):
- Calibration: not yet recomputed; re-run the ledger once the pins are set.
- Census: about $75, or about $80 with OpenRouter's 5.5% fee [estimated, not measured; OpenRouter list prices on
  2026-11-04]. Per judge: Claude Haiku 5.5 ≈ $14, Gemini 3.1 Flash-Lite ≈ $34, Llama 3.3 70B ≈ $27 (Llama 4 Scout
  ≈ $13). Gemini thought tokens are not included.

**Three layers.** The ledger trips first, the provider cap is the backstop, and a prepaid deposit with auto-reload
off is the absolute stop.

Caps per provider depend on the routes chosen (`docs/protocol.md` §10). If all three judges go through OpenRouter,
one OpenRouter key limit is the single provider cap; otherwise each direct provider (Anthropic, Google) gets its own
row. The amounts are to set from the new ledger projection and need the team's go-ahead.

| Provider | Ledger cap | Provider cap | Deposit (prepaid, auto-reload off) |
|---|---|---|---|
| OpenRouter (Llama; Claude and Gemini if routed here) | to set | dedicated key, lifetime limit | one top-up |
| Anthropic (only if the Claude judge goes direct) | to set | dedicated workspace, monthly limit | prepaid credits |
| Gemini API (only if the Gemini judge goes direct) | to set | project cap | Prepay |

v1.1's calibration caps, for the old panel, for reference: Anthropic $3.20 ledger / $4 per month; OpenRouter $2.00 /
$2.50 lifetime, $5 deposit; Gemini $0.80 / $1, Prepay $5; total $6.00 ledger, $7.50 provider caps. v1.1's projection
was $4.42 point, $9.84 worst case.

- OpenAI: $0, and its key is not loaded during the calibration. SerpAPI: capped at 35 searches on the free plan.
- Anthropic and Gemini caps reset monthly, so only the ledger caps lifetime spend.
- The census (about $80) is a separate approval from the calibration.

**Ledger guard.** Experiment 1's runner (`experiment_01_judge_panel/run_panel.py`) implements the reservation
ledger and kill file; the calibration dispatcher adds the rest.
1. **State.** `runs/ledger.jsonl` is append-only and holds no secrets (git-ignored); `dpoaudit/budget.yaml` (to be
   written) holds the caps. An approval file from the team member who approves the spend holds {stage, provider, usd,
   manifest_sha256, expiry ≤ 24 h}; a mismatched or expired approval is refused.
2. **Admission.** A stage starts only if spent + 1.15 × its estimate ≤ cap. The estimate is Claude `count_tokens` ×
   1.02, or bytes × the smoke test's maximum tokens per byte × 1.10.
3. **Unit check.** Under a file lock, before each request or batch chunk (≤ $1 worst case each):
   - halt if `runs/KILL` exists;
   - refuse if spent + reserved + worst case > min(cap, approval, live headroom);
   - fsync the reservation, then send.
4. **Reconcile.**
   - Actual usage replaces the reservation; a timeout keeps it.
   - After each session, compare with the provider: OpenRouter `GET /api/v1/key`, SerpAPI `account.json`,
     batch-result usage for the rest.
   - Halt on a difference of more than max($0.05, 5%).
5. **Fail closed.** A missing price, token count, approval or snapshot, or a price above the pin, means refuse.
6. **Halt codes** (never retried, never coded X; logged as HALT in the attempt log):
   - OpenRouter 402 `openrouter_key_limit`;
   - Anthropic 400 "usage limits" or 429 `enforced_spend_limit_reached`;
   - Gemini 402;
   - OpenAI `project_spend_limit_exceeded`;
   - wrong provider in the response metadata.
7. **Kill switch.** `make kill` (planned) writes `runs/KILL` and flushes the ledger. Then cancel open batches
   (Anthropic doesn't bill unprocessed requests), check for leftover processes, and the key owner disables the keys.

**On overrun.**
- **Ledger cap hit:** nothing more is sent; the stage is logged as incomplete until a new approval.
- **Provider cap hit:** run the kill switch and reconcile; fix the bug before resuming.
- **Deposit exhausted:** the provider refuses, so the deposit is the maximum loss. Overshoot is at most one chunk:
  cents on OpenRouter, "slightly over" on Anthropic batches, about 10 minutes of lag on Gemini.

## 5. Keys, data use and output terms

**Key rules.**
1. **Storage and loading.** Keys live in a secret store (OS keychain or a cloud secret manager) or in owner-only
   files (mode 0600) outside the repository, and reach the code at run time through environment variables or the
   secret store. Only the dispatcher reads a key, at call time, for the providers on the run's allow-list; child
   processes get an environment with keys removed.
2. **Never put a key in** argv, URLs, files, logs, exceptions, notebooks or commits.
   - With curl, pass the header on stdin (`-H @-`); a key in argv is visible to `ps`.
   - SerpAPI takes the key only in the URL: never log those URLs, and strip `api_key` from saved JSON.
3. **Redaction.** Allow-list the headers that get logged, so `Authorization`, `x-api-key` and `x-goog-api-key` never
   are. Replace exact key values, with regex backstops (`sk-or-v1-`, `sk-ant-`, `AIza`, `hf_`, `Bearer`). Abort a
   write if a key value survives.
4. **One host per key, no cross-host redirects.** OpenRouter → openrouter.ai; Anthropic → api.anthropic.com; Gemini →
   generativelanguage.googleapis.com; OpenAI → api.openai.com; SerpAPI → serpapi.com; Hugging Face → huggingface.co.
5. **Least privilege.** One dedicated key per provider for this study, with its own spend limit and an expiry date. A
   read-only Hugging Face token. Revoke keys for providers the study does not use.
6. **Leak scan.** Before any commit or upload, search for every key value with `LC_ALL=C grep -arlF` (binary-safe;
   plain grep can skip files it treats as binary).
7. **Automation.** Agents and helper scripts make only free metadata calls; paid calls go only through the
   dispatcher, launched by a team member.

**Data use.** Study data goes only to endpoints that do not train on inputs: RB2 and HS3 are benchmarks, so a
provider that trains on them contaminates future models' scores.

| Provider | Default | Required setting |
|---|---|---|
| OpenRouter | No prompt storage unless opted in; "Use of Inputs/Outputs" (1% discount) off by default; training rules set separately for paid and free models | Keep both opt-ins off; disallow training providers for paid **and** free models; send `data_collection:"deny"` and `zdr:true`; never `:free` variants |
| Anthropic API | No training on inputs or outputs; deleted within 30 days; batch results kept 29 days | No feedback or opt-in programmes |
| Gemini API | Free tier: used to improve Google products, with human review. Paid tier: not used | **Paid tier only**, including never the free Batch for 3.x Flash-Lite; confirm the tier in AI Studio (the API doesn't expose it) |
| OpenAI | No training unless opted in; 30-day abuse logs | Data sharing off |

**Terms on outputs.**
- **Anthropic Commercial Terms D.4:** "Customer may not and must not attempt to (a) access the Services to build a
  competing product or service, including to train competing AI models…". The Claude judge's verdicts decide which
  training labels get flipped, so no checkpoint is released until this is checked.
- **Gemini** forbids using the service to "develop models that compete with the Services". In v1.1 Gemini only
  evaluated, so the risk was low. As a judge, its verdicts now decide which labels get flipped, so this needs the same
  check as D.4 before any checkpoint is released.
- **Llama 3.3** requires a "Llama" name prefix on any distributed model trained on its outputs. Llama 4 Scout's
  licence terms on outputs: [to verify].
- **Mistral Small 3.2** (Experiment 1's J1) is Apache-2.0, with no output restriction.

## 6. Option: Gemini judge through OpenRouter

v1.1 wrote this section for the evaluator; it now applies to the Gemini judge. In October 2026 OpenRouter's public
listing showed `google/gemini-3.1-flash-lite` on Google AI Studio and Google Vertex endpoints, including
**`google-ai-studio/flex` and `google-vertex/global/flex` at $0.125/$0.75**, the same as Google's direct batch price,
plus a `google/gemini-3.1-flash-lite:batch` variant at the same price. Supported parameters: `temperature`, `seed`,
`reasoning`. Whether these endpoints and prices still hold: [to verify]. The PAP's estimate (§4) uses the
$0.25/$1.50 list price; a flex or batch endpoint at half that price would roughly halve the Gemini line, if its
latency suits the census.

**Proposal.** Route the Gemini judge through OpenRouter with one pinned Google endpoint in `only`,
`allow_fallbacks:false`, `data_collection:"deny"` and `zdr:true`.
- Drops the separate Google Prepay setup; one OpenRouter key limit becomes the single hard cap.
- Cost: about +5.5% (OpenRouter's credit fee) against direct Google.
- v1.1's calibration caps for this option (old panel): OpenRouter ledger $2.80, key limit $3.50.

**Conditions**, verified in the smoke test; otherwise use direct Google on the paid tier:
1. The response metadata reports the exact Gemini model version on every call.
2. OpenRouter's data-policy filter keeps the request on a non-training endpoint.
3. Reasoning can be set to minimal, with ≥ 256 output tokens.

## 7. Team checklist before the smoke test

Each item needs sign-off from the team member who owns the account or approves the spend.

- [ ] **Calibration cap.** Approve the cap from the re-run ledger for the v1.2 panel (v1.1 asked for $6.00).
- [ ] **Census cap.** Approve a cap for the census, about $80 [estimated], as a separate approval.
- [ ] **Pins.** Exact model IDs, versions, routes and providers for the Claude, Gemini and Llama judges
      (`docs/protocol.md` §3.1).
- [ ] **OpenRouter.** One top-up, auto top-up off. Card purchases carry a 5.5% fee with a $0.80 minimum (a $5 top-up
      costs $5.80; the fee reaches 5.5% at $14.55), the fee is never refunded, and credits may expire after a year.
      Create a dedicated study key with a lifetime limit equal to the approved cap and an expiry date; lower the
      limits on any other keys; disallow providers that train on data. As of 2026-10-04 OpenRouter had $10 of credit
      with $3.90 used, so the census needs a new top-up.
- [ ] **Anthropic** (direct Claude route only). The account had no credit on 2026-10-04. A non-default workspace with
      a monthly limit and its own key; prepaid credit in place so Message Batches work; auto-reload off. Otherwise the
      Claude judge goes through OpenRouter pinned to `anthropic`, as in Experiment 1.
- [ ] **Google** (direct Gemini route only). Paid tier with **Prepay** (Postpay has no hard stop); a prepaid deposit;
      a project cap; key restricted to the Gemini API; approve the smoke test of temperature 0 and thinking MINIMAL.
- [ ] **Hugging Face.** Accept the licence of the chosen Llama (Llama 3.3; Llama 4 Scout [to verify]) for the pinned
      tokenizer and template; use a read-only token.
- [ ] **Keys.** Set up per §5; `.gitignore` already covers `runs/`, `.env*`, `*.key`, `secrets/`.
- [ ] **Optional, outside the cap.** GPT-4.1's lean toward UF labels, about $3. (v1.1's gpt-4-0613 check lapsed with
      that model's 2026-10-23 shutdown.)
- [ ] **Literature sweep.** Approve up to 35 SerpAPI searches (§8).

## 8. Literature citer sweep (SerpAPI, Google Scholar)

The free plan allows 250 searches a month, at up to 50 an hour; the sweep costs $0.
- **A. Find the clusters: 8 searches.** Quoted-title searches for the 7 seed papers, plus Self-Curation's old title,
  to expose split clusters.
- **B. Cited-by pages: 10–17 searches.** Query `cites=<id>&num=20&filter=0` and page until there is no `next`.
- **Total: 18–25 searches,** hard cap 35. Each later re-check (before Nov 4, in December, before Feb 1) takes 10–14.

Save the raw JSON with each search's `search_metadata.id`, check the counts against Scholar's totals, and merge the
results with the Semantic Scholar lists.

## Sources

Judge-accuracy papers and distillation reports are listed in `docs/protocol.md` (Sources).

| Topic | Source |
|---|---|
| Claude model status and retirements | https://platform.claude.com/docs/en/about-claude/model-deprecations |
| OpenAI deprecations, GPT-4.1, spend limits | https://developers.openai.com/api/docs/deprecations.md; https://developers.openai.com/api/docs/models/gpt-4.1.md; https://developers.openai.com/api/docs/guides/spend-limits.md |
| OpenRouter endpoints, prices, parameters | https://openrouter.ai/api/v1/models; https://openrouter.ai/docs/guides/routing/provider-selection.md |
| v1.2 list prices (2026-11-04) | The submitted pre-analysis plan, §3.3 and §3.5.2, priced on OpenRouter [agent-reported; re-check at freeze] |
| Gemini models, deprecations, pricing, terms | https://ai.google.dev/gemini-api/docs; https://ai.google.dev/gemini-api/terms |
| Mistral API retirements | https://docs.mistral.ai/getting-started/models |
| SambaNova models and pricing | https://docs.sambanova.ai/docs/en/models/sambacloud-models; https://cloud.sambanova.ai/plans/pricing |
| xAI logprobs and slug retirement | https://docs.x.ai/developers/rest-api-reference/inference/chat-completions.md; https://docs.x.ai/developers/migration/may-15-retirement.md |
| xAI distillation testimony | https://techcrunch.com/2026/04/30/elon-musk-testifies-that-xai-trained-grok-on-openai-models/ |
| Perplexity Sonar migration | https://docs.perplexity.ai/docs/agent-api/migrate-from-sonar/overview.md |
| Google Scholar via SerpAPI | https://serpapi.com/google-scholar-api |
