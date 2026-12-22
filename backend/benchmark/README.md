# Closed-evidence swarm comparison

This optional adapter runs the upstream `startSwarmRun`, agent loops, tools,
Postgres knowledge graph, embeddings, reactions and thesis machinery. It replaces
live search with immutable retained sources and adds a durable provider budget.
It is an adapted closed-evidence experiment, not an unmodified application test.
Normal application behavior is unchanged except correct parsing of boolean
environment variables (`false` must disable search).

Keep company data, policy, decision, credentials, ledgers and results **outside
this public repository**. The adapter never changes another application or
publishes investment conclusions.

```sh
npx --yes pnpm@10.12.1 install --ignore-scripts --frozen-lockfile
node_modules/.bin/tsc -p tsconfig.benchmark.json
node --import tsx --test backend/benchmark/guard.benchmark-test.ts
node --import tsx --test backend/benchmark/chunked-embeddings.benchmark-test.ts
node --import tsx backend/benchmark/run.ts \
  --guard /private/guard.json --evidence /private/evidence/manifest.json \
  --policy /private/policy.json --decision /private/decision.json \
  --agents financial,operational,legal,market,management \
  --output /private/run-one
```

Set `DATABASE_URL` and `RABBITMQ_URL` to isolated local services. The guard's
optional `vertex` binding reads a short-lived bearer token from the named child
environment variable. No key or bearer value belongs in a manifest. Vertex
generation requests use the same Gemini JSON; single-item embedding requests
are adapted to `predict` and back into the SDK response shape. The exact
transport, price reference, model and request limits are manifest-bound.

For the embedding model's smaller input window, the comparison splits embedding
inputs into at most 1,800 UTF-8 bytes without losing or replacing characters.
Each chunk uses the original SDK embedding adapter through the same budget
guard. A byte-weighted mean followed by unit normalization gives the retrieval
vector. This is an explicit retrieval adaptation, not a native full-document
embedding. Every source, agent prompt and report input remains intact. A failed
or malformed chunk stops that retrieval operation instead of quietly using an
empty vector. Historical runs retain their original behavior and receipts.

`GuardConfig` in `provider-guard.ts` is the manifest schema. A cap may be at most
$20; separate comparison arms must have caps whose sum is within the user's
approved total. Reserve the complete configured input window and output ceiling
before **every HTTP attempt**, including SDK retries. Only complete usage
metadata reconciles a reservation. Ambiguous requests retain their full holds.
Unknown network destinations, models, media, grounding and dynamic thinking are
rejected before dispatch. The global fetch guard is tested against the actual
installed Google SDK, ADK one-shot runner and Swarm `AdkRunner`, including a
retry. Request and response artifacts omit transport credentials and are saved
beside the private ledger.

The evidence manifest contains `version:1`, `companyId`, `asOf`, and `sources`
with `id`, `url`, `title`, a relative `path`, and exact UTF-8 `sha256`. Sources
must remain inside that manifest directory. Models receive source lookup/read
tools. New findings need exact source quotations; follow-up findings use the
same checked writing tool. Exact quotation checks do **not** prove entailment.

Five agents and two rounds are supported; the default is a smaller two-agent
test. The optional final memo uses one additional bounded ADK call, not the
application summary service's retry loop. `--skip-memo` omits it. The writer
receives every original source in full; oversized requests stop before a call
rather than silently truncating sources. A separate source-support/quality
review is required.

Completed output directories return saved results without calls. The upstream
loop has no safe partial-run resume; after an interrupted run, inspect receipts
and use an explicitly new directory under the **same campaign ledger**. Budget
holds survive restarts. Do not delete the ledger or treat a lifecycle
`completed` status as a successful investment-research result.

The upstream package references Vitest tests but does not declare that dependency.
`tsconfig.benchmark.json` checks production code and the new Node test file while
excluding those existing unresolved Vitest files. It does not claim the upstream
Vitest suite has run.

For an upstream-sized bounded run, add `--rounds 4 --turns 15 --findings 5 --reactions 8 --theses 8`. These maxima are validated before dispatch and pinned in the run binding; they do not raise the immutable provider ledger cap. Earlier short runs keep their original controls and receipts.
