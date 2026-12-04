> **Superseded** by MotionCrossOL `docs/refactor-relay-billing.md`: the site's relay now reserves and settles charges itself and signs every request; this server no longer calls the charges API. Kept for history.

# MotionCrossOL accounts and credits: RigBackend integration plan

Status: **implemented** (2026-12-01). The behaviour is documented in the
[README](../README.md#accounts-and-credits). Section 10 lists what was decided
during implementation; where it differs from the sections above, it applies.
The sections above describe the work as planned.

This server is the **RigBackend** of MotionCrossOL's plan
(`MotionCrossOL/docs/plan.md`, section 9). The website side of that contract is
built: the charges API (`/api/backend/v1/*`), the ledger and the access tokens.
The MotionCross clients already send `auth` in the job header, map the account
error codes, and pass a rig's `charge_id` to the bone-naming requests that
follow it. What is missing here: reserve credits before a charged request is
queued, commit them when the result is delivered, and release them otherwise.

AnyCross (the MotionBackend) has implemented the same contract; see its
`docs/credits_integration_plan.md`. This plan follows it, including the
decisions it made during implementation, and says where this server differs.

**The result protocol changes.** As in AnyCross, a request's whole batch is sent
in one binary frame (3.3), so a result is delivered entirely or not at all. The
website's contract stays as it is; the clients change with this server
(section 4).

## 1. Decisions

| Topic | Decision |
| --- | --- |
| Enforcement | **Env-gated, strict.** With `SKINTOKENS_SITE_URL` and `SKINTOKENS_SERVICE_KEY` set, `/ws/generate` without a valid token is refused with `auth_required`. With neither set, the server does not start unless `SKINTOKENS_BILLING=off`, which turns billing off and checks nothing (dev, self-host, tests). Setting only one of the two, or `off` with either, fails startup. |
| Site unreachable | **Fail closed.** A reserve that times out, cannot connect or gets a 5xx is refused with `code: "billing_unavailable"` and `"busy": true`. Nothing runs uncharged. |
| Operation | `/ws/generate` = `rig`, always. No client field names an operation. |
| Batch | `num_samples` (1 when omitted or `null`). The site checks it against the plan's `max_batch`; `SKINTOKENS_MAX_NUM_SAMPLES` stays the server-wide cap. The price is per request, whatever the batch. |
| Result delivery | **One `done` message and one binary frame per request**, holding all samples, with billing on or off. No client can keep some samples of a request it does not pay for, or pay for a request it got only part of. |
| Commit point | Once that frame has been sent. A request that ends before that is released. |
| Included naming | The site grants it with the rig reservation. This server only returns `charge_id` in the `done` message. It never sends `parent_charge_id`, and ignores one a client sends. |
| Queue priority | **Included.** The reserve answer's `priority` orders both pools' queues. |
| Free endpoints | `/health` and `/limits` stay free and unchecked. |
| Token verification | Done by the site at reserve time. This server neither fetches the JWKS nor verifies tokens. |
| Dependencies | None added: the site client uses `urllib.request` in `asyncio.to_thread`. |

## 2. Configuration

| Variable | Default | Meaning |
| --- | --- | --- |
| `SKINTOKENS_SITE_URL` | unset | MotionCrossOL base URL, e.g. `https://motioncross.example`. Required unless `SKINTOKENS_BILLING=off`. |
| `SKINTOKENS_SERVICE_KEY` | unset | The `rig` backend's service key from the site's `/admin` (shown once). A secret: environment only, never baked into the image or logged. |
| `SKINTOKENS_SITE_TIMEOUT_SEC` | 5 | Per-call timeout for the site (1–60). |
| `SKINTOKENS_CHARGE_HEARTBEAT_SEC` | 300 | Interval between heartbeats on an open reservation (30–1500). The site lets a reservation expire after 30 minutes. |

An empty variable counts as unset. Unlike the other `SKINTOKENS_*` numbers,
which are clamped with a warning, an invalid billing value fails startup. The
URL must be `http` or `https` without credentials, query or fragment; the key
must be printable ASCII without spaces.

`docker-compose.yml` passes all four from the host or a Compose `.env` file as
`${NAME:-}`. `/limits` does not report them.

Paid plans allow up to 4 samples per request. Compose already sets
`SKINTOKENS_MAX_NUM_SAMPLES=4`; a standalone server with billing on needs it
too, or it refuses batches the user's plan allows.

## 3. Design

### 3.1 New module `src/server/billing.py`

The only code that talks to the site. It uses the standard library only, so the
gateway stays free of model imports.

Port AnyCross's `server/billing.py`, which has no AnyCross-specific logic.
Change the environment prefix, the logger (`skintokens.serve`), the
`User-Agent` (`TokenRig`) and the wording of messages that name AnyCross. It
provides:

- `BillingConfig.from_env()`: `None` when billing is off.
- `SiteClient`: `config`, `reserve`, `commit`, `release`, `heartbeat`, sent to
  `{site}/api/backend/v1` with `Authorization: Bearer <service key>`. Redirects
  are not followed, so the key cannot reach another host. Each whole call is
  bounded by the timeout.
- `Billing.reserve(...)`, which returns a `Charge` with a running heartbeat.
  `request_ref` and `idempotency_key` are both the request id.
- `Charge.commit()` / `release()`: only the first one counts. Settling runs in a
  detached task, so a cancelled handler still settles. It is tried once and
  retried 3 times with backoff (1, 2, 4 s).
- Lost reservations: after a timeout, dropped connection, 5xx or unreadable
  answer, the reserve is repeated in the background with the same idempotency
  key and the charge it returns is released. A refused or unresolved connection
  reserved nothing and is not repeated.

Site answers are sorted as follows.

| Kind | Site answers | Client gets | Log |
| --- | --- | --- | --- |
| Account refusal | `auth_required` (401), `insufficient_credits` (402), `batch_limit`, `concurrency_limit` (409), `account_suspended` | that code, `status=rejected` | WARNING |
| Configuration error | `invalid_service_key` (401), `operation_not_allowed` (403), `invalid_input` (400), `idempotency_conflict` (409) | a generic "service unavailable" message, no `busy` | ERROR |
| Outage | timeout, connection error, 5xx, 429, unknown code, unreadable body | `billing_unavailable`, `busy: true` | WARNING |

None of these writes a failure dump.

The site configuration (`version`, `priorities`) is fetched at startup and
refetched in the background when an answer carries a newer `config_version`. At
startup `401 invalid_service_key` fails startup. An unreachable site is only
logged and retried on the next reserve; until a configuration arrives, every
priority ranks 0.

### 3.2 Request lifecycle in `serve.py`

Order inside `ws_generate`; steps marked *new* are skipped with billing off.

1. **Header.** `auth` is removed from the parsed header and from the stored raw
   header, as today. *New:* with billing on, `auth.access_token` is kept in
   `record.auth`, a field that is never logged or dumped. An `auth` that is not
   an object, or whose `access_token` is not a string, is an `InputError`. With
   billing off `auth` is ignored whatever it holds.
2. **Validate** the filename, `GenParams` and output format (unchanged).
3. **Admit** locally (unchanged). A full server is refused before any call to
   the site.
4. *New:* **Reserve** `operation="rig"`, `batch=params.num_samples`, before the
   upload is read. No token: refused with `code: "auth_required"` and the
   message `Sign in to use Rig`, without calling the site. Other refusals follow
   3.1. The request keeps its `admitted` slot during the call, and the upload
   timeout starts after it.
5. *New:* **Heartbeat** until the charge is settled. A failed heartbeat is
   logged and does not fail the request.
6. **Upload, prepare, infer, export** (unchanged, except that the charge's
   priority rank is passed to each `WorkerPool.submit`).
7. **Results.** One `done` message, which gains `charge_id`, then one binary
   frame (3.3).
8. *New:* **Settle:**
   - **Commit** once, immediately after the binary frame was sent and before
     `ws.close()`. The client closes the socket as soon as it has the frame, so a
     failing close must not turn a delivered result into a release.
   - **Release** in every case that ends before that: an upload that is late or
     not binary, an `InputError` from parsing it, a generation failure, a worker
     crash, a cancel message, a disconnect, and server shutdown. The `done`
     message carries no result, so a client that leaves between it and the binary
     frame is not charged.
   - The release happens in the handler's `finally`, after the generation task
     has ended, so a cancelled job keeps its concurrency slot until its worker
     has really stopped it.
   - "Sent" means the server's send call returned. Checked on 2026-12-01 with
     Uvicorn in this server's and AnyCross's Linux images: the send succeeded
     even when the client read half of a frame (up to 32 MiB) and reset the
     connection, so aborting a transfer does not avoid the charge. A test keeps
     this true (7.1). If an upgrade makes such a send fail, commit before the
     binary send starts instead.
9. **Summary log.** The line gains `op=rig charge=<id> credits=<n>
   priority=<p> user=<id> settle=<committed|released|failed>`, or
   `billing=off`, and is written once the charge is settled. The user id is the
   site's opaque UUID.

Error messages gain an optional `code` field. Existing messages are unchanged.

Disconnects need less work than in AnyCross: `_watch_ws_cancellation` already
cancels a queued or running generation when the client leaves. No watcher is
needed during the reserve call: a client that left meanwhile fails the upload
read, which releases the charge. A handler cancelled during the call hands the
reservation to the lost-reservation path.

Invalid files are only detected in `prepare`, after the reserve. This relies on
`InputError` being distinct from server errors; either way the charge is
released.

### 3.3 Result framing

Today each sample is a `done` message followed by its own binary frame. All
samples are already generated before the first one is sent, so sending them
together adds no wait.

```
server -> {"stage": "done", "num_samples": 2, "payload_sizes": [1200, 1350],
           "payload_size": 2550, "format": "rig", "seed": 7, "charge_id": "…", …}
server -> <binary: the payloads joined in sample order>
```

- `payload_sizes` is new and always present: one entry per sample, in sample
  order. `payload_size` is their sum and the frame's length. `sample_index` is
  removed.
- The payloads are joined as they are, with no ZIP or extra header: rig
  payloads are compressed already, and each is a complete file.
- Clients check that the sizes add up to the frame's length, then slice it.
- The format is the same for `rig` and `glb` output, and with billing on or off.
- With one sample the frame is what it is today, so older clients keep working.
  With more they do not: the clients must change with the server (section 4).
- A client's message size limit must cover the whole batch. The bundled client's
  1 GiB limit is enough for 4 samples at the default geometry limits.

### 3.4 Priority queue in `src/server/pool.py`

- `submit(..., priority: int = 0)`.
- Waiters are served in the order `(urgent first, higher rank first, arrival)`.
  `urgent` (a request's export stage) stays ahead of priority: it frees a
  request that has already used its GPU time.
- `_release`, cancellation, shutdown and `would_queue` keep their meaning.
- `queue_ahead` counts the waiters that would be served before this one, so it
  can rise when a higher priority arrives. `status()["queued"]` stays the total.
- With billing off every rank is 0, so the order is today's.
- Priority orders the wait for a worker slot. Rows already accepted by a
  batching GPU worker (`src/server/pipeline.py`) stay FIFO; that wait is bounded
  by the worker's slots.
- Normal requests can starve under sustained high-priority load. Accepted for
  v1.

### 3.5 Startup, shutdown and health

- Billing starts in `lifespan` **before** the pools, so a bad setting fails
  before any model loads.
- On shutdown Uvicorn closes the WebSockets (code 1012), which cancels their
  generations; the handlers release their charges. `lifespan` then waits up to
  10 s for pending settles, together with closing the pools.
- `docker-compose.yml`: raise `stop_grace_period` from 60s to 90s for that
  drain. A killed server settles nothing; the site expires its reservations.
- `/health` adds `"billing": "off" | "ok" | "unavailable"`, where
  `unavailable` means the last call to the site failed. It changes neither
  `status` nor the Docker healthcheck.

### 3.6 Other files

- `skintokens_client.py`: split the result frame into its samples (3.3); add
  `--access-token` (env `SKINTOKENS_ACCESS_TOKEN`), sent as `auth.access_token`;
  print an error message's `code` and a result's `charge_id`.
- `load_test.py`: expect one result frame, and split it for `--save-outputs`. It
  is for servers with billing off, so it sends no token.
- `clients/threejs/skintokens-rig.js`: unchanged. It decodes one payload, which
  the caller slices from the frame.
- `README.md`: describe the result framing under "Protocol"; add an "Accounts
  and credits" section (variables, lifecycle, codes, `charge_id`,
  `/health.billing`) and replace the paragraph that says tokens are "not checked
  yet". Update the module docstring of `serve.py`: its protocol, and that it says
  the server has no authentication (with billing on, only `/ws/generate` is
  checked).

## 4. Changes in the other projects

### 4.1 MotionCross (the website's submodule)

- `src/backends/rigBackend.ts`: expect one binary frame (`binaryCount` is 1),
  check that `payload_sizes` add up to its length, and slice it. Every sample
  takes the `seed` and `charge_id` of the one `done` message.
- `src/backends/wsJob.ts`: only the comment that says the RigBackend sends one
  binary per sample.
- Update the tests, then bump the submodule in MotionCrossOL.

Release it together with this server: an older client fails every request for
more than one sample, and with billing on that request is charged. So billing is
turned on only once the updated client is live.

### 4.2 Website (MotionCrossOL)

No change. A request has one `done` message, so the contract's commit "when it
sends the last `done` frame" (its plan, 9.3) and the pricing rule that failed and
cancelled requests are not charged both stay correct.

### 4.3 AnyCross (MotionBackend)

Its behaviour stays: diffusion and autoencoder already send the whole batch in
one binary frame (a ZIP for several samples), and the renamer's result is its
single `done` message. Add the aborted-transfer test of 7.1.

## 5. Implementation rules

- AnyCross's implementation (`server/billing.py`, the billing wiring in
  `server/serve.py` and their tests) is the reference. Reuse it where it fits.
- Read it critically. A vulnerability found there that needs patching (free or
  double charges, a leaked token or service key, a bypassed limit and the like)
  is **fixed in AnyCross in the same piece of work**, not only avoided here.
  Add a test there for it, and record it in section 7 of its plan. If the same
  flaw would affect this server or the website, fix it there too.

## 6. Stages

| # | Stage | Done when |
| --- | --- | --- |
| 1 | `src/server/billing.py` | Unit tests against a fake site (stdlib `http.server` on a thread) cover every status and code, timeouts, retries, lost reservations and the configuration refetch. |
| 2 | Priority queue in `WorkerPool` | The existing pool tests pass unchanged, plus ordering, FIFO within a rank, urgent ahead of priority, `queue_ahead` and cancellation of a prioritized waiter. |
| 3 | Result framing: `serve.py`, `skintokens_client.py`, `load_test.py` and MotionCross (4.1) | Both clients rebuild every sample of a multi-sample request, and both projects' tests pass. |
| 4 | Gateway wiring in `serve.py` | The tests in 7.1 pass, and the other server tests pass unchanged with billing off. |
| 5 | Client token options, Compose, README | The bundled client runs against a billed server with `--access-token`, and the docs match the behaviour. |
| 6 | AnyCross test (4.3), with any AnyCross fixes (section 5) | Its tests pass. |
| 7 | End-to-end check against a local MotionCrossOL | The steps in 7.2 pass. |

## 7. Testing

### 7.1 Automated (pytest, fake site and the fixture pools)

- **Framing:** one and several samples each give one `done` message and one
  binary frame; the sizes add up to its length and each slice is that sample's
  payload. With one sample the frame is the same bytes as before.
- **Billing off:** no site calls, no `code` or `charge_id`, `billing=off` in the
  log.
- **No token:** `auth_required` before the upload is read, no site call.
- **Account refusals:** each code arrives with `code`, is logged as
  `status=rejected`, writes no dump and frees its `admitted` slot.
- **Site outage:** a timeout, refused connection or 5xx gives
  `billing_unavailable` with `busy: true`, nothing runs, and `/health` reports
  `billing: "unavailable"`.
- **Commit:** a successful request is committed exactly once, after the binary
  frame, also when the client closes the socket at once.
- **Aborted transfer:** against a real Uvicorn server (the test client cannot
  show this), a client that reads part of a large result frame and resets the
  connection is still charged.
- **Release:** a late upload, an invalid upload, a generation error, a worker
  crash, a cancel message, a disconnect during upload, queueing, running or
  between the `done` message and the binary frame, and a shutdown before the
  result is sent are each released exactly once and never committed.
- **Heartbeat:** sent while the request runs, none after it is settled.
- **Settle retries:** a failing release is retried and left to the site's
  expiry; a `charge_expired` answer to a commit is logged at ERROR.
- **Request body:** `operation` is `rig`, `batch` equals `num_samples`,
  `idempotency_key` equals the request id, no `parent_charge_id`.
- **Results:** the `done` message carries `charge_id`.
- **Privacy:** the access token and service key appear in no log line, trace or
  failure dump.
- **Shutdown:** pending settles are awaited.

### 7.2 End to end (manual, once)

1. Start MotionCrossOL locally (`docker compose up -d`, `npm run dev`,
   `PAYMENT_PROVIDER=dummy`).
2. In `/admin`, add the `rig` backend for region `global` and copy its service
   key.
3. Start this server with `SKINTOKENS_SITE_URL=http://localhost:3000`,
   `SKINTOKENS_SERVICE_KEY=…` and `SKINTOKENS_MAX_NUM_SAMPLES=4`. From a
   container, the site is `http://host.docker.internal:3000`.
4. Take an access token from `/api/app/session` (signed in) and run
   `skintokens_client.py --access-token …`.
5. Check that the site's Plan & credits page shows:
   - a committed charge for a successful request;
   - released charges for a forced failure (a corrupt file) and for a Ctrl+C;
   - `batch_limit` for a Free account with `--num-samples 2`;
   - `insufficient_credits` after an admin sets the account's credits to
     nothing;
   - `concurrency_limit` for two parallel Free requests.
6. Rig several samples from MotionCross Web, on a plan that allows it, against
   both backends. Check that every sample appears and that the naming requests
   that follow are charged 0 credits.

Models and inference are untouched, so results are unaffected.

## 8. Known limit

**A connection lost during the transfer is still charged.** A successful send
does not prove receipt, so a user whose network fails while the result frame is
on the way can be charged and receive nothing. Waiting for the client to confirm
would let a modified client withhold the confirmation and pay nothing, so this
is accepted; an admin can make it up with a credit grant on the site. AnyCross
behaves the same way.

**A rig released at the last moment may keep its namings.** `done` carries
`charge_id` before the frame is sent. The website includes namings while the rig
charge is reserved, and they stay free if it is released. A client that made the
frame's send wait after `done`, then broke the connection, would get those
namings without paying for the rig. With the installed Uvicorn a send waits only
while the connection's write buffer is full, so this needs a precise race
between those two sends; it was not reproduced. Closing it means committing
before `done` is sent (which charges a client that leaves between the two), or a
website that charges included namings when their rig is released.

## 9. Out of scope

- Changes to the website's contract, ledger and texts.
- Token checks on `/health` and `/limits`.
- Local JWKS verification and offline token checks.
- Priority between rows inside a batching GPU worker, and aging of low-priority
  requests.
- Cost estimates here: the site owns all prices and limits.

## 10. Decisions made during implementation

| Topic | Decision |
| --- | --- |
| Billing client of a request | A request keeps the one it started with, so a shutdown under way cannot let it run uncharged. |
| `auth: null`, `access_token: null` | No token, as when omitted (`auth_required`). |
| After delivery | A failing or cancelled close leaves the request `done` and its charge committed. |
| Aborted transfer | The test covers a reset, a close, a close frame and a stall past the ping timeout. All stay charged with Uvicorn 0.43 (Windows) and 0.54 (the Linux image). |
| `.env` | `.gitignore` ignored only a `.env/` directory. `.env` files are ignored now, and a test keeps values of the billing settings out of `docker-compose.yml`. |
| AnyCross findings (section 5) | A service key committed as a Compose default, and a flaky billing test: both fixed there (section 7 of its plan). |
| End-to-end check (7.2) | Run against a throwaway database and the built website instead of the local development one, with this server's code in its Linux image and a billed AnyCross. Pro allows 2 samples, so the larger batches used Ultra. Step 6 ran MotionCross's client code in Node, not the Web UI. |
