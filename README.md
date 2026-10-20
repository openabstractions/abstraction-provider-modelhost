# abstraction-provider-modelhost

*For operators and provider authors. Applications reach it through the OA
runtime.*

abstraction-provider-modelhost is the model host: it starts an engine
process for each model on this machine and keeps the model loaded while
calls keep arriving. [CONTRACT.md](CONTRACT.md) holds its rules.

**What's new here:** Every application that asks for a model shares one loaded
copy, held under a [lease](https://openabstractions.github.io/reference.html#concept-resource.lease) that other programs asking OA for the card can ask
back, and a model nothing has used for its idle time unloads on its own.

It serves
[`abstraction.inference/chat@1`](https://github.com/openabstractions/abstraction-inference/blob/main/CONTRACT.md)
and embeddings on the pinned `llama.cpp` release, and video on the pinned
stable-diffusion.cpp `sd-server`. Installing the model host starts no model;
the operator selects an engine and model afterward. OA's inference service
also connects directly to registered Ollama, LM Studio and Lemonade servers.

A loaded model stays **resident**, in memory and answering calls, under a
**lease** from
[`abstraction-resource`](https://github.com/openabstractions/abstraction-resource/blob/main/CONTRACT.md)
that this provider renews. When the resource is asked for elsewhere, the
provider **yields**: it gives a resident and its lease back. It also yields a
resident nothing has used in its declared idle time. Every application the
runtime forwards shares whatever is resident.

## Start

Install the runtime first: https://openabstractions.org/adopt.html

```
modelhostd engine install --bundle ZIP
modelhostd engine check --engine PATH
modelhostd serve --endpoint NAME --engine PATH --model NAME=STORE/OBJECT --idle 5m
```

`modelhostd help` (or no arguments) prints every option. From the command
line, once the runtime is installed:

```
openabstractions models host <store>/<id> --engine C:\...\llama-server.exe
openabstractions models hosts
openabstractions models unhost <store>/<id>
```

`--model` is the explicit allowlist: the name callers ask for, and the object
the storage inventory names. `--engine` is the `llama-server.exe` that
`engine install` staged. `--state` holds the engine folder's metadata record.
`--endpoint` short names use `[a-z0-9-]+` and resolve through the current
account's bootstrap namespace; absolute endpoint paths and full Windows named
pipes are passed verbatim.

`serve` answers `Start`, `Observe` and `Cancel` on the named local endpoint
until interrupted. It accepts only the installed runtime executable beside
the provider, including the windowless executable on Windows; pass
`--runtime-program` for a runtime in another directory. The lease endpoint is
`--resource-endpoint` first, else `ABSTRACTION_RESOURCE_ENDPOINT`, which the
runtime that starts the provider sets to its own, else the installed
runtime's endpoint. The output of a provider the runtime starts on demand
becomes log records of the provider's program, which the Logs page and
`openabstractions logs` show.

On Windows, `--chat-memory-limit` sets an optional per-process job limit in
bytes for each llama-server; zero leaves it unset. A model's resource lease
reserves its file size for admission and does not bound its runtime memory
use.

## The pinned engine

The model host launches one llama.cpp release, pinned in its engine package's
manifest
[`go/reviewed/packages/llama.cpp-vulkan/oa-engine.json`](go/reviewed/packages/llama.cpp-vulkan/oa-engine.json)
(provider kit KIT-PK2). On Windows x64 it is b10825 Vulkan,
`llama-b10825-bin-win-vulkan-x64.zip` from
`https://github.com/ggml-org/llama.cpp/releases/download/b10825/`. The
publisher's build needs the Visual C++ runtime, which a clean Windows lacks,
so OA ships the reduced bundle `llama-b10825-oa-win-vulkan-x64.zip`
(installed at `tools\engines\`) with three pinned Visual C++ redistributable
files beside the publisher's files. Run `modelhostd engine install --bundle <zip>`;
`--archive` with the publisher ZIP refuses, naming the missing runtime.

The install checks the bundle's size and SHA-256, writes the pinned files and
none of the publisher's command-line tools or RPC server, makes the folder
read-only for this account and prints the `llama-server.exe` path to pass as
`--engine`. Before every start the folder is hashed against the pin and held
unchanged while the engine runs. Any other `llama-server`, an added or changed
file, and every platform without a reviewed release are refused `engine:none`.
`engine check` runs the same proof on demand; `openabstractions models host
--engine` calls it before it writes the declaration. `engine unlock` gives a
folder this provider recorded back to the account for removal; the Windows
uninstaller runs it before it removes `modelhostd`.

Around every start the provider enforces:

- **Arguments** (MODELHOST-L5): `--engine-arg` passes only the reviewed
  llama-server options in [`go/host/engineargs.go`](go/host/engineargs.go);
  every other option is refused by name.
- **Environment** (MODELHOST-L6): the engine environment is built from
  nothing, so loader, proxy and `LLAMA_ARG_*` variables never reach it.
- **Socket** (MODELHOST-L7): each engine serves on a Unix socket in a
  directory only this account and SYSTEM can open, and gets no port. An engine
  holding any TCP or bound UDP socket is stopped with `engine:network-socket`.
- **Media** (MODELHOST-L8): a guard on every engine request admits only text
  and base64 PNG or JPEG images, re-encoded by the provider. Each launch gets
  its own `LLAMA_API_KEY`, which only the guard sends.
- **Placement** (MODELHOST-L9): an engine under a `card:<n>` lease gets
  `--no-mmap` and llama.cpp's `--fit`; one under a `memory` lease gets
  `--n-gpu-layers 0`. A person's own placement option replaces the default.

Model files carry no pinned SHA-256: the allowlist names a store and an id.

## What it needs

**Go** 1.26 or later ([`go/go.mod`](go/go.mod)), plus
[`abstraction-identity`](https://github.com/openabstractions/abstraction-identity),
`abstraction-inference/go`, `abstraction-router/go`, `abstraction-resource/go`,
`abstraction-storage-over-local-stores/go` and
`abstraction-provider-modelbridge/go`, whose `bridge.Source` is the seam this
layer resolves an object through. `llama-server` and `sd-server` come from
archives a person downloaded and `engine install` staged; this provider
downloads nothing. The engine process, the video table and the placed model
files are the provider kit's (`abstraction-provider-kit`).

## How the runtime uses it

The declaration is an ordinary `abstraction.facade/registry@1` provider of
role `provider` with an explicit model allowlist, which makes it a mediated
local resolver candidate and a router model server (facade CONTRACT.md
FAC-R2). `models host` reads the runtime's storage inventory for the store's
name for that object and hosts it under that name, so the router's family and
the inventory's `held_in` name the same model. `models unhost` of the last
hosted model withdraws the declaration, which ends the provider and its
engine.

The runtime writes the provider's program two rules when the declaration
lands: `abstraction.resource/hold` on `card:0` and on `awake`
(MODELHOST-R1). An application still needs `abstraction.inference/complete`
on the model host's resource, decided by the runtime before any call reaches
here ([CONTRACT.md](CONTRACT.md#the-rights)). Applications never reach this
endpoint directly: their calls travel through the runtime, which binds the
caller, decides the rule, and forwards.

## Measured

`serve`'s `TestLiveHostTheSmallestGGUFUnderALease` (`OA_LIVE_MODELHOST=1`)
builds this provider and the real `inventoryd`, stages the pinned engine
with `modelhostd engine install --bundle` from the reduced ZIP
`OA_LLAMA_B10825_BUNDLE` names, declares both to an isolated runtime with
`--embeddings`, hosts the smallest GGUF the composed inventory lists, answers
two chats off one load through the runtime, answers one `embed@1` call
straight to this provider's endpoint, then asks `card:0` for its whole
capacity and asserts the lease is gone. Without `OA_LLAMA_B10825_BUNDLE` it
skips and names the bundle to use.

A chat model with no pooling head of its own needs the engine argument
`--pooling mean` (through `--engine-arg`) to answer embeddings; llama-server otherwise
refuses `/v1/embeddings` on it as "pooling type 'none' is not OAI compatible"
(MODELHOST-L3).

## Scope

The model bridge lends a file to an engine someone else runs. This provider
runs the engine itself: it starts a process, holds bytes on the card and
answers for them, and the runtime can withdraw it without touching lending.
The engine is someone else's: `llama-server` loads the weights and answers
the completion, and this layer chooses the file, the address and the moment,
and adds one copy, a lease and a yield. An engine OA writes is its own
provider: the OA PyTorch engine is `abstraction-provider-pytorch`. This
provider makes no claim about what ComfyUI, LM Studio or Ollama hold, and
schedules no compute.

## Video

With `--video-model NAME` the provider also serves
`abstraction.inference/video@1` for NAME with stable-diffusion.cpp's
`sd-server` and a reviewed video model set (MODELHOST-V1..V9). A model set is
a row of `VideoModelSets` in [`go/host/videopin.go`](go/host/videopin.go):
`fastwan2.2-ti2v-5b`, `hummingbird-xt-i2v` and `ltx-2.5`. The runtime's job
executor sends a video job for NAME here, stages its first frame in this
provider's content store, and reads the finished WebM from it. Applications
submit video as a job and never call `video@1` themselves.

Staging the engine and placing the model files, once (nothing here
downloads):

```
modelhostd engine install --kind sdcpp --archive sd-master-462d675-bin-win-vulkan-x64.zip
modelhostd models install --kind sdcpp --from <a folder holding the files>
```

| File | Size | Licence | Pin |
| --- | --- | --- | --- |
| `sd-master-462d675-bin-win-vulkan-x64.zip` | 38,865,230 bytes | MIT | SHA-256 `b9248856…a1c0a2`, 21 files |
| `FastWan2.2-TI2V-5B-q8_0.gguf` (Green-Sky, revision `3e8fe553…`) | 5.41 GB | Apache-2.0 | SHA-256 `b62f50ff…9c9208` |
| `umt5-xxl-encoder-Q8_0.gguf` (city96, revision `b535255b…`) | 6.04 GB | Apache-2.0 | SHA-256 `2521d4de…033bbc` |
| `taew2_2.safetensors` (madebyollin/taehv, commit `011dfc21…`) | 23 MB | MIT | Git blob SHA-1 `9d0ef195…666400` and SHA-256 `b84609b2…1f5325` (recorded by OA from a download whose blob matched) |

`models install` copies nothing. It finds each file in the `--from` folders
and in every store the storage inventory reads, proves its size and SHA-256
where it lies, and records that path; a file of the right name and other
bytes is refused. `sd-server` reads the files where they lie, held read-only
while it runs. `hummingbird-xt-i2v` is AMD's Hummingbird-XT image-to-video
transformer, read where ASUS MuseTree keeps it
(`--from C:\ProgramData\ASUS\AICreator`), and carries AMD's Responsible AI
Use Policy. Then serve, or declare it to the runtime:

```
modelhostd serve --endpoint modelhost-video --video-model fastwan2.2-ti2v-5b ^
  --video-engine <path printed by engine install>
openabstractions models host --video-model fastwan2.2-ti2v-5b --video-engine <path printed by engine install>
```

The engine starts on the first video, with fifteen minutes to load
(`--video-ready`), runs one video at a time with at most 32 waiting, and stops
five minutes (`--idle`) after the last. `sd-server` always runs with
`--diffusion-fa` and `--vae-tiling`, and its job object holds each process to
40 GiB of commit on Windows (`--video-memory-limit`). `Observe` reports the
generation's percent from `sd-server`'s progress lines. The preset, sizes and
frame bounds are in [CONTRACT.md](CONTRACT.md#what-it-serves-as-video).

On Windows `modelhostd` reports "holder: binding fastwan2.2-ti2v-5b:
unverifiable" at every engine start. Windows' GPU process memory counters name
a PID without the process's creation time, so the lease keeps its full
reservation (MODELHOST-H5); the engine is fine.

### Exposure while the engine runs

OA's build of `sd-server` (adopters/sdcpp, package
`stable-diffusion.cpp-oa-vulkan`) serves the endpoint modelhost hands it and
answers only modelhost's process, by the kernel's peer id; it opens no TCP
socket and runs in its launch set's AppContainer. `modelhostd engine install
--kind sdcpp --archive sd-master-462d675-oa.1-win-vulkan-x64.zip` installs
it, and a video launch runs it while its folder proves. The rest of this
section is the publisher's build, the fallback where OA's is not installed.

The publisher's `sd-server` has no authentication and reflects any page's `Origin` in its
CORS headers. While it runs, any process on this machine, under any
Windows account, and any browser page that finds its loopback port can
submit work to it, read every result it keeps for ten minutes, cancel
queued work, learn the model's path, and crash the engine: through a heap
overflow from an image size it trusts (finding V1 of the review), a long
prompt (V2), or the published cpp-httplib advisories. This provider limits
what it controls: its own requests carry only reviewed keys and bounds and
its own re-encoded first frame (MODELHOST-V6, V7), the port is a fresh
loopback port per launch, and the engine runs only while video work does
and the idle time after it (MODELHOST-V5). It cannot add authentication to
`sd-server`. Finding V1 was reported privately to stable-diffusion.cpp's
maintainers on 2026-11-25.

Video and images on the OA PyTorch engine belong to
`abstraction-provider-pytorch`. `modelhostd` refuses `--video-kind torch`,
`--torch-python`, `--torch-source`, `--video-model-option`, `--image-model`
and `--kind torch` with that provider's name.

## Several residents

Any number of allowlisted objects may be resident together. Each gets its own
engine process, socket, lease and idle clock (MODELHOST-H5). A yield request
names an amount of the resource, so a provider holding more than one resident
gives up whichever has gone longest untouched first, stopping once enough is
freed (MODELHOST-H7).

## Layout

- **`go/host/`** — the operation: `object.go` resolves a store and an id to a
  whole file; `enginepackage.go` reads the engine packages in `packages/`;
  `pin.go` and `engine.go` prove and start `llama-server`;
  `engineargs.go`, `engineenv*.go`, `listener.go` and `media.go` enforce the
  conditions above; `host.go` is `Ensure`, `Unload` and the lease, yield and
  idle loops. `videopin.go`, `videoengine.go` and `video.go` are the video
  kind.
- **`go/service/`** — the endpoint. It serves `chat@1`, and `embed@1` when
  the engine was started with embeddings, admitting only the designated
  runtime program. `ProviderConfig` is the inference configuration
  `modelhostd` serves.
- **`go/cmd/modelhostd/`** — the one binary this layer produces.
- **`go/host/testdata/fakeengine/`**, **`fakesdserver/`** — stand-in engines
  the tests spawn, so they measure this provider and not the engines.

## Limits

- Only a llama.cpp-compatible engine is wired in for chat.
- The runtime's own `embed@1` dispatch reaches only `router.WireRemote` and
  `router.WireOpenAICompatible` (`abstraction-inference/go/embed.go`), so a
  natively declared model server like this one answers embeddings on its own
  endpoint only.
- This provider delegates no call onward: a call that reached it is answered
  by the engine it started or not at all.
- Image diffusion belongs with the `image@1` providers: sd.cpp on Lemonade's,
  PyTorch on the PyTorch provider.

## Platforms

The model host serves engines on Windows x64 alone. The Linux and macOS
packages carry `modelhostd` as an opt-in feature with no pinned engine, and
there it refuses every engine with a stated reason:

- **Linux:** abstraction-identity reads socket-owner tables on Windows
  alone, so an engine's sockets cannot be checked at readiness
  (MODELHOST-L7, MODELHOST-V5): `engine:network-socket` for a chat engine,
  `engine:listener-not-loopback` for the video engine.
- **macOS:** `modelhostd serve` stops at startup, because its socket
  endpoint cannot carry the [Program](https://openabstractions.github.io/reference.html#concept-identity.listener-program-need) proof it requires of the runtime
  (abstraction-identity `CanEver`).

## Status

Provider module published with OpenAbstractions 0.8.0. The
[Go source release](https://github.com/openabstractions/abstraction-provider-modelhost/releases/tag/go/v0.8.0)
is tagged `go/v0.8.0`. This repository has no standalone release assets.
The [installation guide](https://openabstractions.org/adopt.html) describes
available release packages. [HISTORY.md](HISTORY.md) holds measurements and
the reviews applied to each release.

## Licence

Apache-2.0. See [LICENSE](LICENSE), published beside this file at the
repository root.
