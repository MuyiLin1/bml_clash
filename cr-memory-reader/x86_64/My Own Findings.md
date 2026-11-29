# My Own Findings

## Phase 1

This phase involves knowing more about the apk file itself, like its metadata, version number, and how is the application launched. First I calculated the sha256 hash of the apk file, then used apktool to decompress the file, then used jadx to get the java source. 

I then inspected the android manifest file and found the version number of the application, and the launcher activity. So Null's Royale runs a script before the main app launches by adding another layer. It also added several new modules to modify supercell ID behaviour and patches the original apk. 

Then by further analyzing the loader java script, we found that Wildcat chooses which hostname to connect from two options. One is royale.server.dnull.xyz:9339, the other is nr.nullsproxy.com:9340. There is a selection script that chooses between the two names. 

Next we analyzed the wildcat script. It's a native startup gate that does something like downloading the patching scripts or updates. It also probably runs javascript that uses frida-like stuff.  

- Sha256: `28604a6c994bc699ae92926e52c04e0ff22d459a75fd2d3964bd81b5925ddca7`

- Apktool.yml doesn't have much useful information

- Package: `nullsroyale.rel.free`

- Launcher Activity: `com.supercell.clashroyale.GameApp`

- Deep link scheme: `nullsroyale://`

- Network:

android.permission.INTERNET is present

android:usesCleartextTraffic="true"

- Null-specific activities:

xyz.daniillnull.settings.NTManageSpaceActivity

xyz.daniillnull.settings.NTProxySettingsActivity

- Null-specific metadata: nt.wildcat.min-supported-sdk = 24

- Crash/telemetry:

Sentry DSN points to sentry.dnull.xyz

- Game/content version: 13.300.6

- Architectures:

 arm64-v8a

 armeabi-v7a

- Important native libraries:

 libg.so     main Clash Royale game engine/protocol logic

 libwildcat.so  Null's loader/script/patch layer

 libscid_sdk.so  Null's Supercell ID replacement/integration

 libfmod*.so   audio engine

 libsentry*.so  crash reporting

 libc++_shared.so C++ runtime

- Native load order from Java:

1. NTConnect.loadNatives()

   -> System.loadLibrary("scid_sdk")

2. WildCat.c()

   -> System.loadLibrary("wildcat")

   -> creates/uses filesDir/wildcat

3. com.supercell.titan.GameApp.onCreate()

   -> System.loadLibrary("fmod")

   -> System.loadLibrary("g")

- Interpretation

 libscid_sdk.so = account/profile integration

 libwildcat.so = Null startup loader/patch/script layer

 libg.so    = actual game engine



WildCat asks Java: "Which game server should I use?"

 Java answers with preferredHostname and preferredPort.

## Phase 2

This phase involves some basic runtime observation.

I ran the apk file on the android emulator and it alerted me that I should go download a new version. I logged some of the outputs of the application, and it only confirms the launching order we made sense of back in phase 1. The alert comes from libg.so and I won't investigate on the old apk further.

After some investigation I found that the game socket connects to 135.125.24.77:9339

## Phase 3

This phase involves me finding out how many tcp connections does the applicaiton make when I'm in different scenes: using an offline account, when I am at home, opens a shop, checks my profile or opens a battle, the socket connection stays the same, meaning that all information comes from only one socket. 

I entered a match with tcpdump on and found that the message headers are still the same with old Clash Royale format. The payload though is encrypted. I noticed that the server sent a big chunk of data to the client when the matchup started.

## Phase 4

Now we use tcp dump to do several captures. I did four and here's the analysis from codex using GPT 5.5 xhigh:

>  home_idle:
>
>  client: 10108, 16513, 11218
>
>  server: 20108
>
> 
>
>  battle_start:
>
>  client: 16513, 10108, 11218, 38000, 11865
>
>  server: 20108, 21631, 26349
>
> 
>
>  battle_mid:
>
>  client: 11218, 18411, 10108
>
>  server: 20108
>
> 
>
>  battle_end:
>
>  client: 11218, 10108
>
>  server: 20108, 26915, 23877
>
> 
>
>  First interpretation:
>
> 
>
>  10108 client len=16  likely heartbeat/keepalive
>
>  20108 server len=16  likely heartbeat/keepalive response
>
>  26349 server len=58429 big battle-start state blob
>
>  23877 server len=1386 battle-end/result/reward-ish blob
>
>  18411 client len=29  interesting mid-battle candidate action message
>
>  38000 client len=287/305 battle-start/search/enter-match candidate
>
> 
>
>  The most interesting IDs are:
>
> 
>
>  18411 client mid-battle only
>
>  26349 huge server battle-start state
>
>  23877 server battle-end state/result

I did another capture where I didn't deploy any card. There is no 18411 message. So the analysis became:

 10108 = client keepalive/tick-ish message

 11218 = client periodic battle/home sync-ish message

 20108 = server keepalive/tick-ish response

 18411 = client battle action candidate

After doing another capture, we come to a pretty solid analysis that

 **18411 = client deploy/use-card action**

 26915 = server battle-end small message

 23877 = server battle-end/result state blob

 10108 = client periodic/keepalive every 5s

 11218 = client periodic/sync-ish every 5x

 20108 = server periodic/keepalive every 5s

 26349 = server battle-start large state blob

## Phase 5

This phase involves passive runtime instrumentation with Frida. The goal changed from reading encrypted packets to finding the plaintext object before it becomes an encrypted packet. 

First we setup frida. 

- Mac Frida version: `17.16.4`
- Emulator ABI: `arm64-v8a`
- Matching Android server: `frida-server-17.16.4-android-arm64`
- `frida-server` listens on `127.0.0.1:27042` inside the emulator
- I use ADB forwarding before running hooks:

```bash
adb forward tcp:27042 tcp:27042
```

The runtime base address of `libg.so` changes per process. In one run it was:

```text
libg.so base = 0x6f0c175000
```

So all static offsets must be interpreted as:

```text
runtime address = libg.so base + static offset
```

#### Findings around message `18411`

18411 is confirmed to be a real native message class in libg.so; it corresponds to the client’s card deploy/use action, its constructor and serializer were located at fixed offsets, and the outer object stores its real payload at this + 0x90.

18411 exposes an inner action object that reaches the native serialization path, letting us inspect deploy payload structure before encryption.

Inner action payload layout observed:

```
 payload+0x00 = header0
 payload+0x04 = header1
 payload+0x08 = mode
 payload+0x20/0x28/0x30 = int-array containers
```

Each int-array container stores a data pointer, capacity, and length.

#### Observed plaintext payloads

Observed payload values vary with deployment context, but they are not yet stable enough to map directly to card identity or exact position.

Representative examples:

- Knight at back: array30=[255], array20=[0]

- Knight at bridge: array30=[255], array20=[3]

- Musketeer at bridge: array30=[294], array20=[3]

#### Serialization writer confirmed

One controlled deploy showed the writer reaching a complete 18411 payload, and a second run mapped the final 13-byte buffer byte-for-byte to runtime fields in the inner action object. The resulting serialized bytes match the observed deploy structure exactly, while the extra 16 bytes in the network frame remain consistent with transport overhead rather than a fully identified crypto scheme.

The final 13-byte writer buffer was decoded byte-for-byte into present flag, mode, header fields, and the three array fields.

## Phase 6/7: outbound handoff and protection boundary

Tip: use the Anaconda interpreter at this path below to use frida and other related libraries.

```text
/opt/anaconda3/bin/python
```

Confirmed:  `libg.so + 0x1386514` is the generic outbound message handoff, and `libg.so + 0x1237aa0` is the outbound protection function. Controlled `18411` deployment proved that the runtime plaintext frame matches the exact pcap bytes, with a consistent 16-byte transport overhead.

Conclusion: the outbound serializer path and network frame boundary are now confirmed.

## Phase 8: inbound decrypt, dispatch, and message classification

`libg.so + 0x1237ac8` is the inbound decrypt function, and `libg.so + 0x1386fc8` is the plaintext dispatch point after decryption. The observed inbound messages included `20108` heartbeats, `21631` session/routing data, `26349` large loading/content data, and `23877` battle-end/result data. Static vtable inspection showed that `20108` and `26349` are branch-only stubs, so they should not be treated as rich message-specific parsers. The useful non-trivial inbound readers are instead the ones for `21631`, `23877`, `23245`, `26915`, `26184`, `28377`, `23613`, and `25326`.

A controlled home → battle → three-crown → home capture confirmed that active battle traffic was still mostly `20108` heartbeats, while the meaningful payloads were `26915`, `23877`, `26184`, `23245`, `23613`, and `25326`.

Conclusion: the network confirms battle start/result structure, but not continuous live battle state.

## Phase 9

Because active battle traffic did not expose continuous live state, the next step was to follow local battle runtime objects instead of the network stream.

Static anchors:

- `libg.so + 0xbb6fe0` and `libg.so + 0xbb9038` are local action send paths.

- They lead into the `18411` constructor and the inner-action transfer at `18411 + 0x90`.

- The nearby validation function is `libg.so + 0x1061ef4`.

Next experiment: capture one controlled deploy and use it as the timing anchor for local state discovery.

A controlled Knight deployment captured the local action path through `libg.so + 0xbb6fe0`, showing that the pending action lives at `controller + 0x2f0`, is moved into `18411 + 0x90`, and then enters the normal outbound serialization path.

This confirmed that the deploy pipeline is clean enough to use as a timing anchor for later state discovery.

## Phase 10: Tower HP and elixir

Blind tower-HP scanning was the wrong question; structural accessors were the right approach, and the remaining unknowns are hand state, unit state, and richer battle simulation state.

Clean exporter now exists:

```text
app/state_exporter.py
tools/hook_crown_tower_hp_structural.js
```

It prints JSON once per second and includes:

```text
own_elixir
battle_clock
towers.own.king
towers.own.princess
towers.opponent.king
towers.opponent.princess
```

The next unknowns are not tower HP anymore; they are hand/card state, unit state, and richer battle simulation state.

## Phase 11: Hand

The visible hand was found structurally rather than by blind scanning.

The key trail was `holder + 0x290 -> hand/deck model`, and `model + 0x220` stores the visible hand deck-index array. The live hand UI consistently exposed four slots, and a controlled deploy showed slot 0 being consumed while the other slots stayed stable.

Important functions:

- `libg+0xf3dca0`: `x0=model, w1=handSlot -> deckIndex`

- `libg+0xf37da0`: `x0=model, w1=handSlot -> card object pointer`

- `libg+0xfef788`: card object helper used by the UI

The useful identity anchor is `dataPtr + 0x40`, not the raw `cardObj`. The live hand snapshot matched the battle-end deck order, which made the slot indices interpretable as concrete card ids.

Example live snapshot:

- before: `[7, 6, 1, 3, 65793]`

- after: `[5, 6, 1, 3, 65793]`

 Interpretation:

- slot 0 rotated after deploy

- the fifth value is likely a separate flag/state

- the deck order from `23877` matches the hand slots

## Phase 12: Live troop/entity state

The troop/entity problem became tractable after using the already-known HP component path as the discovery anchor.

The useful observation was that many live battle objects expose their HP through the same virtual call pattern:

```text
entity.vtable + 0x120 -> HP component accessor
current HP            = s32(component + 0x10)
```

In this build, the concrete accessor we hooked is:

```text
libg+0xf2db90 = hpComponentAccessor
```

By hooking that accessor and keeping only fresh, sane objects, we got a clean live troop stream.  The important entity fields found so far are:

```text
kind          = s32(entity + 0x30)
side          = s32(entity + 0x78)
position      = s32(entity + 0x7c), s32(entity + 0x80)
position2     = s32(entity + 0x84), s32(entity + 0x88)
card data_id  = s32(entity + 0xac), when available
level index   = s32(entity + 0x120)
```

The useful troop filter is:

```text
kind == 15
0 < hp <= 30000
last_seen age <= about 5 seconds
```

This was important because old/dead/reused entity objects can remain visible in memory for a while.  Filtering by fresh HP-component observations removed the fake/non-existing entities that were polluting early exports.

Controlled checks:

- `26000005` was confirmed as Minions.
- Level-1 Minions had 90 HP.
- `26000018` was confirmed as Mini P.E.K.K.A.
- `26000001` was confirmed as Archers.
- `26000047` was observed as Royal Recruits in a six-recruit deployment.

The current exporter emits live arena entities like:

```json
{
  "ptr": "0x...",
  "kind": 15,
  "side": 0,
  "hp": 657,
  "max_hp": 657,
  "card_id": 26000018,
  "level": 3,
  "level_index": 2,
  "level_source": "entity+0x120 + 1",
  "pos": {"x": 9500, "y": 22499, "x2": 9500, "y2": 22499}
}
```

## Phase 13: Card and tower levels

There are two different level concepts that should not be confused:

```text
deck/result level = level serialized in battle-result/player deck data
battle/stat level = runtime level used by arena entities for HP/damage
```

The battle-result message `23877` includes deck card ids and serialized levels:

```text
player0.spells.sp[] = [{ "d": data_id, "l": level }, ...]
player1.spells.sp[] = [{ "d": data_id, "l": level }, ...]
```

For this private-server build, missing `l` in the result data matched level 1 in controlled captures.  This is useful for deck and hand metadata.

For live arena troops, the better source is the entity itself:

```text
level_index       = s32(entity + 0x120)
battle/stat level = level_index + 1
```

This directly explains examples such as:

```text
entity + 0x120 = 0  -> level 1
entity + 0x120 = 15 -> level 16
```

The exporter now reports this as:

```text
entities[].level
entities[].level_index
entities[].level_source = "entity+0x120 + 1"
```

For tower levels, the reliable approach is to infer from max HP.  The exporter tracks the highest sane tower HP seen during the battle and maps it to the known king/princess tower HP tables.  Confirmed examples:

```text
king tower 2400      -> level 1
king tower 7728      -> level 16
princess tower 1400  -> level 1
princess tower 4858  -> level 16
```

## Phase 14: Next card in hand

The initial assumption that slot 4 of the visible hand array was the next card was wrong.

Disassembly confirmed:

```text
libg+0xf3dca0(model, slot):
  ldr x8, [model, #0x220]
  ldr w0, [x8, slot, sxtw #2]
  ret
```

So:

```text
model + 0x220 -> visible hand deck-index array
```

This array is for the visible hand slots.  The fifth value seen earlier, for example `65793`, is not the next card; it is a separate packed flag/state value.

The actual next-card path is nearby.  Disassembly showed:

```text
libg+0xf3e1a8(model):
  add x0, model, #0x210
  bl  libg+0xf3f998
  ...
  use returned deck index to resolve the card object
```

The helper at `libg+0xf3f998` is simple:

```text
queue = model + 0x210
count = s32(queue + 0x2c)
if count < 1: return -1
arr = *(queue + 0x20)
return s32(arr + 0)
```

Therefore the confirmed next-card deck index is:

```text
next_queue      = model + 0x210
next_count      = s32(next_queue + 0x2c)
next_array      = *(next_queue + 0x20)
next_deck_index = s32(next_array + 0)
```

The exporter now uses:

```text
deck_index from model+0x210.next_queue[0]
data_id from libg+0xf3e1a8(model)
dataPtr + 0x40 for the real card id
```

Output shape:

```json
"hand_cards": [
  {"data_id": 26000000, "deck_index": 0},
  {"data_id": 26000018, "deck_index": 7},
  {"data_id": 26000005, "deck_index": 2},
  {"data_id": 26000014, "deck_index": 6}
],
"next_card": {
  "data_id": 26000001,
  "deck_index": 1,
  "source": "model+0x210.next_queue[0] / libg+0xf3e1a8"
}
```

## Current state

The current goal is to build a clean, read-only live game-state exporter.

Key files:

- `app/state_exporter.py` — main JSON exporter.

- `app/hook_state_exporter.js` — Frida hook used by the exporter.

- `app/run.py` / `app/run.sh` — local run entry points.

- `tools/run_frida_hook.py` — Frida launcher wrapper.

- `tools/run_frida_hook_local.sh` — local Anaconda-based Frida wrapper.

 Confirmed anchors:

- `18411` is the client card deploy/use action.

- `libg.so + 0x1386514` is the generic outbound message handoff.

- `libg.so + 0x1237aa0` is the outbound protection function.

- `libg.so + 0x1237ac8` is the inbound decrypt function.

- `libg.so + 0x1386fc8` is the inbound plaintext dispatch point.

- `holder + 0x290` is the hand/deck model.

- `model + 0x220` stores the visible hand deck indices.

- `dataPtr + 0x40` stores the real card id.

- `model + 0x210` stores the next-card queue.

- `libg+0xf3e1a8(model)` returns the next-card object.

- `uiState = *(holder + 0xa8)`.

- `own_elixir = s32(uiState + 0x1e0)`.

- `battle_clock = f32(uiState + 0x220)`.

- `hpState = libg+0xbb05ac(libg+0xbb6508())`.

- `own_king_hp = libg+0xcf719c(hpState, 0)`.

- `opponent_king_hp = libg+0xcf719c(hpState, 1)`.

- troop entity HP comes from `entity.vtable + 0x120`, then `s32(component + 0x10)`.

- troop kind/side/position/card id/level are anchored at `entity+0x30`, `entity+0x78`, `entity+0x7c..0x88`, `entity+0xac`, and `entity+0x120`.

## Phase 12: dual-instance spectator timing

Two passive player/spectator captures used Android tcpdump guest timestamps mapped to the Windows monotonic timeline. Both devices reported zero kernel drops. Raw application payloads were not persisted.

- The spectator battle stream is message `20941`, declared payload length `121`, normally one 128-byte TCP application frame.
- It arrives at a fixed 2 Hz cadence: across 671 intervals the median was 500.175 ms and P95 was 511.905 ms.
- Across 124 outbound player `18411` deploy/use actions, the next spectator `20941` frame arrived after P50 247.320 ms, P95 457.216 ms and at most 508.018 ms.
- In both battles the final spectator `20941` frame and player `23877` battle-result message were only about 53–55 ms apart, within the clock-synchronization uncertainty.
- Therefore the observed roughly two-second spectator presentation lag is not a two-second silence or ordinary network transport delay. The evidence favors an intentional replay/application buffer, but header-only data cannot distinguish a server-supplied old simulation tick from a current tick queued by the spectator client.
- The player battle locator cannot be reused unchanged in spectator mode: the spectator client does not expose the required player hand/elixir structure, so a spectator-specific locator must anchor on replay/simulation entities or the `20941` dispatch queue.
- An entity-only Android helper mode successfully located the spectator simulation without hand/elixir anchors. In a short controlled capture it recorded 32 spawns; 23 player/spectator pairs passed card ID, side, maximum-HP and position checks.
- Spectator entity creation lagged player entity creation by P50 1562.0 ms, mean 1558.9 ms and P95 1719.2 ms. Several matched entities had byte-for-byte identical initial coordinates, confirming that the comparison follows the same simulation objects rather than visually similar units.
- A spectator `20941` frame still arrived no later than about 500 ms after every reliable player entity creation, while the spectator object appeared roughly three frame periods later. The delay is therefore before spectator object creation and outside rendering; distinguishing a delayed server tick from a client replay queue still requires reading the `20941` tick/dispatch queue.

## Phase 14: spectator replay tick and application boundary

Static analysis of the decrypted x86-64 runtime image located the complete `20941` path for build `150535022`:

- `libg+0x10b4e30` returns the message type `20941`.
- `libg+0x10b4c70` deserializes the message. The two leading scalar fields are at `+0x98` and `+0x9c`; the command vector is at `+0xa0`, and the optional replay blob is at `+0xb0` with length at `+0xb8`.
- `libg+0xb09881` is the `20941` branch in the inbound semantic switch and reaches `libg+0xd2c7c0`.
- `libg+0xd2c7c0` reads `message+0x9c`, multiplies it by 10, reads `message+0x98`, and immediately calls `libg+0x10bb420` with the battle object and the message.
- `libg+0x10bb420` rejects only a target older than `battle+0x1bc`, stores the new target into `battle+0x1bc`, advances the replay simulation and applies the command objects. No fixed two-second timer or delayed callback exists on this direct path.
- The stable manager chain is `*(libg+0x1a85838) -> +0x20 -> +0x90`, and the resulting battle object's applied replay position is the signed 32-bit simulation tick at `+0x1bc`. It is not a millisecond field: live slope measurement gives `49.999 ms` per tick.

The final aligned test recorded 340 simulation ticks shared by the player and spectator instances. The same tick was first applied in the spectator P50 `1530.816 ms` and P95 `1546.794 ms` after the player. Contemporaneous samples most often showed a 30-tick gap, which at 50 ms per tick is exactly 1.5 seconds.

After mapping spectator tcpdump guest timestamps onto the host clock, 336 reliable `20941 -> applied tick` pairs measured P50 `15.737 ms` and P95 `30.608 ms`. The clock-sync absolute uncertainty was about 45 ms, but the direct call path and the consistent frame-by-frame relation exclude any additional fixed 1.5–2 second client timer. The spectator server stream already represents an intentionally delayed simulation position, and the client applies each arriving replay batch immediately.

Consequences:

- A virtual spectator cannot provide truly current opponent elixir; an exact value read there is about 1.5 seconds stale.
- Removing a client-side wait cannot recover that time because no such wait exists on the verified path.
- The low-latency opponent-elixir path must remain in the player client's live simulation state, or use explicitly labeled forward estimation corrected by live opponent deployment events.
- `tools/analyze_replay_latency.py` reproduces the timing statistics from the JSONL captures without retaining application payloads.
## Phase 15: Version-locked card data-ID catalog

The deck model and entity field at `+0xac` store stable content data IDs rather than process pointers. The locked asset pack uses Supercell raw LZMA assets: one property byte, a four-byte dictionary size, a four-byte uncompressed size, and a raw LZMA1 stream without the normal end marker. Decoding the three spell tables and applying the live update copy of `spells_characters.csv` produced 152 exact base-card records. The verified class bases are `26000000` for character cards, `27000000` for buildings, and `28000000` for other spells; empty CSV continuation rows do not consume an instance index.

Captured memory values validate the table order: `26000000` is Knight, `26000014` is Musketeer, `27000001` is Goblin Hut, `28000017` is Giant Snowball, and the live private-server update adds `26000106` as Ronin. The matching TID rows in `texts.csv`/`texts_patch.csv` provide English and Simplified Chinese names. The generated catalog is build- and update-hash locked and is now used to enrich hand, deployment, entity, JSON and SSE payloads.

This mapping distinguishes a card identity from a deployment action. A local hand rotation is a reliable deployment event when its deck index already has a data ID. A newly created entity exposes its source card, including many spawned children, so treating every entity creation as a new opponent spend would double count huts, witches, and group cards. Opponent spells have no normal unit entity. Therefore exact opponent action timing and spell identification remain dependent on the still-unresolved player-side action-application structure; unknown IDs and lazy `null` slots must not be guessed.

## Phase 16: exact player-side opponent mana and local-side normalization

The x86-64 native-method registration around `libg+0xcfd7de` maps `getMana` to `libg+0xcfdc40`. That wrapper resolves the current runtime player through `libg+0xd536e0` and finishes in `libg+0xf93df0`. The final getter reads signed `player+0x2f8` and performs the compiler's constant-multiply division by 10000, confirming a fixed-point mana field with $mana=raw/10000$.

Both players are available without heap scanning:

- `manager = *(libg+0x1a85838)`;
- `context = *(manager+0x20)`;
- `battle = *(context+0x90)`;
- `roster = *(battle+0xa8)`;
- the 1v1 runtime players are `*(roster+0xe0)` and `*(roster+0xe8)`;
- account-ID pointers begin at `roster+0x30`; the local account ID is at `(*(libg+0x1a85ac8))+0x20`.

The reader accepts the exact values only when the roster contains exactly two players, the local account ID matches one entry, both raw values are in $[0,100000]$, and the local raw integer agrees with the independently located UI elixir within one. Failure of any canary yields `null` and lets the explicitly labeled estimator take over.

The first bounded live validation recorded 868 API samples over 126.963 seconds in a 516,682-byte JSONL file. It observed opponent raw mana from `30196` through `100000`. A raw drop of `48220` was followed 142 ms later by entity card ID `26000106` (Ronin, five mana), and a drop of `29822` was followed 116 ms later by `26000039` (Mega Minion, three mana). These correlations prove that the card data ID can identify the deployed base card; they do not change the rule that child summons must not be counted as additional deployments.

Roster player index also supplies `local_arena_side`: index 0 is labeled home and index 1 away. Towers are rendered in relative own/opponent slots. Live validation showed that runtime entity X increases opposite to the home-side camera. Home-side unit and pending-deploy coordinates therefore use $(x',y')=(18-x,y)$, while the away-side 180-degree presentation cancels that horizontal reversal and uses $(x',y')=(x,32-y)$.

The earlier host-memory exhaustion was traced to materializing the entire roughly 25 MiB executable disassembly as millions of Capstone instruction objects. Static x86 tools now use read-only `mmap`, 1 MiB scan chunks, a 64 KiB disassembly-window limit and a 256 MiB working-set abort. The native-frame queue is bounded to four entries and the entity-address cache to 8192 entries. No future calibration step should call `list(disassembler.disasm(...))` over a complete image.

## Phase 17: dual runtime-player hand state

The roster runtime-player pointers are the same object type used by the existing hand accessors. `getCardByHandSlot` at `libg+0xf8fc70` begins by reading the visible deck index from `player+0x220`; `getDeckIndexByHandSlot` at `libg+0xf962a0` is the corresponding direct accessor. `getNextCard` at `libg+0xf967a0` uses the queue at `player+0x210`, whose front helper at `libg+0xf98070` reads `queue+0x20` when `queue+0x2c` is positive.

Wire v3 therefore carries one 64-byte player-hand record for each roster entry. Each record contains four hand indices, the next index, eight battle-scoped exact data IDs, direct/object identity masks and validity flags. The native helper checks these small structures every 5 ms and emits a hand-only frame only on change; entity discovery remains on the 60 Hz full-frame path. The local account ID maps roster order to `own` and `opponent`, so the same reader works for home and away.

The private server can leave identity entries at `-1` while the hand index is already valid. Such a slot is `unknown`, not empty. Only identities directly observed in the player's deck table or a validated card object may enter the per-battle cache. A conflicting exact value invalidates that deck index, and deployment entities or elixir drops are never used to fill it.

Tower lane labels and moving-unit positions do not share the same presentation convention. On the home camera the native X axis must be reversed for units, but the fixed tower slots are already in display coordinates, so the native princess-tower lane index is swapped before assigning the UI slot. Ownership is independent again: raw `side=0` means home, not necessarily local, and an explicit roster-derived `owner` always controls blue/red rendering.

Small-window disassembly of the locked runtime image further reproduces the non-mutating portion of both accessors. `getCardByHandSlot` obtains the deck index, follows `player+0x10 -> context+0x98`, selects the player entry using `player+0x78`, maps that entry through the six-slot provider and finally dispatches virtual slot `+0x38`. `getNextCard` uses the same provider path after reading the queue front. The helper does not call that virtual method; its final object layout and `card+0x40` result remain guarded by live canaries, and the direct deck table remains the production identity source until a controlled match validates the passive final pointer step.

A bounded live probe then separated a wrong offset from deliberately absent state. Across 389 fixed-size records from battle clock `0.848s` through `183.358s`, the local player had valid changing values at `player+0x220`, while the opponent hand array stayed exactly `[-1,-1,-1,-1]` for 372 records and the opponent queue was unavailable. The opponent `player+0x288` table did not contain a complete opening deck: it materialized from the first value at `22.086s` to all eight values at `86.389s`. No other value in the sampled player head or `player+0x200..0x31f` window supplied an opening identity mapping.

The provider's virtual `+0x38` target was `libg+0xfdcd50` with fingerprint `4156535089f34989fe488b07ff505889`. Static disassembly shows that it bounds-checks against a virtual count, then returns `*(container+0x20 + index*8)`; the matching count method at `libg+0xfdd8b0` reads `container+0x2c`. The v2 object-head capture established that the local container's eight stable `wrapper+0x10` objects all carry valid data IDs at `+0x40` from the opening frame. The opponent container holds eight null wrapper slots throughout live play and materializes all eight objects only on the result screen. Production therefore trusts the accessor-backed object mapping when present, but never treats a null opponent container as evidence for a guessed identity.

The evidence means the runtime-player path of a single player client does not expose the opponent's exact opening eight-card deck, current four indices, or next index during this tested battle. The eight object identities and the hidden hand/queue fields appeared only as the battle ended. Under the explicit no-fabrication rule, production reports `server_hidden` and preserves `null/unknown`; a separate bounded roster/account-object probe is required before claiming that another opening source exists.
