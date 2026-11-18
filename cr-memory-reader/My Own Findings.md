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
