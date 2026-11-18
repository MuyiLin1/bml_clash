# BML Clash Workspace

This repository brings together snapshot copies of three projects as a shared
baseline:

- [ClashAI](./ClashAI/)
- [KataCR](./KataCR/)
- [cr-memory-reader](./cr-memory-reader/)

Each project retains its own README and project-specific license information.
This workspace uses the committed files from the three source repositories;
ignored and untracked local files are not included.

## Omitted from the public snapshot

The `cr-memory-reader` snapshot omits its Frida hooks and process memory
capture/dump scripts, as well as the `Rocca-reference` directory containing
third-party article copies. Those files remain in the original checkout and
source repository: [vegetableleaf/cr-memory-reader](https://github.com/vegetableleaf/cr-memory-reader).

## Source repositories

- [vegetableleaf/ClashAI](https://github.com/vegetableleaf/ClashAI)
- [vegetableleaf/KataCR](https://github.com/vegetableleaf/KataCR)
- [vegetableleaf/cr-memory-reader](https://github.com/vegetableleaf/cr-memory-reader)
