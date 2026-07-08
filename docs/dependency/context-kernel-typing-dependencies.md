---
title: Context Kernel Typing Dependencies
type: dependency-note
status: active
created: 2026-07-04
tags:
  - secondbrain-agent
  - context-kernel
  - typing
  - korean-ime
  - accessibility
---

# Context Kernel Typing Dependencies

## Purpose

The Context Kernel must capture the user's real typing context, including Korean IME-composed text when possible.

`xinput` can count key events and capture physical key symbols. For Korean typing, the preferred path is:

```text
keyboard/mouse events
  -> detect active IME
  -> compose xinput key symbols with the built-in 2-beolsik Hangul composer
  -> optionally read focused text through AT-SPI accessibility over gdbus
  -> show Korean text in terminal when available
```

## Required System Packages

The current implementation uses existing system tools instead of extra Python modules:

```bash
sudo apt install libglib2.0-bin at-spi2-core ibus ibus-hangul
```

Package roles:

- `libglib2.0-bin`: provides `gdbus`
- `at-spi2-core`: provides the accessibility bus used to read focused text
- `ibus`: input method framework
- `ibus-hangul`: Korean Hangul IME engine

Recommended for local automated testing:

```bash
sudo apt install xdotool
```

`xdotool` is not required for normal typing capture, but it is useful for safe reproduction tests because it can send test typing into a temporary window instead of the user's active files.

Current machine check on 2026-07-04:

```text
libglib2.0-bin installed
at-spi2-core installed
ibus installed
ibus-hangul installed
xdotool not installed; installing it from this Codex session failed because sudo requested an interactive password
```

No additional Python package is currently required. The built-in 2-beolsik composer handles common Hangul text such as:

```text
gksrmf -> 한글
dkssudgktpdy -> 안녕하세요
```

## Optional Python Packages

`pyatspi`, `PyGObject`, or `dbus-python` could provide cleaner Python APIs, but they are not required for the current implementation.

The project avoids adding them by default because the local runtime uses conda Python 3.13, where native GTK/D-Bus Python packages can require extra build dependencies.

## Runtime Requirements

The following must be true for Korean typing text capture:

- `XDG_SESSION_TYPE=x11` or an accessibility-compatible desktop session
- AT-SPI bus is running
- IBus Hangul engine is active when typing Korean
- Target app exposes focused text through accessibility

Quick checks:

```bash
gdbus call --session --dest org.a11y.Bus --object-path /org/a11y/bus --method org.a11y.Bus.GetAddress
ibus engine
```

Expected Korean IME output:

```text
hangul
```

## Limitations

Some Electron apps expose only partial accessibility trees unless accessibility support is enabled. In those cases, the Context Kernel still counts key events but may not get composed text until the app exposes focused text.

For VSCode, accessibility may improve after enabling screen reader/accessibility support in the app.
