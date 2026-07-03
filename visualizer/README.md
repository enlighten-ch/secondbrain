# Secondbrain Browser

Browser-based operations UI for `secondbrain-agent`. It includes the 3D Knowledge Graph viewer and operational status panels for the broader Secondbrain pipeline.

Primary inputs:

```text
_Agent/Graph/knowledge_graph.json
_Agent/Secondbrain/status.json
```

## Phase 1 Scope

Implemented:

- 3D force-directed graph using Three.js/WebGL via `3d-force-graph`
- node size based on degree and weighted degree
- edge width and opacity based on `strength` / `confidence`
- project, area, relation, strength, graph-only, weak-similarity, and isolated-node filters
- force controls for repel strength, link distance, node scale, link width, and link opacity
- node color modes for type/salience, project, area, and salience
- visible-node color legend
- selected node highlighting
- 1-hop neighbor highlighting
- multi-neighbor link highlighting for all direct neighbors of the selected node
- neural activation animation across selected-node links
- slow auto-rotation that pauses on node hover
- current settings save/load/reset plus JSON export/import
- evaluator live event bus subscription via SSE
- secondbrain status JSON loading and polling
- ChatGPT export ready notification display
- manual action command copy panel
- camera fly-to when a node is selected
- selected-node `obsidian://open` link back to the original Markdown note
- recall-style search box that focuses the matched node
- file upload for `knowledge_graph.json`

## Run

```bash
cd visualizer
npm install
npm run dev
```

Open:

```text
http://localhost:5174/
```

Use **Load knowledge_graph.json** and select the graph snapshot from the vault, for example:

```text
/home/enlighten/Documents/Obsidian/SecondBrain/_Agent/Graph/knowledge_graph.json
```

If `visualizer/public/knowledge_graph.json` exists, the app loads it automatically. Otherwise it starts with a small sample graph.

When you load a graph through **Load knowledge_graph.json**, the browser stores the snapshot in IndexedDB. On the next page load, Secondbrain Browser restores that last loaded graph before falling back to `visualizer/public/knowledge_graph.json`.

Use **Load status.json** for the operation state file, for example:

```text
/home/enlighten/Documents/Obsidian/SecondBrain/_Agent/Secondbrain/status.json
```

If `visualizer/public/status.json` exists, the app polls it every two seconds. The status panel shows user-required actions such as:

```text
새 ChatGPT data export가 준비되었습니다. 일반 브라우저에서 다운로드해주세요.
```

Action buttons call a localhost service when it is running:

```bash
secondbrain-agent browser-service
```

The service listens on:

```text
http://127.0.0.1:8766
```

It only accepts allowlisted Secondbrain actions such as `fetch-chatgpt-export`,
`secondbrain --once`, `process`, `classify-notes`, `link-notes`, and
`refresh-knowledge-graph`. If the service is not running, the UI shows the
fallback CLI command.

## Settings

The **Settings** panel stores only browser session settings. It does not modify the vault, notes, graph JSON, or status JSON.

- **Obsidian vault** sets the vault name used by the selected-node **Open in Obsidian** link.
- **Node color** switches the visible node palette between type/salience, project, area, and salience.
- **Save current** writes the current filters/rendering/motion values to browser `localStorage`.
- **Load saved** restores the saved browser settings.
- **Reset defaults** restores the built-in defaults for the current session.
- **Export JSON** copies the current settings into the JSON text area.
- **Import JSON** applies a pasted settings JSON after validation.

## Evaluator Live

The visualizer does not tail `evaluation_events.jsonl` for live updates. During
`secondbrain-agent evaluate-links`, the evaluator opens a local TCP/IP event bus:

```text
http://127.0.0.1:8765/events
```

This is a ROS-like topic over Server-Sent Events. The same process exposes
service-style endpoints:

```text
http://127.0.0.1:8765/state
http://127.0.0.1:8765/health
```

Use the **Evaluator Live** panel to enable or disable the subscription and edit
the topic URL. The currently evaluated source node, target node, and edge are
highlighted with a pulse while events arrive.

## Build And Check

```bash
cd visualizer
npm run build
```

The build runs TypeScript validation and creates a production bundle under `visualizer/dist/`.

## Visual Mapping

- node radius: degree, weighted degree, and salience
- node color: selected color mode, with default type/salience coloring
- edge width: `strength` / `confidence`
- edge opacity: `strength` / `confidence`
- link distance: inverse of `strength` / `confidence`, so stronger links pull nodes closer
- selected node: white
- selected node neighbors: original color
- selected node link pulse: neural activation brightens related links sequentially
- evaluator live edge: white/cyan pulse from event bus
- non-neighbor nodes and edges: dimmed

## Planned Phases

Phase 2: recall navigation

- expose a command API such as `focusNode(nodeId)`
- connect recall search results to camera fly-to
- animate relevant paths and edges when a recall result is opened

Phase 3: camera hand gestures

- use MediaPipe Hand Landmarker for webcam-based hand landmarks
- map gestures into graph commands:
  - pinch: select
  - open palm drag: rotate
  - two-hand spread: zoom
  - swipe: move across neighbors

Phase 4: smart glasses / XR

- add WebXR mode
- map gaze, controller, and hand-tracking input to the same graph command layer
- preserve the same `knowledge_graph.json` input contract
