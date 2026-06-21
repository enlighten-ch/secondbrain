import { useEffect, useMemo, useRef, useState } from "react";
import ForceGraph3D from "3d-force-graph";
import * as THREE from "three";
import type { GraphCommand, GraphEdge, GraphFilters, GraphNode, PreparedGraph, RawGraph } from "./types";
import {
  allValue,
  defaultFilters,
  edgeAlpha,
  edgeEndpoints,
  edgeWidth,
  getNodeId,
  nodeColor,
  nodeRadius,
  prepareGraph,
  relationColor,
} from "./graphModel";
import { sampleGraph } from "./sampleGraph";

const GRAPH_PUBLIC_PATH = "/knowledge_graph.json";

export default function App() {
  const containerRef = useRef<HTMLDivElement | null>(null);
  const graphRef = useRef<any>(null);
  const rotationFrameRef = useRef<number | null>(null);
  const rotationLastTsRef = useRef<number | null>(null);
  const rotationAngleRef = useRef(0);
  const orbitTargetRef = useRef({ x: 0, y: 0, z: 0 });
  const [rawGraph, setRawGraph] = useState<RawGraph>(sampleGraph);
  const [sourceLabel, setSourceLabel] = useState("sample graph");
  const [filters, setFilters] = useState<GraphFilters>(defaultFilters);
  const [selectedId, setSelectedId] = useState<string | null>(null);
  const [recallQuery, setRecallQuery] = useState("");

  const graph = useMemo(() => prepareGraph(rawGraph, filters), [rawGraph, filters]);
  const selectedNode = useMemo(
    () => graph.nodes.find((node) => node.id === selectedId) || null,
    [graph.nodes, selectedId],
  );
  const highlight = useMemo(() => buildHighlight(graph, selectedId), [graph, selectedId]);
  const recallMatches = useMemo(() => findRecallMatches(graph.nodes, recallQuery), [graph.nodes, recallQuery]);

  useEffect(() => {
    fetch(GRAPH_PUBLIC_PATH)
      .then((response) => (response.ok ? response.json() : null))
      .then((data) => {
        if (isRawGraph(data)) {
          setRawGraph(data);
          setSourceLabel(GRAPH_PUBLIC_PATH);
        }
      })
      .catch(() => undefined);
  }, []);

  useEffect(() => {
    if (!containerRef.current || graphRef.current) return;
    const graphInstance = ForceGraph3D()(containerRef.current)
      .backgroundColor("#070a10")
      .nodeId("id")
      .nodeLabel((node: GraphNode) => nodeTooltip(node))
      .nodeResolution(18)
      .linkDirectionalArrowLength(2.8)
      .linkDirectionalArrowRelPos(1)
      .onNodeClick((node: GraphNode) => dispatchCommand({ type: "focusNode", nodeId: node.id }))
      .onBackgroundClick(() => dispatchCommand({ type: "clearFocus" }));

    graphRef.current = graphInstance;
    window.__secondbrainGraphCamera = () => {
      const camera = graphRef.current?.camera?.();
      return camera ? { x: camera.position.x, y: camera.position.y, z: camera.position.z } : null;
    };
    const resizeObserver = new ResizeObserver(() => resizeGraph());
    resizeObserver.observe(containerRef.current);
    resizeGraph();

    return () => {
      resizeObserver.disconnect();
      if (graphRef.current?._destructor) graphRef.current._destructor();
      graphRef.current = null;
      delete window.__secondbrainGraphCamera;
    };
  }, []);

  useEffect(() => {
    const graphInstance = graphRef.current;
    if (!graphInstance) return;
    graphInstance
      .graphData({
        nodes: graph.nodes.map((node) => ({ ...node })),
        links: graph.links.map((link) => ({ ...link })),
      })
      .nodeVal((node: GraphNode) => nodeRadius(node, filters.nodeSizeScale))
      .nodeColor((node: GraphNode) => visualNodeColor(node, selectedId, highlight.nodes))
      .nodeThreeObject((node: GraphNode) => createNodeSprite(node, filters, selectedId, highlight.nodes))
      .linkWidth((link: GraphEdge) => visualEdgeWidth(link, filters, highlight.links))
      .linkColor((link: GraphEdge) => visualEdgeColor(link, filters, selectedId, highlight.links))
      .linkDirectionalParticles((link: GraphEdge) => (highlight.links.has(edgeKey(link)) ? 3 : 0))
      .linkDirectionalParticleWidth((link: GraphEdge) => (highlight.links.has(edgeKey(link)) ? 2.2 : 0))
      .linkDirectionalParticleSpeed((link: GraphEdge) => 0.004 + (link.strength || 0.5) * 0.006);

    const chargeForce = graphInstance.d3Force?.("charge");
    if (chargeForce?.strength) {
      chargeForce.strength(filters.chargeStrength);
    }
    const linkForce = graphInstance.d3Force?.("link");
    if (linkForce?.distance) {
      linkForce.distance(filters.linkDistance);
    }
    if (!selectedId) {
      scheduleFitGraph();
    }
  }, [graph, filters, selectedId, highlight]);

  useEffect(() => {
    if (!filters.autoRotate) {
      stopAutoRotate();
      return undefined;
    }
    rotationLastTsRef.current = null;
    const tick = (timestamp: number) => {
      const graphInstance = graphRef.current;
      if (!graphInstance) {
        rotationFrameRef.current = requestAnimationFrame(tick);
        return;
      }
      const last = rotationLastTsRef.current ?? timestamp;
      const deltaSeconds = Math.min(0.08, Math.max(0, (timestamp - last) / 1000));
      rotationLastTsRef.current = timestamp;
      rotationAngleRef.current += filters.rotationRate * deltaSeconds;
      orbitCamera(graphInstance, filters.rotationAxis, rotationAngleRef.current);
      rotationFrameRef.current = requestAnimationFrame(tick);
    };
    rotationFrameRef.current = requestAnimationFrame(tick);
    return stopAutoRotate;
  }, [filters.autoRotate, filters.rotationAxis, filters.rotationRate]);

  function dispatchCommand(command: GraphCommand) {
    if (command.type === "clearFocus") {
      setSelectedId(null);
      return;
    }
    if (command.type === "filterProject") {
      setFilters((current) => ({ ...current, project: command.project }));
      return;
    }
    if (command.type === "filterArea") {
      setFilters((current) => ({ ...current, area: command.area }));
      return;
    }
    if (command.type === "focusNode") {
      setSelectedId(command.nodeId);
      flyToNode(command.nodeId);
    }
  }

  function resizeGraph() {
    const el = containerRef.current;
    const graphInstance = graphRef.current;
    if (!el || !graphInstance) return;
    graphInstance.width(el.clientWidth).height(el.clientHeight);
  }

  function scheduleFitGraph() {
    window.setTimeout(() => fitGraph(700), 450);
    window.setTimeout(() => fitGraph(900), 1300);
  }

  function fitGraph(duration = 900) {
    const graphInstance = graphRef.current;
    if (!graphInstance || graph.stats.visibleNodes === 0) return;
    const distance = Math.max(
      320,
      Math.min(2400, Math.sqrt(graph.stats.visibleNodes) * filters.linkDistance * 1.25),
    );
    graphInstance.cameraPosition(
      { x: distance * 0.18, y: distance * 0.12, z: distance },
      { x: 0, y: 0, z: 0 },
      duration,
    );
    orbitTargetRef.current = { x: 0, y: 0, z: 0 };
  }

  function flyToNode(nodeId: string) {
    const graphInstance = graphRef.current;
    if (!graphInstance) return;
    const node = graphInstance.graphData().nodes.find((item: GraphNode) => item.id === nodeId);
    if (!node) return;
    const distance = 88;
    const x = Number(node.x || 0);
    const y = Number(node.y || 0);
    const z = Number(node.z || 0);
    const length = Math.hypot(x, y, z) || 1;
    const ratio = 1 + distance / length;
    graphInstance.cameraPosition({ x: x * ratio, y: y * ratio, z: z * ratio }, node, 1200);
    orbitTargetRef.current = { x, y, z };
  }

  function stopAutoRotate() {
    if (rotationFrameRef.current !== null) {
      cancelAnimationFrame(rotationFrameRef.current);
      rotationFrameRef.current = null;
    }
    rotationLastTsRef.current = null;
  }

  function orbitCamera(graphInstance: any, axis: GraphFilters["rotationAxis"], angle: number) {
    const camera = graphInstance.camera?.();
    if (!camera) return;
    const target = orbitTargetRef.current;
    const dx = camera.position.x - target.x;
    const dy = camera.position.y - target.y;
    const dz = camera.position.z - target.z;
    const radius = Math.max(240, Math.hypot(dx, dy, dz));
    const vertical = Math.max(-radius * 0.78, Math.min(radius * 0.78, dy || radius * 0.12));
    const horizontalRadius = Math.max(180, Math.sqrt(Math.max(radius * radius - vertical * vertical, 1)));
    let position = {
      x: target.x + Math.sin(angle) * horizontalRadius,
      y: target.y + vertical,
      z: target.z + Math.cos(angle) * horizontalRadius,
    };
    if (axis === "x") {
      position = {
        x: target.x + vertical,
        y: target.y + Math.sin(angle) * horizontalRadius,
        z: target.z + Math.cos(angle) * horizontalRadius,
      };
    } else if (axis === "z") {
      position = {
        x: target.x + Math.sin(angle) * horizontalRadius,
        y: target.y + Math.cos(angle) * horizontalRadius,
        z: target.z + vertical,
      };
    }
    graphInstance.cameraPosition(position, target, 0);
  }

  async function loadFile(file: File) {
    const text = await file.text();
    const data = JSON.parse(text);
    if (!isRawGraph(data)) {
      throw new Error("Invalid graph JSON: expected { nodes: [], edges: [] }.");
    }
    setRawGraph(data);
    setSourceLabel(file.name);
    setSelectedId(null);
  }

  return (
    <main className="app-shell">
      <aside className="control-panel" aria-label="Graph controls">
        <div className="brand-block">
          <span className="eyebrow">Secondbrain</span>
          <h1>3D Knowledge Graph</h1>
        </div>

        <section className="panel-section">
          <label className="file-picker">
            <input
              type="file"
              accept="application/json,.json"
              onChange={(event) => {
                const file = event.target.files?.[0];
                if (file) loadFile(file).catch((error) => alert(error.message));
              }}
            />
            Load knowledge_graph.json
          </label>
          <p className="source-label">{sourceLabel}</p>
          <button className="secondary-action" type="button" onClick={() => fitGraph(900)}>
            Fit graph
          </button>
        </section>

        <section className="panel-section">
          <h2>Filters</h2>
          <SelectControl
            label="Project"
            value={filters.project}
            options={graph.projects}
            onChange={(project) => dispatchCommand({ type: "filterProject", project })}
          />
          <SelectControl
            label="Area"
            value={filters.area}
            options={graph.areas}
            onChange={(area) => dispatchCommand({ type: "filterArea", area })}
          />
          <SelectControl
            label="Relation"
            value={filters.relation}
            options={graph.relations}
            onChange={(relation) => setFilters((current) => ({ ...current, relation }))}
          />
          <RangeControl
            label="Min strength"
            value={filters.minStrength}
            min={0}
            max={1}
            step={0.01}
            onChange={(minStrength) => setFilters((current) => ({ ...current, minStrength }))}
          />
          <ToggleControl
            label="Graph-only links"
            checked={filters.includeGraphOnly}
            onChange={(includeGraphOnly) => setFilters((current) => ({ ...current, includeGraphOnly }))}
          />
          <ToggleControl
            label="Weak similarity"
            checked={filters.includeWeakSimilarity}
            onChange={(includeWeakSimilarity) => setFilters((current) => ({ ...current, includeWeakSimilarity }))}
          />
          <ToggleControl
            label="Isolated nodes"
            checked={filters.showIsolated}
            onChange={(showIsolated) => setFilters((current) => ({ ...current, showIsolated }))}
          />
        </section>

        <section className="panel-section">
          <h2>Forces</h2>
          <RangeControl
            label="Repel"
            value={filters.chargeStrength}
            min={-260}
            max={-20}
            step={5}
            onChange={(chargeStrength) => setFilters((current) => ({ ...current, chargeStrength }))}
          />
          <RangeControl
            label="Link distance"
            value={filters.linkDistance}
            min={30}
            max={220}
            step={5}
            onChange={(linkDistance) => setFilters((current) => ({ ...current, linkDistance }))}
          />
          <RangeControl
            label="Node scale"
            value={filters.nodeSizeScale}
            min={0.45}
            max={2.4}
            step={0.05}
            onChange={(nodeSizeScale) => setFilters((current) => ({ ...current, nodeSizeScale }))}
          />
          <RangeControl
            label="Link width"
            value={filters.linkWidthScale}
            min={0.2}
            max={3}
            step={0.05}
            onChange={(linkWidthScale) => setFilters((current) => ({ ...current, linkWidthScale }))}
          />
          <RangeControl
            label="Link opacity"
            value={filters.linkOpacityScale}
            min={0.2}
            max={1.4}
            step={0.05}
            onChange={(linkOpacityScale) => setFilters((current) => ({ ...current, linkOpacityScale }))}
          />
        </section>

        <section className="panel-section">
          <h2>Motion</h2>
          <ToggleControl
            label="Slow auto rotation"
            checked={filters.autoRotate}
            onChange={(autoRotate) => setFilters((current) => ({ ...current, autoRotate }))}
          />
          <label className="field">
            <span>Rotation axis</span>
            <select
              value={filters.rotationAxis}
              onChange={(event) =>
                setFilters((current) => ({
                  ...current,
                  rotationAxis: event.target.value as GraphFilters["rotationAxis"],
                }))
              }
            >
              <option value="y">Y axis</option>
              <option value="x">X axis</option>
              <option value="z">Z axis</option>
            </select>
          </label>
          <RangeControl
            label="Rotation rate"
            value={filters.rotationRate}
            min={0.01}
            max={0.35}
            step={0.01}
            onChange={(rotationRate) => setFilters((current) => ({ ...current, rotationRate }))}
          />
        </section>

        <section className="panel-section">
          <h2>Recall Focus</h2>
          <input
            className="search-input"
            value={recallQuery}
            placeholder="Search node title or path"
            onChange={(event) => setRecallQuery(event.target.value)}
          />
          <div className="recall-list">
            {recallMatches.map((node) => (
              <button key={node.id} className="recall-item" onClick={() => dispatchCommand({ type: "focusNode", nodeId: node.id })}>
                <span>{node.title}</span>
                <small>{node.project || node.area || node.type}</small>
              </button>
            ))}
          </div>
        </section>
      </aside>

      <section className="graph-stage">
        <div className="stats-strip">
          <Stat label="nodes" value={`${graph.stats.visibleNodes}/${graph.stats.rawNodes}`} />
          <Stat label="edges" value={`${graph.stats.visibleEdges}/${graph.stats.rawEdges}`} />
          <Stat label="max degree" value={String(graph.stats.maxDegree)} />
          <Stat label="selected" value={selectedNode?.title || "none"} wide />
        </div>
        <div className="graph-canvas" ref={containerRef} />
        {graph.stats.visibleNodes === 0 && (
          <div className="empty-state">No graph elements match the current filters.</div>
        )}
      </section>

      <aside className="detail-panel" aria-label="Selected node details">
        <h2>Selected Node</h2>
        {selectedNode ? (
          <NodeDetails node={selectedNode} graph={graph} onFocus={(nodeId) => dispatchCommand({ type: "focusNode", nodeId })} />
        ) : (
          <p className="muted">Click a node or use recall focus to inspect its neighborhood.</p>
        )}
      </aside>
    </main>
  );
}

function SelectControl({
  label,
  value,
  options,
  onChange,
}: {
  label: string;
  value: string;
  options: string[];
  onChange: (value: string) => void;
}) {
  return (
    <label className="field">
      <span>{label}</span>
      <select value={value} onChange={(event) => onChange(event.target.value)}>
        <option value={allValue()}>All</option>
        {options.map((option) => (
          <option value={option} key={option}>
            {option}
          </option>
        ))}
      </select>
    </label>
  );
}

function RangeControl({
  label,
  value,
  min,
  max,
  step,
  onChange,
}: {
  label: string;
  value: number;
  min: number;
  max: number;
  step: number;
  onChange: (value: number) => void;
}) {
  return (
    <label className="field range-field">
      <span>{label}</span>
      <input type="range" min={min} max={max} step={step} value={value} onChange={(event) => onChange(Number(event.target.value))} />
      <output>{Number.isInteger(value) ? value : value.toFixed(2)}</output>
    </label>
  );
}

function ToggleControl({
  label,
  checked,
  onChange,
}: {
  label: string;
  checked: boolean;
  onChange: (value: boolean) => void;
}) {
  return (
    <label className="toggle-field">
      <input type="checkbox" checked={checked} onChange={(event) => onChange(event.target.checked)} />
      <span>{label}</span>
    </label>
  );
}

function Stat({ label, value, wide = false }: { label: string; value: string; wide?: boolean }) {
  return (
    <div className={wide ? "stat stat-wide" : "stat"}>
      <span>{label}</span>
      <strong>{value}</strong>
    </div>
  );
}

function NodeDetails({
  node,
  graph,
  onFocus,
}: {
  node: GraphNode;
  graph: PreparedGraph;
  onFocus: (nodeId: string) => void;
}) {
  const neighbors = graph.links
    .filter((link) => edgeEndpoints(link).includes(node.id))
    .map((link) => {
      const [source, target] = edgeEndpoints(link);
      const neighborId = source === node.id ? target : source;
      return {
        link,
        node: graph.nodes.find((item) => item.id === neighborId),
      };
    })
    .filter((item) => item.node);

  return (
    <div className="node-details">
      <h3>{node.title}</h3>
      <dl>
        <dt>Path</dt>
        <dd>{node.path || node.id}</dd>
        <dt>Project</dt>
        <dd>{node.project || "none"}</dd>
        <dt>Area</dt>
        <dd>{node.area || "none"}</dd>
        <dt>Degree</dt>
        <dd>{node.degree}</dd>
        <dt>Weighted degree</dt>
        <dd>{node.weightedDegree.toFixed(2)}</dd>
      </dl>
      <h3>Linked Nodes</h3>
      <div className="neighbor-list">
        {neighbors.length ? (
          neighbors.map(({ link, node: neighbor }) => (
            <button key={`${node.id}-${neighbor?.id}-${link.relation}`} onClick={() => neighbor && onFocus(neighbor.id)}>
              <span>{neighbor?.title}</span>
              <small>
                {link.relation} · {Math.round((link.strength || link.confidence || 0) * 100)}%
              </small>
            </button>
          ))
        ) : (
          <p className="muted">No visible linked nodes under current filters.</p>
        )}
      </div>
    </div>
  );
}

function buildHighlight(graph: PreparedGraph, selectedId: string | null) {
  const nodes = new Set<string>();
  const links = new Set<string>();
  if (!selectedId) return { nodes, links };
  nodes.add(selectedId);
  for (const link of graph.links) {
    const [source, target] = edgeEndpoints(link);
    if (source === selectedId || target === selectedId) {
      nodes.add(source);
      nodes.add(target);
      links.add(edgeKey(link));
    }
  }
  return { nodes, links };
}

function visualNodeColor(node: GraphNode, selectedId: string | null, highlightNodes: Set<string>): string {
  if (!selectedId) return nodeColor(node);
  if (node.id === selectedId) return "#ffffff";
  if (highlightNodes.has(node.id)) return nodeColor(node);
  return "#1d2637";
}

function visualEdgeColor(
  edge: GraphEdge,
  filters: GraphFilters,
  selectedId: string | null,
  highlightLinks: Set<string>,
): string {
  const alpha = edgeAlpha(edge, filters.linkOpacityScale);
  if (!selectedId) return relationColor(edge.relation, alpha);
  if (highlightLinks.has(edgeKey(edge))) return relationColor(edge.relation, Math.min(1, alpha + 0.2));
  return "rgba(60, 70, 90, 0.08)";
}

function visualEdgeWidth(edge: GraphEdge, filters: GraphFilters, highlightLinks: Set<string>): number {
  const width = edgeWidth(edge, filters.linkWidthScale);
  return highlightLinks.has(edgeKey(edge)) ? width * 1.45 : width;
}

function edgeKey(edge: GraphEdge): string {
  const [source, target] = edgeEndpoints(edge);
  return `${source}|${edge.relation}|${target}`;
}

function findRecallMatches(nodes: GraphNode[], query: string): GraphNode[] {
  const text = query.trim().toLowerCase();
  if (!text) return nodes.slice(0, 5);
  return nodes
    .filter((node) => `${node.title} ${node.path} ${node.project} ${node.area}`.toLowerCase().includes(text))
    .slice(0, 8);
}

function nodeTooltip(node: GraphNode): string {
  return [
    node.title || node.id,
    node.project ? `Project: ${node.project}` : "",
    node.area ? `Area: ${node.area}` : "",
    `Degree: ${node.degree}`,
  ]
    .filter(Boolean)
    .join("\n");
}

const spriteMaterialCache = new Map<string, THREE.SpriteMaterial>();

function createNodeSprite(
  node: GraphNode,
  filters: GraphFilters,
  selectedId: string | null,
  highlightNodes: Set<string>,
): THREE.Sprite {
  const color = visualNodeColor(node, selectedId, highlightNodes);
  const dimmed = Boolean(selectedId && !highlightNodes.has(node.id));
  const radius = nodeRadius(node, filters.nodeSizeScale);
  const selected = node.id === selectedId;
  const size = selected ? radius * 5.2 : radius * 3.6;
  const material = getSpriteMaterial(color, dimmed ? 0.28 : selected ? 1 : 0.86);
  const sprite = new THREE.Sprite(material);
  sprite.scale.set(size, size, 1);
  return sprite;
}

function getSpriteMaterial(color: string, opacity: number): THREE.SpriteMaterial {
  const key = `${color}:${opacity.toFixed(2)}`;
  const cached = spriteMaterialCache.get(key);
  if (cached) return cached;
  const texture = makeCircleTexture(color);
  const material = new THREE.SpriteMaterial({
    map: texture,
    color: "#ffffff",
    transparent: true,
    opacity,
    depthWrite: false,
  });
  spriteMaterialCache.set(key, material);
  return material;
}

function makeCircleTexture(color: string): THREE.CanvasTexture {
  const canvas = document.createElement("canvas");
  canvas.width = 96;
  canvas.height = 96;
  const ctx = canvas.getContext("2d");
  if (!ctx) return new THREE.CanvasTexture(canvas);
  const gradient = ctx.createRadialGradient(48, 48, 4, 48, 48, 46);
  gradient.addColorStop(0, color);
  gradient.addColorStop(0.42, color);
  gradient.addColorStop(0.72, colorToRgba(color, 0.36));
  gradient.addColorStop(1, colorToRgba(color, 0));
  ctx.fillStyle = gradient;
  ctx.beginPath();
  ctx.arc(48, 48, 46, 0, Math.PI * 2);
  ctx.fill();
  ctx.strokeStyle = "rgba(255, 255, 255, 0.72)";
  ctx.lineWidth = 3;
  ctx.beginPath();
  ctx.arc(48, 48, 21, 0, Math.PI * 2);
  ctx.stroke();
  const texture = new THREE.CanvasTexture(canvas);
  texture.colorSpace = THREE.SRGBColorSpace;
  return texture;
}

function colorToRgba(color: string, alpha: number): string {
  const hex = color.startsWith("#") ? color.slice(1) : "";
  if (hex.length !== 6) return color;
  const r = parseInt(hex.slice(0, 2), 16);
  const g = parseInt(hex.slice(2, 4), 16);
  const b = parseInt(hex.slice(4, 6), 16);
  return `rgba(${r}, ${g}, ${b}, ${alpha})`;
}

function isRawGraph(value: unknown): value is RawGraph {
  if (!value || typeof value !== "object") return false;
  const graph = value as Partial<RawGraph>;
  return Array.isArray(graph.nodes) && Array.isArray(graph.edges);
}
