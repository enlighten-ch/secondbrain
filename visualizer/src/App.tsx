import { useEffect, useMemo, useRef, useState } from "react";
import ForceGraph3D from "3d-force-graph";
import * as THREE from "three";
import type {
  EvaluationEvent,
  GraphCommand,
  GraphEdge,
  GraphFilters,
  GraphNode,
  NodeColorMode,
  PreparedGraph,
  RawGraph,
  SecondbrainPipelineStage,
  SecondbrainStatus,
} from "./types";
import {
  allValue,
  colorOverrideKey,
  defaultFilters,
  edgeAlpha,
  edgeStrength,
  edgeEndpoints,
  edgeWidth,
  getNodeId,
  nodeColor,
  nodeColorLabel,
  nodeRadius,
  prepareGraph,
  relationColor,
} from "./graphModel";
import { sampleGraph } from "./sampleGraph";

const GRAPH_PUBLIC_PATH = "/knowledge_graph.json";
const STATUS_PUBLIC_PATH = "/status.json";
const SETTINGS_STORAGE_KEY = "secondbrain.visualizer.settings.v1";
const COLOR_SETTINGS_STORAGE_KEY = "secondbrain.visualizer.colors.v1";
const CYCLE_SETTINGS_STORAGE_KEY = "secondbrain.visualizer.cycle.v1";
const SETTINGS_SCHEMA_VERSION = "2026-06-27-v1";
const GRAPH_STORE_DB = "secondbrain-browser";
const GRAPH_STORE_NAME = "graph-cache";
const LAST_GRAPH_KEY = "last-knowledge-graph";
const DEFAULT_EVALUATION_TOPIC_URL = "http://127.0.0.1:8765/events";
const DEFAULT_BROWSER_SERVICE_URL = "http://127.0.0.1:8766";
const DEFAULT_OBSIDIAN_VAULT_NAME = "SecondBrain";
const STATUS_POLL_INTERVAL_MS = 2000;

export default function App() {
  const containerRef = useRef<HTMLDivElement | null>(null);
  const graphRef = useRef<any>(null);
  const rotationFrameRef = useRef<number | null>(null);
  const rotationLastTsRef = useRef<number | null>(null);
  const rotationAngleRef = useRef(0);
  const rotationAxisRef = useRef<GraphFilters["rotationAxis"]>(defaultFilters.rotationAxis);
  const rotationVectorRef = useRef(new THREE.Vector3(0, 1, 0));
  const interactionStartOffsetRef = useRef<THREE.Vector3 | null>(null);
  const userRotationAxisLockedRef = useRef(false);
  const userInteractionResumeTimerRef = useRef<number | null>(null);
  const fitGraphTimerRefs = useRef<number[]>([]);
  const userCameraPositionedRef = useRef(false);
  const orbitTargetRef = useRef({ x: 0, y: 0, z: 0 });
  const selectedIdRef = useRef<string | null>(null);
  const [rawGraph, setRawGraph] = useState<RawGraph>(sampleGraph);
  const [sourceLabel, setSourceLabel] = useState("sample graph");
  const [filters, setFilters] = useState<GraphFilters>(() => loadStoredFilters() || defaultFilters);
  const [obsidianVaultName, setObsidianVaultName] = useState(() => loadStoredObsidianVaultName());
  const [selectedId, setSelectedId] = useState<string | null>(null);
  const [selectedColorKey, setSelectedColorKey] = useState<string | null>(null);
  const [hoveredId, setHoveredId] = useState<string | null>(null);
  const [userCameraInteracting, setUserCameraInteracting] = useState(false);
  const [activationTick, setActivationTick] = useState(0);
  const [recallQuery, setRecallQuery] = useState("");
  const [settingsDraft, setSettingsDraft] = useState("");
  const [settingsMessage, setSettingsMessage] = useState("");
  const [evaluationLive, setEvaluationLive] = useState(true);
  const [evaluationTopicUrl, setEvaluationTopicUrl] = useState(DEFAULT_EVALUATION_TOPIC_URL);
  const [evaluationStatus, setEvaluationStatus] = useState("disconnected");
  const [evaluationEvent, setEvaluationEvent] = useState<EvaluationEvent | null>(null);
  const [evaluationPulseTick, setEvaluationPulseTick] = useState(0);
  const [secondbrainStatus, setSecondbrainStatus] = useState<SecondbrainStatus | null>(null);
  const [statusSourceLabel, setStatusSourceLabel] = useState("status not loaded");
  const [statusAutoPoll, setStatusAutoPoll] = useState(true);
  const [actionMessage, setActionMessage] = useState("");
  const [actionStates, setActionStates] = useState<Record<string, BrowserActionState>>({});
  const [notifications, setNotifications] = useState<BrowserNotification[]>([]);
  const [cycleSettings, setCycleSettings] = useState<BrowserCycleSettings>(() => loadCycleSettings());
  const [cycleNextRunAt, setCycleNextRunAt] = useState<number | null>(() =>
    loadCycleSettings().enabled ? Date.now() + loadCycleSettings().intervalMinutes * 60_000 : null,
  );
  const [cycleNow, setCycleNow] = useState(Date.now());
  const [browserServiceUrl, setBrowserServiceUrl] = useState(DEFAULT_BROWSER_SERVICE_URL);
  const [browserServiceStatus, setBrowserServiceStatus] = useState("unchecked");
  const [browserActions, setBrowserActions] = useState<BrowserAction[]>(defaultBrowserActions(""));
  const [graphSettling, setGraphSettling] = useState(false);
  const actionPollTimerRef = useRef<number | null>(null);
  const notificationIdRef = useRef(0);
  const lastStatusNotificationKeyRef = useRef("");

  const graph = useMemo(
    () => prepareGraph(rawGraph, filters),
    [
      rawGraph,
      filters.project,
      filters.area,
      filters.relation,
      filters.minStrength,
      filters.includeGraphOnly,
      filters.includeWeakSimilarity,
      filters.showIsolated,
    ],
  );
  const selectedNode = useMemo(
    () => graph.nodes.find((node) => node.id === selectedId) || null,
    [graph.nodes, selectedId],
  );
  const highlight = useMemo(
    () => buildHighlight(graph, selectedId, filters.showMultiNeighborLinks),
    [graph, selectedId, filters.showMultiNeighborLinks],
  );
  const nodeColorLegend = useMemo(
    () => buildNodeColorLegend(graph.nodes, filters.nodeColorMode, filters.nodeColorOverrides),
    [graph.nodes, filters.nodeColorMode, filters.nodeColorOverrides],
  );
  const colorFocusNodes = useMemo(
    () => buildColorFocusNodes(graph.nodes, filters.nodeColorMode, selectedColorKey),
    [graph.nodes, filters.nodeColorMode, selectedColorKey],
  );
  const recallMatches = useMemo(() => findRecallMatches(graph.nodes, recallQuery), [graph.nodes, recallQuery]);

  useEffect(() => {
    let closed = false;
    loadGraphFromService()
      .then((loadedService) => {
        if (closed || loadedService) return true;
        return loadLastGraph().then((stored) => {
          if (closed) return true;
          if (stored?.graph && isRawGraph(stored.graph)) {
            userCameraPositionedRef.current = false;
            setRawGraph(stored.graph);
            setSourceLabel(stored.label || "last loaded graph");
            return true;
          }
          return false;
        });
      })
      .then((stored) => {
        if (closed || stored) return;
        fetch(GRAPH_PUBLIC_PATH)
          .then((response) => (response.ok ? response.json() : null))
          .then((data) => {
            if (!closed && isRawGraph(data)) {
              userCameraPositionedRef.current = false;
              setRawGraph(data);
              setSourceLabel(GRAPH_PUBLIC_PATH);
            }
          })
          .catch(() => undefined);
      })
      .catch(() => undefined);
    return () => {
      closed = true;
    };
  }, [browserServiceUrl]);

  useEffect(() => {
    if (!statusAutoPoll) return undefined;
    const loadStatus = () => {
      refreshSecondbrainStatus().catch(() => undefined);
      refreshBrowserProcesses().catch(() => undefined);
    };
    loadStatus();
    const timer = window.setInterval(loadStatus, STATUS_POLL_INTERVAL_MS);
    return () => {
      window.clearInterval(timer);
    };
  }, [statusAutoPoll, browserServiceUrl]);

  useEffect(() => {
    loadBrowserSettings().catch(() => undefined);
  }, [browserServiceUrl]);

  useEffect(() => {
    localStorage.setItem(CYCLE_SETTINGS_STORAGE_KEY, JSON.stringify(cycleSettings));
  }, [cycleSettings]);

  useEffect(() => {
    if (!cycleSettings.enabled) {
      setCycleNextRunAt(null);
      return undefined;
    }
    if (!cycleNextRunAt) {
      setCycleNextRunAt(Date.now() + cycleSettings.intervalMinutes * 60_000);
    }
    const timer = window.setInterval(() => {
      const now = Date.now();
      setCycleNow(now);
      const nextRunAt = cycleNextRunAt || now + cycleSettings.intervalMinutes * 60_000;
      if (now < nextRunAt) return;
      const action = browserActions.find((item) => item.id === "secondbrain_once");
      const currentState = actionStates.secondbrain_once?.status;
      if (!action || currentState === "running") {
        setCycleNextRunAt(now + 30_000);
        return;
      }
      runBrowserAction(action);
      setCycleNextRunAt(now + cycleSettings.intervalMinutes * 60_000);
    }, 1000);
    return () => window.clearInterval(timer);
  }, [cycleSettings, cycleNextRunAt, browserActions, actionStates.secondbrain_once?.status]);

  useEffect(() => {
    selectedIdRef.current = selectedId;
  }, [selectedId]);

  useEffect(
    () => () => {
      if (actionPollTimerRef.current !== null) {
        window.clearInterval(actionPollTimerRef.current);
        actionPollTimerRef.current = null;
      }
    },
    [],
  );

  useEffect(() => {
    rotationAxisRef.current = filters.rotationAxis;
    if (!userRotationAxisLockedRef.current) {
      rotationVectorRef.current.copy(axisVector(filters.rotationAxis));
    }
  }, [filters.rotationAxis]);

  useEffect(() => {
    setSelectedColorKey(null);
  }, [filters.nodeColorMode]);

  useEffect(() => {
    if (!containerRef.current || graphRef.current) return;
    const graphInstance = ForceGraph3D()(containerRef.current)
      .backgroundColor("#070a10")
      .nodeId("id")
      .nodeLabel((node: GraphNode) => nodeTooltip(node))
      .nodeResolution(10)
      .linkDirectionalArrowLength(0)
      .linkDirectionalArrowRelPos(1)
      .onNodeClick((node: GraphNode) => dispatchCommand({ type: "focusNode", nodeId: node.id }))
      .onNodeHover((node: GraphNode | null) => setHoveredId(node?.id ?? null))
      .onBackgroundClick(() => dispatchCommand({ type: "clearFocus" }));

    graphRef.current = graphInstance;
    const renderer = graphInstance.renderer?.();
    renderer?.setPixelRatio?.(Math.min(window.devicePixelRatio || 1, 1.5));
    window.__secondbrainGraphCamera = () => {
      const camera = graphRef.current?.camera?.();
      return camera ? { x: camera.position.x, y: camera.position.y, z: camera.position.z } : null;
    };
    const resizeObserver = new ResizeObserver(() => resizeGraph());
    resizeObserver.observe(containerRef.current);
    const controls = graphInstance.controls?.();
    if (controls) {
      controls.enableDamping = true;
      controls.dampingFactor = 0.08;
    }
    const handleControlStart = () => beginUserCameraInteraction(true);
    const handleControlEnd = () => endUserCameraInteraction(900, true);
    controls?.addEventListener?.("start", handleControlStart);
    controls?.addEventListener?.("end", handleControlEnd);
    const container = containerRef.current;
    const handlePointerDown = (event: PointerEvent) => {
      if (event.button === 0) beginUserCameraInteraction(true);
    };
    const handlePointerUp = () => endUserCameraInteraction(900, true);
    const handleWheel = () => {
      beginUserCameraInteraction(false);
      endUserCameraInteraction(700, false);
    };
    const handleTouchStart = () => beginUserCameraInteraction(true);
    const handleTouchEnd = () => endUserCameraInteraction(900, true);
    container.addEventListener("pointerdown", handlePointerDown);
    container.addEventListener("wheel", handleWheel, { passive: true });
    container.addEventListener("touchstart", handleTouchStart, { passive: true });
    window.addEventListener("pointerup", handlePointerUp);
    window.addEventListener("touchend", handleTouchEnd);
    resizeGraph();

    return () => {
      controls?.removeEventListener?.("start", handleControlStart);
      controls?.removeEventListener?.("end", handleControlEnd);
      container.removeEventListener("pointerdown", handlePointerDown);
      container.removeEventListener("wheel", handleWheel);
      container.removeEventListener("touchstart", handleTouchStart);
      window.removeEventListener("pointerup", handlePointerUp);
      window.removeEventListener("touchend", handleTouchEnd);
      if (userInteractionResumeTimerRef.current !== null) {
        window.clearTimeout(userInteractionResumeTimerRef.current);
        userInteractionResumeTimerRef.current = null;
      }
      clearPendingFitGraph();
      resizeObserver.disconnect();
      if (graphRef.current?._destructor) graphRef.current._destructor();
      graphRef.current = null;
      delete window.__secondbrainGraphCamera;
    };
  }, []);

  useEffect(() => {
    const graphInstance = graphRef.current;
    if (!graphInstance) return;
    setGraphSettling(true);
    const settleTimer = window.setTimeout(() => setGraphSettling(false), Math.max(0, filters.settleSeconds) * 1000);
    graphInstance
      .graphData({
        nodes: graph.nodes.map((node) => ({ ...node })),
        links: graph.links.map((link) => ({ ...link })),
      })
      .nodeVal((node: GraphNode) => nodeRadius(node, filters.nodeSizeScale))
      .linkDirectionalParticleSpeed((link: GraphEdge) => 0.004 + (link.strength || 0.5) * 0.006);
    if (typeof graphInstance.cooldownTicks === "function") {
      graphInstance.cooldownTicks(filters.performanceMode ? 80 : 180);
    }
    if (typeof graphInstance.d3AlphaDecay === "function") {
      graphInstance.d3AlphaDecay(filters.performanceMode ? 0.045 : 0.025);
    }
    if (typeof graphInstance.d3VelocityDecay === "function") {
      graphInstance.d3VelocityDecay(filters.performanceMode ? 0.52 : 0.4);
    }

    const chargeForce = graphInstance.d3Force?.("charge");
    if (chargeForce?.strength) {
      chargeForce.strength(filters.chargeStrength);
    }
    const linkForce = graphInstance.d3Force?.("link");
    if (linkForce?.distance) {
      linkForce.distance((link: GraphEdge) => linkDistanceForStrength(link, filters.linkDistance));
    }
    if (!selectedIdRef.current) {
      scheduleFitGraph();
    }
    return () => window.clearTimeout(settleTimer);
  }, [graph, filters.chargeStrength, filters.linkDistance, filters.nodeSizeScale, filters.settleSeconds]);

  useEffect(() => {
    const graphInstance = graphRef.current;
    if (!graphInstance) return;
    graphInstance
      .nodeColor((node: GraphNode) =>
        visualNodeColor(
          node,
          selectedId,
          highlight.nodeWeights,
          evaluationEvent,
          filters.nodeColorMode,
          filters.nodeColorOverrides,
          colorFocusNodes,
        ),
      )
      .nodeThreeObject((node: GraphNode) =>
        createNodeSprite(
          node,
          filters,
          selectedId,
          highlight,
          activationTick,
          evaluationEvent,
          evaluationPulseTick,
          graphSettling,
          colorFocusNodes,
        ),
      )
      .linkWidth((link: GraphEdge) =>
        visualEdgeWidth(link, filters, highlight, activationTick, evaluationEvent, evaluationPulseTick, colorFocusNodes),
      )
      .linkDirectionalArrowLength((link: GraphEdge) =>
        graphSettling && filters.performanceMode
          ? 0
          : visualArrowLength(link, selectedId, highlight, evaluationEvent, colorFocusNodes),
      )
      .linkColor((link: GraphEdge) =>
        visualEdgeColor(link, filters, selectedId, highlight, activationTick, evaluationEvent, evaluationPulseTick, colorFocusNodes)
      )
      .linkDirectionalParticles((link: GraphEdge) =>
        graphSettling && filters.performanceMode
          ? 0
          : highlightParticleCount(link, highlight, activationTick, filters, evaluationEvent, colorFocusNodes)
      )
      .linkDirectionalParticleWidth((link: GraphEdge) =>
        highlightParticleWidth(link, highlight, activationTick, filters, evaluationEvent, evaluationPulseTick, colorFocusNodes)
      );
    if (typeof graphInstance.linkDirectionalParticleColor === "function") {
      graphInstance.linkDirectionalParticleColor((link: GraphEdge) =>
        visualParticleColor(link, selectedId, highlight, activationTick, filters, evaluationEvent, colorFocusNodes),
      );
    }
  }, [filters, selectedId, highlight, activationTick, evaluationEvent, evaluationPulseTick, graphSettling, colorFocusNodes]);

  useEffect(() => {
    clearNodeSpriteCaches();
    graphRef.current?.refresh?.();
  }, [filters.nodeColorOverrides, filters.nodeColorMode]);

  useEffect(() => {
    if (!filters.autoRotate || hoveredId || userCameraInteracting) {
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
      orbitCamera(graphInstance, rotationVectorRef.current, filters.rotationRate * deltaSeconds);
      rotationFrameRef.current = requestAnimationFrame(tick);
    };
    rotationFrameRef.current = requestAnimationFrame(tick);
    return stopAutoRotate;
  }, [filters.autoRotate, filters.rotationAxis, filters.rotationRate, hoveredId, userCameraInteracting]);

  useEffect(() => {
    if (!filters.neuralActivation || !selectedId || highlight.linkCount === 0) {
      return undefined;
    }
    const intervalMs = Math.max(90, Math.round(1000 / Math.max(0.1, filters.activationRate)));
    const timer = window.setInterval(() => setActivationTick((current) => current + 1), intervalMs);
    return () => window.clearInterval(timer);
  }, [filters.neuralActivation, filters.activationRate, selectedId, highlight.linkCount]);

  useEffect(() => {
    if (!evaluationLive) {
      setEvaluationStatus("disabled");
      return undefined;
    }
    setEvaluationStatus("connecting");
    const source = new EventSource(evaluationTopicUrl);
    source.onopen = () => setEvaluationStatus("connected");
    source.onmessage = (message) => {
      try {
        const data = JSON.parse(message.data) as EvaluationEvent;
        setEvaluationEvent(data);
        setEvaluationStatus("connected");
      } catch {
        setEvaluationStatus("bad event");
      }
    };
    source.onerror = () => setEvaluationStatus("disconnected");
    return () => source.close();
  }, [evaluationLive, evaluationTopicUrl]);

  useEffect(() => {
    if (!evaluationLive || !evaluationEvent || !evaluationEvent.source || !evaluationEvent.target) {
      return undefined;
    }
    const timer = window.setInterval(() => setEvaluationPulseTick((current) => current + 1), 140);
    return () => window.clearInterval(timer);
  }, [evaluationLive, evaluationEvent]);

  useEffect(() => {
    if (selectedId) {
      flyToNode(selectedId, filters.showMultiNeighborLinks);
    }
  }, [filters.showMultiNeighborLinks]);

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
      clearPendingFitGraph();
      setSelectedId(command.nodeId);
      flyToNode(command.nodeId, filters.showMultiNeighborLinks);
    }
  }

  function resizeGraph() {
    const el = containerRef.current;
    const graphInstance = graphRef.current;
    if (!el || !graphInstance) return;
    graphInstance.width(el.clientWidth).height(el.clientHeight);
  }

  function scheduleFitGraph() {
    clearPendingFitGraph();
    if (userCameraPositionedRef.current || userCameraInteracting) return;
    const first = window.setTimeout(() => {
      fitGraph(700, { automatic: true });
    }, 450);
    const second = window.setTimeout(() => {
      fitGraph(900, { automatic: true });
    }, 1300);
    fitGraphTimerRefs.current = [first, second];
  }

  function clearPendingFitGraph() {
    for (const timer of fitGraphTimerRefs.current) {
      window.clearTimeout(timer);
    }
    fitGraphTimerRefs.current = [];
  }

  function fitGraph(duration = 900, options: { automatic?: boolean } = {}) {
    if (options.automatic && (userCameraPositionedRef.current || userCameraInteracting)) return;
    if (!options.automatic) {
      clearPendingFitGraph();
      userCameraPositionedRef.current = false;
    }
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

  function flyToNode(nodeId: string, includeNeighbors: boolean) {
    const graphInstance = graphRef.current;
    if (!graphInstance) return;
    const graphData = graphInstance.graphData();
    const node = graphData.nodes.find((item: GraphNode) => item.id === nodeId);
    if (!node) return;
    const x = Number(node.x || 0);
    const y = Number(node.y || 0);
    const z = Number(node.z || 0);
    const neighborIds: Set<string> = includeNeighbors
      ? new Set<string>(
          graphData.links
            .filter((link: GraphEdge) => edgeEndpoints(link).includes(nodeId))
            .flatMap((link: GraphEdge) => edgeEndpoints(link))
            .filter((id: string) => id !== nodeId),
        )
      : new Set<string>();
    const neighborSpread = [...neighborIds].reduce<number>((maxDistance, neighborId) => {
      const neighbor = graphData.nodes.find((item: GraphNode) => item.id === neighborId);
      if (!neighbor) return maxDistance;
      const dx = Number(neighbor.x || 0) - x;
      const dy = Number(neighbor.y || 0) - y;
      const dz = Number(neighbor.z || 0) - z;
      return Math.max(maxDistance, Math.hypot(dx, dy, dz));
    }, 0);
    const distance = includeNeighbors ? Math.max(120, Math.min(760, neighborSpread * 1.65 + 100)) : 88;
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

  function beginUserCameraInteraction(trackRotation: boolean) {
    if (userInteractionResumeTimerRef.current !== null) {
      window.clearTimeout(userInteractionResumeTimerRef.current);
      userInteractionResumeTimerRef.current = null;
    }
    clearPendingFitGraph();
    userCameraPositionedRef.current = true;
    if (trackRotation && !interactionStartOffsetRef.current) {
      interactionStartOffsetRef.current = currentCameraOffset(graphRef.current);
    }
    stopAutoRotate();
    setUserCameraInteracting(true);
  }

  function endUserCameraInteraction(delayMs = 900, trackRotation = true) {
    if (userInteractionResumeTimerRef.current !== null) {
      window.clearTimeout(userInteractionResumeTimerRef.current);
    }
    userInteractionResumeTimerRef.current = window.setTimeout(() => {
      if (trackRotation) {
        syncRotationFromUserInteraction(graphRef.current, rotationAxisRef.current);
      }
      setUserCameraInteracting(false);
      userInteractionResumeTimerRef.current = null;
    }, delayMs);
  }

  function syncRotationFromUserInteraction(graphInstance: any, axis: GraphFilters["rotationAxis"]) {
    const camera = graphInstance?.camera?.();
    if (!camera) return;
    const target = orbitTargetRef.current;
    const dx = camera.position.x - target.x;
    const dy = camera.position.y - target.y;
    const dz = camera.position.z - target.z;
    const startOffset = interactionStartOffsetRef.current;
    const endOffset = currentCameraOffset(graphInstance);
    if (startOffset && endOffset) {
      const inferredAxis = startOffset.clone().cross(endOffset);
      if (Number.isFinite(inferredAxis.x) && inferredAxis.lengthSq() > 0.0001) {
        rotationVectorRef.current.copy(inferredAxis.normalize());
        userRotationAxisLockedRef.current = true;
      }
    }
    interactionStartOffsetRef.current = null;
    if (axis === "x") {
      rotationAngleRef.current = Math.atan2(dy, dz);
      return;
    }
    if (axis === "z") {
      rotationAngleRef.current = Math.atan2(dx, dy);
      return;
    }
    rotationAngleRef.current = Math.atan2(dx, dz);
  }

  function currentCameraOffset(graphInstance: any): THREE.Vector3 | null {
    const camera = graphInstance?.camera?.();
    if (!camera) return null;
    const target = orbitTargetRef.current;
    return camera.position.clone().sub(new THREE.Vector3(target.x, target.y, target.z));
  }

  function orbitCamera(graphInstance: any, axisVectorValue: THREE.Vector3, deltaAngle: number) {
    const camera = graphInstance.camera?.();
    if (!camera) return;
    const controls = graphInstance.controls?.();
    const target = orbitTargetRef.current;
    const targetVector = new THREE.Vector3(target.x, target.y, target.z);
    const offset = camera.position.clone().sub(targetVector);
    const axis = axisVectorValue.clone().normalize();
    if (!Number.isFinite(axis.x) || axis.lengthSq() < 0.0001) return;
    const quaternion = new THREE.Quaternion().setFromAxisAngle(axis, deltaAngle);
    offset.applyQuaternion(quaternion);
    camera.up.applyQuaternion(quaternion).normalize();
    const position = targetVector.add(offset);
    camera.position.copy(position);
    camera.lookAt(target.x, target.y, target.z);
    if (controls?.target?.set) {
      controls.target.set(target.x, target.y, target.z);
      controls.update?.();
    } else {
      camera.updateProjectionMatrix?.();
    }
  }

  async function loadFile(file: File) {
    const text = await file.text();
    const data = JSON.parse(text);
    if (!isRawGraph(data)) {
      throw new Error("Invalid graph JSON: expected { nodes: [], edges: [] }.");
    }
    userCameraPositionedRef.current = false;
    setRawGraph(data);
    setSourceLabel(file.name);
    setSelectedId(null);
    saveLastGraph(data, file.name).catch(() => undefined);
  }

  async function loadGraphFromService(): Promise<boolean> {
    try {
      const serviceBase = browserServiceUrl.replace(/\/$/, "");
      const response = await fetch(`${serviceBase}/graph?t=${Date.now()}`, { cache: "no-store" });
      const result = response.ok ? await response.json() : null;
      const data = result?.graph;
      if (!isRawGraph(data)) return false;
      userCameraPositionedRef.current = false;
      setRawGraph(data);
      setSourceLabel(`${serviceBase}/graph`);
      setSelectedId(null);
      saveLastGraph(data, "browser-service graph").catch(() => undefined);
      return true;
    } catch {
      return false;
    }
  }

  async function loadStatusFile(file: File) {
    const text = await file.text();
    const data = JSON.parse(text);
    if (!isSecondbrainStatus(data)) {
      throw new Error("Invalid status JSON.");
    }
    setSecondbrainStatus(data);
    setStatusSourceLabel(file.name);
    enqueueStatusNotification(data);
  }

  async function refreshSecondbrainStatus() {
    const serviceBase = browserServiceUrl.replace(/\/$/, "");
    try {
      const serviceResponse = await fetch(`${serviceBase}/status?t=${Date.now()}`, { cache: "no-store" });
      const serviceData = serviceResponse.ok ? await serviceResponse.json() : null;
      const status = isSecondbrainStatus(serviceData?.status) ? serviceData.status : null;
      if (status) {
        setSecondbrainStatus(status);
        setStatusSourceLabel(`${serviceBase}/status`);
        setBrowserServiceStatus("connected");
        enqueueStatusNotification(status);
        return;
      }
    } catch {
      // Fall back to the Vite public status file for static deployments.
    }
    const response = await fetch(`${STATUS_PUBLIC_PATH}?t=${Date.now()}`, { cache: "no-store" });
    const data = response.ok ? await response.json() : null;
    if (isSecondbrainStatus(data)) {
      setSecondbrainStatus(data);
      setStatusSourceLabel(STATUS_PUBLIC_PATH);
      enqueueStatusNotification(data);
    }
  }

  async function refreshBrowserProcesses() {
    const response = await fetch(`${browserServiceUrl.replace(/\/$/, "")}/processes`, { cache: "no-store" });
    const result = await response.json();
    if (!response.ok || !result.ok || !Array.isArray(result.processes)) return;
    syncActionStatesFromProcesses(result.processes as BrowserProcessStatus[]);
  }

  async function loadBrowserSettings() {
    const response = await fetch(`${browserServiceUrl.replace(/\/$/, "")}/settings`, { cache: "no-store" });
    const result = await response.json();
    if (!response.ok || !result.ok || !result.settings) return;
    const settings = result.settings as BrowserConfigSettings;
    if (settings.filters && typeof settings.filters === "object") {
      const nextFilters = coerceGraphFilters({ ...defaultFilters, ...settings.filters });
      if (nextFilters) {
        setFilters(nextFilters);
      }
    }
    if (settings.cycle && typeof settings.cycle === "object") {
      setCycleSettings({
        enabled: Boolean(settings.cycle.enabled),
        intervalMinutes: numberSetting(settings.cycle.intervalMinutes, 360, 5, 1440),
      });
    }
  }

  function syncActionStatesFromProcesses(processes: BrowserProcessStatus[]) {
    const nextStates: Record<string, BrowserActionState> = {};
    for (const process of processes) {
      const actionId = process.action || actionIdFromProcessId(process.process_id);
      if (!actionId) continue;
      const previous = nextStates[actionId];
      if (previous?.status === "running" && !process.running) continue;
      nextStates[actionId] = {
        status: process.running ? "running" : process.returncode === 0 ? "completed" : "failed",
        detail: process.process_id,
        updatedAt: new Date().toISOString(),
      };
    }
    setActionStates((current) => ({ ...current, ...nextStates }));
  }

  function enqueueStatusNotification(status: SecondbrainStatus) {
    const notification = notificationFromStatus(status);
    if (!notification) return;
    const key = [
      status.updated_at || "",
      status.last_gpt_export_fetch_status || "",
      status.user_action_required || "",
      notification.title,
      notification.message,
    ].join("|");
    if (lastStatusNotificationKeyRef.current === key) return;
    lastStatusNotificationKeyRef.current = key;
    pushNotification(notification);
  }

  function pushNotification(input: Omit<BrowserNotification, "id" | "createdAt">) {
    const next: BrowserNotification = {
      ...input,
      id: `notification-${notificationIdRef.current++}`,
      createdAt: new Date().toISOString(),
    };
    setNotifications((current) => [next, ...current].slice(0, 6));
  }

  function dismissNotification(id: string) {
    setNotifications((current) => current.filter((item) => item.id !== id));
  }

  async function copyCommand(command: string) {
    try {
      await navigator.clipboard.writeText(command);
      setActionMessage(`Copied: ${command}`);
    } catch {
      setActionMessage(command);
    }
  }

  async function runBrowserAction(action: BrowserAction) {
    let params: Record<string, string> = {};
    if (action.requires_zip_path) {
      const zipPath = window.prompt("Downloaded ChatGPT export zip path", "~/Downloads/chatgpt-export.zip");
      if (!zipPath) return;
      params = { zip_path: zipPath };
    }
    try {
      const response = await fetch(`${browserServiceUrl.replace(/\/$/, "")}/actions`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ action: action.id, params }),
      });
      const result = await response.json();
      if (!response.ok || !result.ok) {
        throw new Error(result.error || `HTTP ${response.status}`);
      }
      setBrowserServiceStatus("connected");
      const processLabel = result.process_id || String(result.pid || "");
      const alreadyRunning = Boolean(result.already_running);
      setActionMessage(`${alreadyRunning ? "Already running" : "Started"} ${action.label} (${processLabel})`);
      updateActionState(action.id, {
        status: "running",
        detail: processLabel,
        updatedAt: new Date().toISOString(),
      });
      pushNotification({
        severity: "info",
        title: alreadyRunning ? `${action.label} already running` : `${action.label} started`,
        message: processLabel,
      });
      if (result.process_id) {
        watchBrowserProcess(String(result.process_id), action);
      }
    } catch (error) {
      setBrowserServiceStatus("unavailable");
      setActionMessage(
        `Service unavailable. Start: secondbrain-agent browser-service. Fallback command: ${action.command}`,
      );
      pushNotification({
        severity: "error",
        title: "Action service unavailable",
        message: `Start secondbrain-agent browser-service, then retry ${action.label}.`,
      });
      updateActionState(action.id, {
        status: "failed",
        detail: "action service unavailable",
        updatedAt: new Date().toISOString(),
      });
    }
  }

  function updateActionState(actionId: string, patch: BrowserActionState) {
    setActionStates((current) => ({ ...current, [actionId]: patch }));
  }

  function watchBrowserProcess(processId: string, action: BrowserAction) {
    if (actionPollTimerRef.current !== null) {
      window.clearInterval(actionPollTimerRef.current);
      actionPollTimerRef.current = null;
    }
    const label = action.label;
    const poll = async () => {
      try {
        const response = await fetch(`${browserServiceUrl.replace(/\/$/, "")}/processes`, { cache: "no-store" });
        const result = await response.json();
        if (!response.ok || !result.ok) {
          throw new Error(result.error || `HTTP ${response.status}`);
        }
        const process = (Array.isArray(result.processes) ? result.processes : []).find(
          (item: BrowserProcessStatus) => item.process_id === processId,
        ) as BrowserProcessStatus | undefined;
        if (!process) {
          setActionMessage(`${label}: process status unavailable (${processId})`);
          return;
        }
        if (process.running) {
          setActionMessage(`Running ${label} (${processId})`);
          updateActionState(action.id, {
            status: "running",
            detail: processId,
            updatedAt: new Date().toISOString(),
          });
          return;
        }
        if (actionPollTimerRef.current !== null) {
          window.clearInterval(actionPollTimerRef.current);
          actionPollTimerRef.current = null;
        }
        if (process.returncode === 0) {
          setActionMessage(`Completed ${label} (${processId})`);
          updateActionState(action.id, {
            status: "completed",
            detail: processId,
            updatedAt: new Date().toISOString(),
          });
          if (action.id === "refresh_knowledge_graph") {
            loadGraphFromService().catch(() => undefined);
          }
          pushNotification({
            severity: "success",
            title: `${label} completed`,
            message: processId,
          });
        } else {
          setActionMessage(`Failed ${label} (${processId}, exit ${process.returncode})`);
          updateActionState(action.id, {
            status: "failed",
            detail: `${processId}, exit ${process.returncode}`,
            updatedAt: new Date().toISOString(),
          });
          pushNotification({
            severity: "error",
            title: `${label} failed`,
            message: `${processId}, exit ${process.returncode}`,
          });
        }
        refreshSecondbrainStatus().catch(() => undefined);
      } catch {
        if (actionPollTimerRef.current !== null) {
          window.clearInterval(actionPollTimerRef.current);
          actionPollTimerRef.current = null;
        }
        setActionMessage(`${label}: could not read process status`);
      }
    };
    poll();
    actionPollTimerRef.current = window.setInterval(poll, 1000);
  }

  async function checkBrowserService() {
    try {
      const response = await fetch(`${browserServiceUrl.replace(/\/$/, "")}/health`, { cache: "no-store" });
      const result = await response.json();
      setBrowserServiceStatus(response.ok && result.ok ? "connected" : "bad response");
      if (response.ok && result.ok) {
        await loadBrowserActions();
      }
    } catch {
      setBrowserServiceStatus("unavailable");
    }
  }

  async function loadBrowserActions() {
    const response = await fetch(`${browserServiceUrl.replace(/\/$/, "")}/actions`, { cache: "no-store" });
    const result = await response.json();
    if (!response.ok || !result.ok || !Array.isArray(result.actions)) {
      throw new Error(result.error || "Action service did not return actions.");
    }
    setBrowserActions(result.actions.map(coerceBrowserAction).filter(Boolean) as BrowserAction[]);
  }

  async function saveCurrentSettings() {
    const snapshot = buildSettingsSnapshot(filters, obsidianVaultName);
    try {
      await saveBrowserSettings({
        filters,
        cycle: cycleSettings,
      });
      setSettingsMessage(`Saved to config ${new Date(snapshot.saved_at).toLocaleString()}`);
    } catch {
      window.localStorage.setItem(SETTINGS_STORAGE_KEY, JSON.stringify(snapshot, null, 2));
      setSettingsMessage(`Saved locally ${new Date(snapshot.saved_at).toLocaleString()}`);
    }
  }

  function loadSavedSettings() {
    const saved = loadStoredSettings();
    if (!saved) {
      setSettingsMessage("No saved settings found.");
      return;
    }
    setFilters(saved.filters);
    setObsidianVaultName(saved.obsidianVaultName);
    setSettingsMessage("Loaded saved settings.");
  }

  function resetSettings() {
    setFilters(defaultFilters);
    setObsidianVaultName(DEFAULT_OBSIDIAN_VAULT_NAME);
    setSettingsMessage("Reset current settings to defaults.");
  }

  function setNodeColorOverride(key: string, color: string) {
    if (!/^#[0-9a-fA-F]{6}$/.test(color)) return;
    invalidateNodeColorRendering();
    setFilters((current) => ({
      ...current,
      nodeColorOverrides: {
        ...current.nodeColorOverrides,
        [key]: color,
      },
    }));
  }

  function resetNodeColorsForMode(mode: NodeColorMode) {
    invalidateNodeColorRendering();
    setFilters((current) => {
      const nextOverrides = { ...current.nodeColorOverrides };
      for (const key of Object.keys(nextOverrides)) {
        if (key.startsWith(`${mode}:`)) {
          delete nextOverrides[key];
        }
      }
      return { ...current, nodeColorOverrides: nextOverrides };
    });
  }

  function resetAllNodeColors() {
    invalidateNodeColorRendering();
    setFilters((current) => ({ ...current, nodeColorOverrides: {} }));
    setSettingsMessage("Reset all custom node colors.");
  }

  async function saveNodeColors() {
    const savedAt = new Date().toISOString();
    try {
      await saveBrowserSettings({
        filters: {
          nodeColorOverrides: filters.nodeColorOverrides,
          categoryFocusUnrelatedLinkOpacity: filters.categoryFocusUnrelatedLinkOpacity,
        },
      });
      setSettingsMessage(`Saved ${Object.keys(filters.nodeColorOverrides).length} colors to config.`);
    } catch {
      localStorage.setItem(
        COLOR_SETTINGS_STORAGE_KEY,
        JSON.stringify({
          schema_version: SETTINGS_SCHEMA_VERSION,
          saved_at: savedAt,
          nodeColorOverrides: filters.nodeColorOverrides,
        }),
      );
      setSettingsMessage(`Saved ${Object.keys(filters.nodeColorOverrides).length} colors locally.`);
    }
  }

  function loadNodeColors() {
    const raw = localStorage.getItem(COLOR_SETTINGS_STORAGE_KEY);
    if (!raw) {
      setSettingsMessage("No saved color settings found.");
      return;
    }
    try {
      const parsed = JSON.parse(raw);
      const nodeColorOverrides = colorOverridesSetting(parsed.nodeColorOverrides, {});
      invalidateNodeColorRendering();
      setFilters((current) => ({ ...current, nodeColorOverrides }));
      setSettingsMessage(`Loaded ${Object.keys(nodeColorOverrides).length} saved colors.`);
    } catch {
      setSettingsMessage("Failed to load saved colors.");
    }
  }

  function invalidateNodeColorRendering() {
    clearNodeSpriteCaches();
    graphRef.current?.refresh?.();
  }

  async function saveBrowserSettings(settings: BrowserConfigSettings) {
    const response = await fetch(`${browserServiceUrl.replace(/\/$/, "")}/settings`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ settings }),
    });
    const result = await response.json();
    if (!response.ok || !result.ok) {
      throw new Error(result.error || `HTTP ${response.status}`);
    }
  }

  function exportSettings() {
    setSettingsDraft(JSON.stringify(buildSettingsSnapshot(filters, obsidianVaultName), null, 2));
    setSettingsMessage("Current settings exported below.");
  }

  function importSettings() {
    try {
      const parsed = JSON.parse(settingsDraft);
      const imported = coerceGraphFilters(parsed.filters || parsed);
      if (!imported) {
        setSettingsMessage("Import failed: invalid settings JSON.");
        return;
      }
      setFilters(imported);
      setObsidianVaultName(obsidianVaultNameFromSettings(parsed, obsidianVaultName));
      setSettingsMessage("Imported settings into current session.");
    } catch {
      setSettingsMessage("Import failed: malformed JSON.");
    }
  }

  return (
    <main className="app-shell">
      <NotificationCenter notifications={notifications} onDismiss={dismissNotification} />
      <aside className="control-panel" aria-label="Graph controls">
        <div className="brand-block">
          <span className="eyebrow">Secondbrain</span>
          <h1>Browser</h1>
        </div>

        <SecondbrainStatusPanel
          status={secondbrainStatus}
          sourceLabel={statusSourceLabel}
          autoPoll={statusAutoPoll}
          actionMessage={actionMessage}
          serviceUrl={browserServiceUrl}
          serviceStatus={browserServiceStatus}
          serviceActions={browserActions}
          actionStates={actionStates}
          cycleSettings={cycleSettings}
          cycleNextRunAt={cycleNextRunAt}
          cycleNow={cycleNow}
          onCycleSettingsChange={setCycleSettings}
          onServiceUrlChange={setBrowserServiceUrl}
          onCheckService={checkBrowserService}
          onAutoPollChange={setStatusAutoPoll}
          onLoadStatusFile={(file) => loadStatusFile(file)}
          onCopyCommand={copyCommand}
          onRunAction={runBrowserAction}
        />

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
          <button className="secondary-action" type="button" onClick={() => loadGraphFromService()}>
            Load KG from service
          </button>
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
          <h2>Colors</h2>
          <label className="field">
            <span>Node color</span>
            <select
              value={filters.nodeColorMode}
              onChange={(event) =>
                setFilters((current) => ({
                  ...current,
                  nodeColorMode: event.target.value as NodeColorMode,
                }))
              }
            >
              <option value="type">Type / salience</option>
              <option value="project">Project</option>
              <option value="area">Area</option>
              <option value="salience">Salience</option>
            </select>
          </label>
          <div className="color-legend">
            {nodeColorLegend.map((item) => (
              <div
                className={`color-legend-item ${selectedColorKey === item.key ? "selected-color" : ""}`}
                key={`${item.label}-${item.color}`}
                role="button"
                tabIndex={0}
                title={`Highlight ${item.label} nodes`}
                onClick={() => setSelectedColorKey((current) => (current === item.key ? null : item.key))}
                onKeyDown={(event) => {
                  if (event.key === "Enter" || event.key === " ") {
                    event.preventDefault();
                    setSelectedColorKey((current) => (current === item.key ? null : item.key));
                  }
                }}
              >
                <label className="color-picker" title={`${item.label}: ${item.color}`}>
                  <span className="color-swatch" style={{ backgroundColor: item.color }} />
                  <input
                    type="color"
                    value={item.color}
                    onClick={(event) => event.stopPropagation()}
                    onChange={(event) => setNodeColorOverride(item.key, event.target.value)}
                  />
                </label>
                <span title={item.label}>{item.label}</span>
                <small>{item.count}</small>
              </div>
            ))}
          </div>
          {selectedColorKey && (
            <button className="secondary-action" type="button" onClick={() => setSelectedColorKey(null)}>
              Clear color highlight
            </button>
          )}
          <RangeControl
            label="Unselected link opacity"
            value={filters.categoryFocusUnrelatedLinkOpacity}
            min={0.2}
            max={1.4}
            step={0.05}
            onChange={(categoryFocusUnrelatedLinkOpacity) =>
              setFilters((current) => ({ ...current, categoryFocusUnrelatedLinkOpacity }))
            }
          />
          <button className="secondary-action" type="button" onClick={() => resetNodeColorsForMode(filters.nodeColorMode)}>
            Reset {filters.nodeColorMode} colors
          </button>
          <div className="settings-actions compact-actions">
            <button type="button" onClick={saveNodeColors}>
              Save colors
            </button>
            <button type="button" onClick={loadNodeColors}>
              Load colors
            </button>
            <button type="button" onClick={resetAllNodeColors}>
              Reset all
            </button>
          </div>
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
            label="Base link distance"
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
          <ToggleControl
            label="Performance mode"
            checked={filters.performanceMode}
            onChange={(performanceMode) => setFilters((current) => ({ ...current, performanceMode }))}
          />
          <RangeControl
            label="Settle optimize sec"
            value={filters.settleSeconds}
            min={0}
            max={12}
            step={1}
            onChange={(settleSeconds) => setFilters((current) => ({ ...current, settleSeconds }))}
          />
        </section>

        <section className="panel-section">
          <h2>Motion</h2>
          <ToggleControl
            label="Slow auto rotation"
            checked={filters.autoRotate}
            onChange={(autoRotate) => setFilters((current) => ({ ...current, autoRotate }))}
          />
          <ToggleControl
            label="Multi-neighbor links"
            checked={filters.showMultiNeighborLinks}
            onChange={(showMultiNeighborLinks) => setFilters((current) => ({ ...current, showMultiNeighborLinks }))}
          />
          <label className="field">
            <span>Rotation axis</span>
            <select
              value={filters.rotationAxis}
              onChange={(event) => {
                const rotationAxis = event.target.value as GraphFilters["rotationAxis"];
                userRotationAxisLockedRef.current = false;
                rotationVectorRef.current.copy(axisVector(rotationAxis));
                setFilters((current) => ({
                  ...current,
                  rotationAxis,
                }));
              }}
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
          <ToggleControl
            label="Neural activation"
            checked={filters.neuralActivation}
            onChange={(neuralActivation) => setFilters((current) => ({ ...current, neuralActivation }))}
          />
          <RangeControl
            label="Activation rate"
            value={filters.activationRate}
            min={0.25}
            max={4}
            step={0.05}
            onChange={(activationRate) => setFilters((current) => ({ ...current, activationRate }))}
          />
        </section>

        <section className="panel-section">
          <h2>Settings</h2>
          <label className="field">
            <span>Obsidian vault</span>
            <input
              className="search-input"
              value={obsidianVaultName}
              onChange={(event) => setObsidianVaultName(event.target.value)}
            />
          </label>
          <div className="settings-actions">
            <button type="button" onClick={saveCurrentSettings}>
              Save current
            </button>
            <button type="button" onClick={loadSavedSettings}>
              Load saved
            </button>
            <button type="button" onClick={resetSettings}>
              Reset defaults
            </button>
            <button type="button" onClick={exportSettings}>
              Export JSON
            </button>
          </div>
          <textarea
            className="settings-json"
            value={settingsDraft}
            placeholder="Paste settings JSON here"
            spellCheck={false}
            onChange={(event) => setSettingsDraft(event.target.value)}
          />
          <button className="secondary-action" type="button" onClick={importSettings}>
            Import JSON
          </button>
          {settingsMessage && <p className="source-label">{settingsMessage}</p>}
          <details className="settings-summary">
            <summary>Current values</summary>
            <pre>{JSON.stringify(compactSettingsSummary(filters, obsidianVaultName), null, 2)}</pre>
          </details>
        </section>

        <section className="panel-section">
          <h2>Evaluator Live</h2>
          <ToggleControl
            label="Live event bus"
            checked={evaluationLive}
            onChange={(value) => setEvaluationLive(value)}
          />
          <label className="field">
            <span>Topic URL</span>
            <input
              className="search-input"
              value={evaluationTopicUrl}
              onChange={(event) => setEvaluationTopicUrl(event.target.value)}
            />
          </label>
          <p className="source-label">status: {evaluationStatus}</p>
          {evaluationEvent?.source && (
            <div className="event-status">
              <strong>{evaluationEvent.event}</strong>
              <span>{evaluationEvent.source}</span>
              <span>{evaluationEvent.target}</span>
              <small>
                {evaluationEvent.relation || "relation"} ·{" "}
                {typeof evaluationEvent.progress === "number"
                  ? `${Math.round(evaluationEvent.progress * 100)}%`
                  : "live"}
              </small>
            </div>
          )}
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
          <NodeDetails
            node={selectedNode}
            graph={graph}
            obsidianVaultName={obsidianVaultName}
            onFocus={(nodeId) => dispatchCommand({ type: "focusNode", nodeId })}
          />
        ) : (
          <p className="muted">Click a node or use recall focus to inspect its neighborhood.</p>
        )}
      </aside>
    </main>
  );
}

function SecondbrainStatusPanel({
  status,
  sourceLabel,
  autoPoll,
  actionMessage,
  serviceUrl,
  serviceStatus,
  serviceActions,
  actionStates,
  cycleSettings,
  cycleNextRunAt,
  cycleNow,
  onCycleSettingsChange,
  onServiceUrlChange,
  onCheckService,
  onAutoPollChange,
  onLoadStatusFile,
  onCopyCommand,
  onRunAction,
}: {
  status: SecondbrainStatus | null;
  sourceLabel: string;
  autoPoll: boolean;
  actionMessage: string;
  serviceUrl: string;
  serviceStatus: string;
  serviceActions: BrowserAction[];
  actionStates: Record<string, BrowserActionState>;
  cycleSettings: BrowserCycleSettings;
  cycleNextRunAt: number | null;
  cycleNow: number;
  onCycleSettingsChange: (settings: BrowserCycleSettings) => void;
  onServiceUrlChange: (value: string) => void;
  onCheckService: () => void;
  onAutoPollChange: (value: boolean) => void;
  onLoadStatusFile: (file: File) => void;
  onCopyCommand: (command: string) => void;
  onRunAction: (action: BrowserAction) => void;
}) {
  const actionRequired = status?.user_action_required || "";
  const commands = filterActionsForStatus(serviceActions, actionRequired);
  const pipeline = Array.isArray(status?.pipeline) ? status?.pipeline || [] : [];
  const activeAction = activeActionLabel(serviceActions, actionStates);
  const stepValue = activeAction || status?.current_step || "idle";
  return (
    <section className="panel-section operations-panel">
      <h2>Operations</h2>
      <div className="status-grid">
        <StatusPair label="status" value={status?.status || "unknown"} />
        <StatusPair label="step" value={stepValue} />
        <StatusPair label="updated" value={formatShortDate(status?.updated_at)} />
        <StatusPair label="next fetch" value={formatShortDate(status?.next_fetch_due_at)} />
      </div>
      <label className="file-picker compact-picker">
        <input
          type="file"
          accept="application/json,.json"
          onChange={(event) => {
            const file = event.target.files?.[0];
            if (file) onLoadStatusFile(file);
          }}
        />
        Load status.json
      </label>
      <ToggleControl label="Auto-poll /status.json" checked={autoPoll} onChange={onAutoPollChange} />
      <p className="source-label">{sourceLabel}</p>
      <label className="field">
        <span>Action service</span>
        <input
          className="search-input"
          value={serviceUrl}
          onChange={(event) => onServiceUrlChange(event.target.value)}
        />
      </label>
      <button className="secondary-action" type="button" onClick={onCheckService}>
        Check action service
      </button>
      <p className="source-label">service: {serviceStatus}</p>
      <div className="cycle-settings">
        <div className="cycle-settings-header">
          <strong>Run one cycle</strong>
          <span>{cycleSettings.enabled ? "scheduled" : "manual"}</span>
        </div>
        <ToggleControl
          label="Periodic run"
          checked={cycleSettings.enabled}
          onChange={(enabled) => onCycleSettingsChange({ ...cycleSettings, enabled })}
        />
        <RangeControl
          label="Interval min"
          value={cycleSettings.intervalMinutes}
          min={5}
          max={720}
          step={5}
          onChange={(intervalMinutes) => onCycleSettingsChange({ ...cycleSettings, intervalMinutes })}
        />
        <p className="source-label" title={cycleNextRunAt ? new Date(cycleNextRunAt).toLocaleString() : "not scheduled"}>
          next cycle: {cycleSettings.enabled ? formatDuration(Math.max(0, (cycleNextRunAt || cycleNow) - cycleNow)) : "off"}
        </p>
      </div>
      <div className="manual-actions">
        <h3>Actions</h3>
        {commands.map((item) => {
          const actionState = actionStates[item.id];
          const stateLabel = actionState?.status || "ready";
          return (
          <button
            key={item.command}
            type="button"
            className={`action-${stateLabel}`}
            title={`${item.label}\n${item.command}${actionState?.detail ? `\n${actionState.detail}` : ""}`}
            onClick={() => onRunAction(item)}
          >
            <span>
              {item.label}
              <em>{stateLabel}</em>
            </span>
            <small>{compactCommand(item.command)}</small>
          </button>
          );
        })}
      </div>
      <button className="secondary-action" type="button" onClick={() => onCopyCommand("secondbrain-agent browser-service")}>
        Copy service start command
      </button>
      {actionMessage && <p className="source-label expandable" title={actionMessage}>{actionMessage}</p>}
      {pipeline.length > 0 && (
        <div className="pipeline-list">
          <h3>Pipeline</h3>
          {pipeline.slice(0, 6).map((stage, index) => (
            <div
              className={`pipeline-row pipeline-${stage.status || "pending"}`}
              key={`${stage.stage || stage.name || "stage"}-${index}`}
              title={pipelineStageTitle(stage)}
            >
              <span>{stage.stage || stage.name || `stage ${index + 1}`}</span>
              <strong>{stage.status || "pending"}</strong>
            </div>
          ))}
        </div>
      )}
    </section>
  );
}

function NotificationCenter({
  notifications,
  onDismiss,
}: {
  notifications: BrowserNotification[];
  onDismiss: (id: string) => void;
}) {
  if (notifications.length === 0) return null;
  return (
    <div className="notification-center" aria-live="polite">
      {notifications.map((item) => (
        <div className={`browser-notification alert-${item.severity || "info"}`} key={item.id}>
          <div>
            <strong>{item.title}</strong>
            {item.message && <span>{item.message}</span>}
            <small>{formatShortDate(item.createdAt)}</small>
          </div>
          <button type="button" aria-label="Dismiss notification" onClick={() => onDismiss(item.id)}>
            x
          </button>
        </div>
      ))}
    </div>
  );
}

function notificationFromStatus(status: SecondbrainStatus): Omit<BrowserNotification, "id" | "createdAt"> | null {
  const notification = status.notification;
  if (notification?.title) {
    return {
      severity: notification.severity || "info",
      title: notification.title,
      message: notification.message || "",
    };
  }
  const fetchStatus = status.last_gpt_export_fetch_status;
  if (!fetchStatus) return null;
  if (fetchStatus === "no_email") {
    return {
      severity: "info",
      title: "No new ChatGPT export email",
      message: "Gmail export check completed. No matching export-ready email was found.",
    };
  }
  if (fetchStatus === "already_registered") {
    return {
      severity: "success",
      title: "ChatGPT export already registered",
      message: "The latest export is already recorded in the manifest.",
    };
  }
  return {
    severity: status.user_action_required ? "action_required" : "info",
    title: `Gmail export check: ${fetchStatus}`,
    message: status.chatgpt_export?.subject || status.current_step || "",
  };
}

function StatusPair({ label, value }: { label: string; value: string }) {
  return (
    <div className="status-pair" title={`${label}: ${value || "-"}`}>
      <span>{label}</span>
      <strong>{value || "-"}</strong>
    </div>
  );
}

function compactCommand(command: string): string {
  return command
    .replace("fetch-chatgpt-export", "gmail export")
    .replace("refresh-knowledge-graph", "refresh KG")
    .replace("classify-notes", "classify")
    .replace("link-notes", "link")
    .replace("--register-zip {zip_path}", "register zip");
}

function pipelineStageTitle(stage: SecondbrainPipelineStage): string {
  return [
    `stage: ${stage.stage || stage.name || "-"}`,
    `status: ${stage.status || "pending"}`,
    stage.current_item ? `current: ${stage.current_item}` : "",
    typeof stage.progress === "number" ? `progress: ${Math.round(stage.progress * 100)}%` : "",
    stage.error ? `error: ${stage.error}` : "",
  ]
    .filter(Boolean)
    .join("\n");
}

function filterActionsForStatus(actions: BrowserAction[], actionRequired: string) {
  const downloadActionIds = new Set(["open_chatgpt_export", "register_chatgpt_export"]);
  if (actionRequired === "download_chatgpt_export") {
    return actions;
  }
  return actions.filter((action) => !downloadActionIds.has(action.id));
}

function defaultBrowserActions(actionRequired: string): BrowserAction[] {
  const actions: BrowserAction[] = [
    { id: "check_gmail_export", label: "Check Gmail export", command: "fetch-chatgpt-export" },
    { id: "open_chatgpt_export", label: "Open export link", command: "fetch-chatgpt-export --open-link" },
    {
      id: "register_chatgpt_export",
      label: "Register downloaded zip",
      command: "fetch-chatgpt-export --register-zip {zip_path}",
      requires_zip_path: true,
    },
    { id: "secondbrain_once", label: "Run one cycle", command: "secondbrain --once" },
    { id: "run_import", label: "Run import", command: "import" },
    { id: "run_summarize", label: "Run summarize", command: "process --limit 20" },
    { id: "run_classify", label: "Run classify", command: "classify-notes --limit 50" },
    { id: "run_link", label: "Run link", command: "link-notes --limit 50" },
    { id: "refresh_knowledge_graph", label: "Refresh KG", command: "refresh-knowledge-graph" },
    { id: "evaluate_links", label: "Evaluate links", command: "evaluate-links" },
  ];
  return filterActionsForStatus(actions, actionRequired);
}

function coerceBrowserAction(value: unknown): BrowserAction | null {
  if (!value || typeof value !== "object") return null;
  const action = value as Partial<BrowserAction>;
  if (typeof action.id !== "string" || typeof action.command !== "string") return null;
  return {
    id: action.id,
    label: typeof action.label === "string" ? action.label : action.id.replace(/_/g, " "),
    command: action.command,
    requires_zip_path: Boolean(action.requires_zip_path),
  };
}

function actionIdFromProcessId(processId: string): string {
  const index = processId.lastIndexOf("-");
  return index > 0 ? processId.slice(0, index) : processId;
}

function activeActionLabel(actions: BrowserAction[], states: Record<string, BrowserActionState>): string {
  const active = actions.find((action) => states[action.id]?.status === "running");
  return active ? `running: ${active.label}` : "";
}

type BrowserAction = {
  id: string;
  label: string;
  command: string;
  requires_zip_path?: boolean;
};

type BrowserProcessStatus = {
  process_id: string;
  action?: string;
  pid?: number;
  returncode: number | null;
  running: boolean;
  external?: boolean;
};

type BrowserActionState = {
  status: "running" | "completed" | "failed";
  detail?: string;
  updatedAt: string;
};

type BrowserNotification = {
  id: string;
  severity?: string;
  title: string;
  message?: string;
  createdAt: string;
};

type BrowserCycleSettings = {
  enabled: boolean;
  intervalMinutes: number;
};

type BrowserConfigSettings = {
  filters?: Partial<GraphFilters>;
  cycle?: Partial<BrowserCycleSettings>;
};

function formatShortDate(value?: string): string {
  if (!value) return "-";
  const date = new Date(value);
  if (Number.isNaN(date.getTime())) return value;
  return date.toLocaleString();
}

function formatDuration(ms: number): string {
  const totalSeconds = Math.max(0, Math.ceil(ms / 1000));
  const hours = Math.floor(totalSeconds / 3600);
  const minutes = Math.floor((totalSeconds % 3600) / 60);
  const seconds = totalSeconds % 60;
  if (hours > 0) return `${hours}h ${minutes}m`;
  if (minutes > 0) return `${minutes}m ${seconds}s`;
  return `${seconds}s`;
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

type StoredVisualizerSettings = {
  filters: GraphFilters;
  obsidianVaultName: string;
};

function buildSettingsSnapshot(filters: GraphFilters, obsidianVaultName: string) {
  return {
    schema_version: SETTINGS_SCHEMA_VERSION,
    saved_at: new Date().toISOString(),
    obsidian: {
      vault_name: normalizedObsidianVaultName(obsidianVaultName),
    },
    filters,
  };
}

function loadStoredFilters(): GraphFilters | null {
  return loadStoredSettings()?.filters || null;
}

function loadStoredObsidianVaultName(): string {
  return loadStoredSettings()?.obsidianVaultName || DEFAULT_OBSIDIAN_VAULT_NAME;
}

function loadStoredSettings(): StoredVisualizerSettings | null {
  if (typeof window === "undefined") return null;
  try {
    const raw = window.localStorage.getItem(SETTINGS_STORAGE_KEY);
    if (!raw) return null;
    const parsed = JSON.parse(raw);
    const filters = coerceGraphFilters(parsed.filters || parsed);
    if (!filters) return null;
    return {
      filters,
      obsidianVaultName: obsidianVaultNameFromSettings(parsed, DEFAULT_OBSIDIAN_VAULT_NAME),
    };
  } catch {
    return null;
  }
}

function loadCycleSettings(): BrowserCycleSettings {
  if (typeof window === "undefined") return { enabled: false, intervalMinutes: 360 };
  try {
    const raw = window.localStorage.getItem(CYCLE_SETTINGS_STORAGE_KEY);
    if (!raw) return { enabled: false, intervalMinutes: 360 };
    const parsed = JSON.parse(raw);
    return {
      enabled: Boolean(parsed.enabled),
      intervalMinutes: numberSetting(parsed.intervalMinutes, 360, 5, 1440),
    };
  } catch {
    return { enabled: false, intervalMinutes: 360 };
  }
}

type StoredGraphSnapshot = {
  graph: RawGraph;
  label: string;
  saved_at: string;
};

function loadLastGraph(): Promise<StoredGraphSnapshot | null> {
  return withGraphStore("readonly", (store) => {
    const request = store.get(LAST_GRAPH_KEY);
    return requestToPromise<StoredGraphSnapshot | null>(request).then((value) => value || null);
  });
}

function saveLastGraph(graph: RawGraph, label: string): Promise<void> {
  return withGraphStore("readwrite", (store) => {
    const snapshot: StoredGraphSnapshot = {
      graph,
      label,
      saved_at: new Date().toISOString(),
    };
    return requestToPromise(store.put(snapshot, LAST_GRAPH_KEY)).then(() => undefined);
  });
}

function withGraphStore<T>(
  mode: IDBTransactionMode,
  callback: (store: IDBObjectStore) => Promise<T>,
): Promise<T> {
  if (typeof indexedDB === "undefined") return Promise.resolve(null as T);
  return openGraphDatabase().then(
    (db) =>
      new Promise<T>((resolve, reject) => {
        const transaction = db.transaction(GRAPH_STORE_NAME, mode);
        const store = transaction.objectStore(GRAPH_STORE_NAME);
        callback(store).then(resolve, reject);
        transaction.oncomplete = () => db.close();
        transaction.onerror = () => {
          db.close();
          reject(transaction.error || new Error("Graph cache transaction failed."));
        };
        transaction.onabort = () => {
          db.close();
          reject(transaction.error || new Error("Graph cache transaction aborted."));
        };
      }),
  );
}

function openGraphDatabase(): Promise<IDBDatabase> {
  return new Promise((resolve, reject) => {
    const request = indexedDB.open(GRAPH_STORE_DB, 1);
    request.onupgradeneeded = () => {
      const db = request.result;
      if (!db.objectStoreNames.contains(GRAPH_STORE_NAME)) {
        db.createObjectStore(GRAPH_STORE_NAME);
      }
    };
    request.onsuccess = () => resolve(request.result);
    request.onerror = () => reject(request.error || new Error("Unable to open graph cache."));
  });
}

function requestToPromise<T>(request: IDBRequest): Promise<T> {
  return new Promise((resolve, reject) => {
    request.onsuccess = () => resolve(request.result as T);
    request.onerror = () => reject(request.error || new Error("IndexedDB request failed."));
  });
}

function coerceGraphFilters(value: unknown): GraphFilters | null {
  if (!value || typeof value !== "object") return null;
  const input = value as Partial<GraphFilters>;
  return {
    ...defaultFilters,
    project: stringSetting(input.project, defaultFilters.project),
    area: stringSetting(input.area, defaultFilters.area),
    relation: stringSetting(input.relation, defaultFilters.relation),
    minStrength: numberSetting(input.minStrength, defaultFilters.minStrength, 0, 1),
    includeGraphOnly: booleanSetting(input.includeGraphOnly, defaultFilters.includeGraphOnly),
    includeWeakSimilarity: booleanSetting(input.includeWeakSimilarity, defaultFilters.includeWeakSimilarity),
    showIsolated: booleanSetting(input.showIsolated, defaultFilters.showIsolated),
    nodeSizeScale: numberSetting(input.nodeSizeScale, defaultFilters.nodeSizeScale, 0.1, 5),
    linkWidthScale: numberSetting(input.linkWidthScale, defaultFilters.linkWidthScale, 0.1, 5),
    linkOpacityScale: numberSetting(input.linkOpacityScale, defaultFilters.linkOpacityScale, 0.05, 3),
    nodeColorMode: nodeColorModeSetting(input.nodeColorMode, defaultFilters.nodeColorMode),
    nodeColorOverrides: colorOverridesSetting(input.nodeColorOverrides, defaultFilters.nodeColorOverrides),
    categoryFocusUnrelatedLinkOpacity: numberSetting(
      input.categoryFocusUnrelatedLinkOpacity,
      defaultFilters.categoryFocusUnrelatedLinkOpacity,
      0.2,
      1.4,
    ),
    chargeStrength: numberSetting(input.chargeStrength, defaultFilters.chargeStrength, -500, 0),
    linkDistance: numberSetting(input.linkDistance, defaultFilters.linkDistance, 10, 500),
    autoRotate: booleanSetting(input.autoRotate, defaultFilters.autoRotate),
    rotationAxis: rotationAxisSetting(input.rotationAxis, defaultFilters.rotationAxis),
    rotationRate: numberSetting(input.rotationRate, defaultFilters.rotationRate, 0, 2),
    showMultiNeighborLinks: booleanSetting(
      input.showMultiNeighborLinks,
      defaultFilters.showMultiNeighborLinks,
    ),
    neuralActivation: booleanSetting(input.neuralActivation, defaultFilters.neuralActivation),
    activationRate: numberSetting(input.activationRate, defaultFilters.activationRate, 0.05, 10),
    performanceMode: booleanSetting(input.performanceMode, defaultFilters.performanceMode),
    settleSeconds: numberSetting(input.settleSeconds, defaultFilters.settleSeconds, 0, 30),
  };
}

function compactSettingsSummary(filters: GraphFilters, obsidianVaultName: string) {
  return {
    obsidian: {
      vault: normalizedObsidianVaultName(obsidianVaultName),
    },
    filters: {
      project: filters.project,
      area: filters.area,
      relation: filters.relation,
      minStrength: filters.minStrength,
      graphOnly: filters.includeGraphOnly,
      weakSimilarity: filters.includeWeakSimilarity,
      isolatedNodes: filters.showIsolated,
    },
    rendering: {
      nodeScale: filters.nodeSizeScale,
      linkWidth: filters.linkWidthScale,
      linkOpacity: filters.linkOpacityScale,
      nodeColor: filters.nodeColorMode,
      customColors: Object.keys(filters.nodeColorOverrides).length,
      categoryFocusUnrelatedLinkOpacity: filters.categoryFocusUnrelatedLinkOpacity,
      repel: filters.chargeStrength,
      baseLinkDistance: filters.linkDistance,
      performanceMode: filters.performanceMode,
      settleSeconds: filters.settleSeconds,
    },
    motion: {
      autoRotate: filters.autoRotate,
      rotationAxis: filters.rotationAxis,
      rotationRate: filters.rotationRate,
      multiNeighborLinks: filters.showMultiNeighborLinks,
      neuralActivation: filters.neuralActivation,
      activationRate: filters.activationRate,
    },
  };
}

function stringSetting(value: unknown, fallback: string): string {
  return typeof value === "string" ? value : fallback;
}

function booleanSetting(value: unknown, fallback: boolean): boolean {
  return typeof value === "boolean" ? value : fallback;
}

function numberSetting(value: unknown, fallback: number, min: number, max: number): number {
  const numberValue = Number(value);
  if (!Number.isFinite(numberValue)) return fallback;
  return Math.max(min, Math.min(max, numberValue));
}

function colorOverridesSetting(value: unknown, fallback: Record<string, string>): Record<string, string> {
  if (!value || typeof value !== "object" || Array.isArray(value)) return fallback;
  const result: Record<string, string> = {};
  for (const [key, color] of Object.entries(value as Record<string, unknown>)) {
    if (typeof key === "string" && typeof color === "string" && /^#[0-9a-fA-F]{6}$/.test(color)) {
      result[key] = color;
    }
  }
  return result;
}

function rotationAxisSetting(value: unknown, fallback: GraphFilters["rotationAxis"]): GraphFilters["rotationAxis"] {
  return value === "x" || value === "y" || value === "z" ? value : fallback;
}

function axisVector(axis: GraphFilters["rotationAxis"]): THREE.Vector3 {
  if (axis === "x") return new THREE.Vector3(1, 0, 0);
  if (axis === "z") return new THREE.Vector3(0, 0, 1);
  return new THREE.Vector3(0, 1, 0);
}

function nodeColorModeSetting(value: unknown, fallback: NodeColorMode): NodeColorMode {
  return value === "type" || value === "project" || value === "area" || value === "salience"
    ? value
    : fallback;
}

function obsidianVaultNameFromSettings(value: unknown, fallback: string): string {
  if (!value || typeof value !== "object") return normalizedObsidianVaultName(fallback);
  const settings = value as {
    obsidian?: { vault_name?: unknown; vaultName?: unknown; vault?: unknown };
    obsidianVaultName?: unknown;
    vaultName?: unknown;
  };
  const raw =
    settings.obsidian?.vault_name ??
    settings.obsidian?.vaultName ??
    settings.obsidian?.vault ??
    settings.obsidianVaultName ??
    settings.vaultName;
  return normalizedObsidianVaultName(typeof raw === "string" ? raw : fallback);
}

function normalizedObsidianVaultName(value: string): string {
  const trimmed = value.trim();
  return trimmed || DEFAULT_OBSIDIAN_VAULT_NAME;
}

function obsidianOpenUrl(vaultName: string, node: GraphNode): string {
  const vault = encodeURIComponent(normalizedObsidianVaultName(vaultName));
  const file = encodeURIComponent(node.path || node.id);
  return `obsidian://open?vault=${vault}&file=${file}`;
}

function NodeDetails({
  node,
  graph,
  obsidianVaultName,
  onFocus,
}: {
  node: GraphNode;
  graph: PreparedGraph;
  obsidianVaultName: string;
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
      <a className="open-note-link" href={obsidianOpenUrl(obsidianVaultName, node)}>
        Open in Obsidian
      </a>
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
      <h3>Linked Nodes ({neighbors.length})</h3>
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

type HighlightState = {
  nodeWeights: Map<string, number>;
  linkWeights: Map<string, number>;
  nodeOrders: Map<string, number>;
  linkOrders: Map<string, number>;
  linkCount: number;
};

function buildHighlight(
  graph: PreparedGraph,
  selectedId: string | null,
  includeMultiNeighborLinks: boolean,
): HighlightState {
  const nodeWeights = new Map<string, number>();
  const linkWeights = new Map<string, number>();
  const nodeOrders = new Map<string, number>();
  const linkOrders = new Map<string, number>();
  if (!selectedId) return { nodeWeights, linkWeights, nodeOrders, linkOrders, linkCount: 0 };
  nodeWeights.set(selectedId, 1);
  nodeOrders.set(selectedId, 0);
  const selectedLinks: Array<{ link: GraphEdge; source: string; target: string; strength: number; key: string }> = [];
  for (const link of graph.links) {
    const [source, target] = edgeEndpoints(link);
    if (source === selectedId || target === selectedId) {
      const strength = edgeStrength(link);
      const key = edgeKey(link);
      selectedLinks.push({ link, source, target, strength, key });
    }
  }
  const highlightLinks = selectedLinks.sort((left, right) => right.strength - left.strength);
  const orderedLinks = includeMultiNeighborLinks ? highlightLinks : highlightLinks.slice(0, 1);
  orderedLinks.forEach((item, index) => {
    nodeWeights.set(item.source, Math.max(nodeWeights.get(item.source) || 0, item.strength));
    nodeWeights.set(item.target, Math.max(nodeWeights.get(item.target) || 0, item.strength));
    linkWeights.set(item.key, item.strength);
    linkOrders.set(item.key, index);
    const neighbor = item.source === selectedId ? item.target : item.source;
    const previous = nodeOrders.get(neighbor);
    if (previous === undefined || index < previous) {
      nodeOrders.set(neighbor, index);
    }
  });
  return { nodeWeights, linkWeights, nodeOrders, linkOrders, linkCount: orderedLinks.length };
}

function buildNodeColorLegend(
  nodes: GraphNode[],
  mode: NodeColorMode,
  overrides: Record<string, string>,
): Array<{ key: string; label: string; color: string; count: number }> {
  const buckets = new Map<string, { key: string; label: string; color: string; count: number }>();
  for (const node of nodes) {
    const label = nodeColorLabel(node, mode);
    const key = colorOverrideKey(mode, label);
    const existing = buckets.get(key);
    if (existing) {
      existing.count += 1;
    } else {
      buckets.set(key, {
        key,
        label,
        color: nodeColor(node, mode, overrides),
        count: 1,
      });
    }
  }
  return [...buckets.values()]
    .sort((left, right) => right.count - left.count || left.label.localeCompare(right.label))
    .slice(0, 18);
}

function buildColorFocusNodes(nodes: GraphNode[], mode: NodeColorMode, selectedColorKey: string | null): Set<string> | null {
  if (!selectedColorKey) return null;
  const result = new Set<string>();
  for (const node of nodes) {
    if (colorOverrideKey(mode, nodeColorLabel(node, mode)) === selectedColorKey) {
      result.add(node.id);
    }
  }
  return result.size > 0 ? result : null;
}

function visualNodeColor(
  node: GraphNode,
  selectedId: string | null,
  highlightNodes: Map<string, number>,
  evaluationEvent: EvaluationEvent | null,
  colorMode: NodeColorMode,
  colorOverrides: Record<string, string>,
  colorFocusNodes: Set<string> | null,
): string {
  const evaluationRole = evaluationNodeRole(node.id, evaluationEvent);
  if (evaluationRole === "source") return "#ffffff";
  if (evaluationRole === "target") return "#77f6ff";
  if (!selectedId && colorFocusNodes && !colorFocusNodes.has(node.id)) return "#1d2637";
  if (!selectedId) return nodeColor(node, colorMode, colorOverrides);
  if (node.id === selectedId) return "#ffffff";
  if (highlightNodes.has(node.id)) return nodeColor(node, colorMode, colorOverrides);
  return "#1d2637";
}

function visualEdgeColor(
  edge: GraphEdge,
  filters: GraphFilters,
  selectedId: string | null,
  highlight: HighlightState,
  activationTick: number,
  evaluationEvent: EvaluationEvent | null,
  evaluationPulseTick: number,
  colorFocusNodes: Set<string> | null,
): string {
  if (evaluationMatchesEdge(edge, evaluationEvent)) {
    const pulse = evaluationPulse(evaluationPulseTick);
    if (pulse > 0.7) return "rgba(255, 255, 255, 1)";
    return `rgba(111, 246, 255, ${(0.72 + pulse * 0.24).toFixed(3)})`;
  }
  const alpha = edgeAlpha(edge, filters.linkOpacityScale);
  const colorFocusState = edgeColorFocusState(edge, colorFocusNodes);
  if (!selectedId && colorFocusState === "internal") {
    return relationColor(edge.relation, Math.min(1, alpha * 1.5 + 0.24));
  }
  if (!selectedId && colorFocusState === "connected") {
    return relationColor(edge.relation, Math.min(0.72, alpha * 1.1 + 0.1));
  }
  if (!selectedId && colorFocusState === "unrelated") {
    return relationColor(edge.relation, Math.min(filters.categoryFocusUnrelatedLinkOpacity, alpha));
  }
  if (!selectedId) return relationColor(edge.relation, alpha);
  const key = edgeKey(edge);
  const highlightStrength = highlight.linkWeights.get(key);
  if (highlightStrength !== undefined) {
    const pulse = neuralPulse(highlight.linkOrders.get(key), highlight.linkCount, activationTick, filters);
    if (pulse >= 0.9) {
      return "rgba(244, 252, 255, 1)";
    }
    if (pulse > 0) {
      return "rgba(172, 233, 255, 0.95)";
    }
    const selectedAlpha = Math.min(1, 0.3 + Math.pow(highlightStrength, 1.2) * 0.62);
    return relationColor(edge.relation, selectedAlpha);
  }
  return "rgba(30, 38, 54, 0.035)";
}

function visualEdgeWidth(
  edge: GraphEdge,
  filters: GraphFilters,
  highlight: HighlightState,
  activationTick: number,
  evaluationEvent: EvaluationEvent | null,
  evaluationPulseTick: number,
  colorFocusNodes: Set<string> | null,
): number {
  const width = edgeWidth(edge, filters.linkWidthScale);
  if (evaluationMatchesEdge(edge, evaluationEvent)) {
    return width * (2.6 + evaluationPulse(evaluationPulseTick) * 2.4);
  }
  const colorFocusState = edgeColorFocusState(edge, colorFocusNodes);
  if (colorFocusState === "internal") return width * 1.7;
  if (colorFocusState === "connected") return width * 1.18;
  if (colorFocusState === "unrelated") return Math.max(0.05, width * 0.2);
  const key = edgeKey(edge);
  const highlightStrength = highlight.linkWeights.get(key);
  if (highlightStrength === undefined) return width;
  const pulse = neuralPulse(highlight.linkOrders.get(key), highlight.linkCount, activationTick, filters);
  return width * (1.05 + highlightStrength * 0.95 + pulse * 2.15);
}

function visualArrowLength(
  edge: GraphEdge,
  selectedId: string | null,
  highlight: HighlightState,
  evaluationEvent: EvaluationEvent | null,
  colorFocusNodes: Set<string> | null,
): number {
  if (evaluationMatchesEdge(edge, evaluationEvent)) return 3.6;
  const colorFocusState = edgeColorFocusState(edge, colorFocusNodes);
  if (!selectedId && colorFocusState === "internal") return 2.4;
  if (!selectedId) return 0;
  return highlight.linkWeights.has(edgeKey(edge)) ? 2.8 : 0;
}

function linkDistanceForStrength(edge: GraphEdge, baseDistance: number): number {
  const strength = edgeStrength(edge);
  return Math.max(18, baseDistance * (1.55 - Math.pow(strength, 1.15) * 0.95));
}

function edgeColorFocusState(edge: GraphEdge, colorFocusNodes: Set<string> | null): "internal" | "connected" | "unrelated" | null {
  if (!colorFocusNodes) return null;
  const [source, target] = edgeEndpoints(edge);
  const sourceFocused = colorFocusNodes.has(source);
  const targetFocused = colorFocusNodes.has(target);
  if (sourceFocused && targetFocused) return "internal";
  if (sourceFocused || targetFocused) return "connected";
  return "unrelated";
}

function highlightParticleCount(
  edge: GraphEdge,
  highlight: HighlightState,
  activationTick: number,
  filters: GraphFilters,
  evaluationEvent: EvaluationEvent | null,
  colorFocusNodes: Set<string> | null,
): number {
  if (evaluationMatchesEdge(edge, evaluationEvent)) return 16;
  const colorFocusState = edgeColorFocusState(edge, colorFocusNodes);
  if (colorFocusState === "internal") return 3;
  if (colorFocusState === "connected") return 1;
  if (colorFocusState === "unrelated") return 0;
  const key = edgeKey(edge);
  const highlightStrength = highlight.linkWeights.get(key);
  if (highlightStrength === undefined) return 0;
  const pulse = neuralPulse(highlight.linkOrders.get(key), highlight.linkCount, activationTick, filters);
  if (pulse > 0.7) return 14;
  if (pulse > 0) return 8;
  if (highlightStrength >= 0.9) return 5;
  if (highlightStrength >= 0.75) return 4;
  return 2;
}

function highlightParticleWidth(
  edge: GraphEdge,
  highlight: HighlightState,
  activationTick: number,
  filters: GraphFilters,
  evaluationEvent: EvaluationEvent | null,
  evaluationPulseTick: number,
  colorFocusNodes: Set<string> | null,
): number {
  if (evaluationMatchesEdge(edge, evaluationEvent)) {
    return 3.8 + evaluationPulse(evaluationPulseTick) * 5.6;
  }
  const colorFocusState = edgeColorFocusState(edge, colorFocusNodes);
  if (colorFocusState === "internal") return 1.8;
  if (colorFocusState === "connected") return 1;
  if (colorFocusState === "unrelated") return 0;
  const key = edgeKey(edge);
  const highlightStrength = highlight.linkWeights.get(key);
  if (highlightStrength === undefined) return 0;
  const pulse = neuralPulse(highlight.linkOrders.get(key), highlight.linkCount, activationTick, filters);
  return 1.2 + highlightStrength * 2.2 + pulse * 4.8;
}

function visualParticleColor(
  edge: GraphEdge,
  selectedId: string | null,
  highlight: HighlightState,
  activationTick: number,
  filters: GraphFilters,
  evaluationEvent: EvaluationEvent | null,
  colorFocusNodes: Set<string> | null,
): string {
  if (evaluationMatchesEdge(edge, evaluationEvent)) return "rgba(255, 255, 255, 1)";
  const colorFocusState = edgeColorFocusState(edge, colorFocusNodes);
  if (!selectedId && colorFocusState === "internal") return relationColor(edge.relation, 0.96);
  if (!selectedId && colorFocusState === "connected") return relationColor(edge.relation, 0.62);
  if (!selectedId && colorFocusState === "unrelated") {
    return relationColor(edge.relation, Math.min(1, filters.categoryFocusUnrelatedLinkOpacity));
  }
  if (!selectedId) return relationColor(edge.relation, 0.85);
  const key = edgeKey(edge);
  const highlightStrength = highlight.linkWeights.get(key);
  if (highlightStrength === undefined) return "rgba(30, 38, 54, 0)";
  const pulse = neuralPulse(highlight.linkOrders.get(key), highlight.linkCount, activationTick, filters);
  if (pulse >= 0.9) return "rgba(255, 255, 255, 1)";
  if (pulse > 0) return "rgba(187, 240, 255, 0.95)";
  return relationColor(edge.relation, Math.min(1, 0.45 + highlightStrength * 0.45));
}

function edgeKey(edge: GraphEdge): string {
  const [source, target] = edgeEndpoints(edge);
  return `${source}|${edge.relation}|${target}`;
}

function evaluationMatchesEdge(edge: GraphEdge, event: EvaluationEvent | null): boolean {
  if (!event?.source || !event.target) return false;
  if (event.event === "run_complete") return false;
  const [source, target] = edgeEndpoints(edge);
  const sameDirection = source === event.source && target === event.target;
  const reverseDirection = source === event.target && target === event.source;
  const relationMatches = !event.relation || event.relation === edge.relation;
  return relationMatches && (sameDirection || reverseDirection);
}

function evaluationNodeRole(nodeId: string, event: EvaluationEvent | null): "source" | "target" | null {
  if (!event || event.event === "run_complete") return null;
  if (event.source === nodeId) return "source";
  if (event.target === nodeId) return "target";
  return null;
}

function evaluationPulse(tick: number): number {
  return 0.5 + Math.sin(tick * 0.85) * 0.5;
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
const spriteObjectCache = new Map<string, THREE.Sprite>();

function clearNodeSpriteCaches() {
  spriteMaterialCache.clear();
  spriteObjectCache.clear();
}

function createNodeSprite(
  node: GraphNode,
  filters: GraphFilters,
  selectedId: string | null,
  highlight: HighlightState,
  activationTick: number,
  evaluationEvent: EvaluationEvent | null,
  evaluationPulseTick: number,
  graphSettling: boolean,
  colorFocusNodes: Set<string> | null,
): THREE.Sprite {
  const color = visualNodeColor(
    node,
    selectedId,
    highlight.nodeWeights,
    evaluationEvent,
    filters.nodeColorMode,
    filters.nodeColorOverrides,
    colorFocusNodes,
  );
  const highlightStrength = highlight.nodeWeights.get(node.id);
  const pulse = graphSettling && filters.performanceMode
    ? 0
    : neuralPulse(highlight.nodeOrders.get(node.id), highlight.linkCount, activationTick, filters);
  const evalRole = evaluationNodeRole(node.id, evaluationEvent);
  const evalPulse = evalRole && !(graphSettling && filters.performanceMode) ? evaluationPulse(evaluationPulseTick) : 0;
  const dimmed = Boolean((selectedId && highlightStrength === undefined) || (colorFocusNodes && !colorFocusNodes.has(node.id)));
  const radius = nodeRadius(node, filters.nodeSizeScale);
  const selected = node.id === selectedId;
  const size = radius * 3.6;
  const opacity = graphSettling && filters.performanceMode
    ? 0.82
    : evalRole
    ? Math.min(1, 0.78 + evalPulse * 0.22)
    : dimmed
      ? 0.12
      : Math.min(1, selected ? 1 : 0.34 + (highlightStrength || 0.62) * 0.5 + pulse * 0.42);
  const spriteKey = [
    node.id,
    color,
    opacity.toFixed(2),
    size.toFixed(2),
  ].join("|");
  const cached = spriteObjectCache.get(spriteKey);
  if (cached) return cached;
  const material = getSpriteMaterial(color, opacity);
  const sprite = new THREE.Sprite(material);
  sprite.scale.set(size, size, 1);
  spriteObjectCache.set(spriteKey, sprite);
  trimSpriteObjectCache();
  return sprite;
}

function trimSpriteObjectCache() {
  const limit = 6000;
  if (spriteObjectCache.size <= limit) return;
  const removeCount = spriteObjectCache.size - limit;
  let removed = 0;
  for (const key of spriteObjectCache.keys()) {
    spriteObjectCache.delete(key);
    removed += 1;
    if (removed >= removeCount) break;
  }
}

function neuralPulse(
  order: number | undefined,
  total: number,
  activationTick: number,
  filters: Pick<GraphFilters, "neuralActivation">,
): number {
  if (!filters.neuralActivation || order === undefined || total <= 0) return 0;
  const active = activationTick % total;
  const distance = Math.abs(order - active);
  const circularDistance = Math.min(distance, total - distance);
  if (circularDistance === 0) return 1;
  if (circularDistance === 1) return 0.55;
  if (circularDistance === 2) return 0.22;
  return 0;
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

function isSecondbrainStatus(value: unknown): value is SecondbrainStatus {
  if (!value || typeof value !== "object") return false;
  const status = value as Partial<SecondbrainStatus>;
  return (
    typeof status.status === "string" ||
    typeof status.current_step === "string" ||
    typeof status.user_action_required === "string" ||
    typeof status.updated_at === "string" ||
    typeof status.notification === "object"
  );
}
