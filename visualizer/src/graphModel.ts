import type { GraphEdge, GraphFilters, GraphNode, PreparedGraph, RawEdge, RawGraph } from "./types";

const ALL = "__all__";

export const defaultFilters: GraphFilters = {
  project: ALL,
  area: ALL,
  relation: ALL,
  minStrength: 0.6,
  includeGraphOnly: true,
  includeWeakSimilarity: false,
  showIsolated: false,
  nodeSizeScale: 1,
  linkWidthScale: 1,
  linkOpacityScale: 1,
  chargeStrength: -90,
  linkDistance: 90,
  autoRotate: false,
  rotationAxis: "y",
  rotationRate: 0.08,
};

export function allValue(): string {
  return ALL;
}

export function prepareGraph(raw: RawGraph, filters: GraphFilters): PreparedGraph {
  const nodeMap = new Map<string, GraphNode>();
  for (const node of raw.nodes || []) {
    if (!node.id) continue;
    nodeMap.set(node.id, {
      ...node,
      title: node.title || node.path || node.id,
      path: node.path || node.id,
      degree: 0,
      weightedDegree: 0,
      visibleLabel: node.title || node.path || node.id,
    });
  }

  const filteredEdges = (raw.edges || [])
    .map(normalizeEdge)
    .filter((edge): edge is RawNormalizedEdge => edge !== null)
    .filter((edge) => edge && nodeMap.has(edge.source) && nodeMap.has(edge.target))
    .filter((edge) => filters.includeGraphOnly || !edge.graph_only)
    .filter((edge) => filters.includeWeakSimilarity || edge.relation !== "weak_semantic_similarity")
    .filter((edge) => filters.relation === ALL || edge.relation === filters.relation)
    .filter((edge) => edge.strength >= filters.minStrength)
    .filter((edge) => edgePassesNodeFilters(edge, nodeMap, filters)) as RawNormalizedEdge[];

  const visibleIds = new Set<string>();
  for (const edge of filteredEdges) {
    visibleIds.add(edge.source);
    visibleIds.add(edge.target);
    const source = nodeMap.get(edge.source);
    const target = nodeMap.get(edge.target);
    if (source && target) {
      source.degree += 1;
      target.degree += 1;
      source.weightedDegree += edge.strength;
      target.weightedDegree += edge.strength;
    }
  }

  if (filters.showIsolated) {
    for (const node of nodeMap.values()) {
      if (nodePassesFilters(node, filters)) {
        visibleIds.add(node.id);
      }
    }
  }

  const nodes = [...visibleIds].map((id) => nodeMap.get(id)).filter(Boolean) as GraphNode[];
  const links = filteredEdges.map((edge) => ({
    ...edge,
    source: edge.source,
    target: edge.target,
  }));

  return {
    nodes,
    links,
    projects: uniqueSorted((raw.nodes || []).map((node) => node.project)),
    areas: uniqueSorted((raw.nodes || []).map((node) => node.area)),
    relations: uniqueSorted((raw.edges || []).map((edge) => edge.relation)),
    stats: {
      rawNodes: raw.nodes?.length || 0,
      rawEdges: raw.edges?.length || 0,
      visibleNodes: nodes.length,
      visibleEdges: links.length,
      maxDegree: Math.max(0, ...nodes.map((node) => node.degree)),
    },
  };
}

export function nodeRadius(node: GraphNode, scale: number): number {
  const salienceBoost = node.salience === "critical" ? 2 : node.salience === "high" ? 1.2 : 0;
  return (5 + Math.log1p(node.weightedDegree + node.degree) * 4.8 + salienceBoost) * scale;
}

export function edgeWidth(edge: GraphEdge, scale: number): number {
  return (0.35 + edgeStrength(edge) * 3.2) * scale;
}

export function edgeAlpha(edge: GraphEdge, scale: number): number {
  return clamp((0.12 + edgeStrength(edge) * 0.72) * scale, 0.05, 0.95);
}

export function edgeStrength(edge: Pick<GraphEdge, "strength" | "confidence">): number {
  return clamp(Number(edge.strength ?? edge.confidence ?? 0), 0, 1);
}

export function nodeColor(node: GraphNode): string {
  if (node.type === "project") return "#ffcc66";
  if (node.type === "area") return "#8bd3ff";
  if (node.salience === "critical") return "#ff7a90";
  if (node.salience === "high") return "#9df28f";
  return "#b8c7ff";
}

export function relationColor(relation: string, alpha: number): string {
  const palette: Record<string, [number, number, number]> = {
    supports: [100, 205, 255],
    extends: [154, 242, 143],
    implements: [255, 204, 102],
    depends_on: [255, 139, 109],
    contrasts: [216, 155, 255],
    supports_concept: [117, 221, 191],
    source_for: [255, 174, 217],
    weak_semantic_similarity: [120, 132, 150],
  };
  const [r, g, b] = palette[relation] || [185, 199, 255];
  return `rgba(${r}, ${g}, ${b}, ${alpha.toFixed(3)})`;
}

export function getNodeId(value: string | GraphNode): string {
  return typeof value === "string" ? value : value.id;
}

export function edgeEndpoints(edge: GraphEdge): [string, string] {
  return [getNodeId(edge.source), getNodeId(edge.target)];
}

function edgePassesNodeFilters(
  edge: RawNormalizedEdge,
  nodeMap: Map<string, GraphNode>,
  filters: GraphFilters,
): boolean {
  const source = nodeMap.get(edge.source);
  const target = nodeMap.get(edge.target);
  if (!source || !target) return false;
  return nodePassesFilters(source, filters) || nodePassesFilters(target, filters);
}

function nodePassesFilters(node: GraphNode, filters: GraphFilters): boolean {
  if (filters.project !== ALL && node.project !== filters.project) return false;
  if (filters.area !== ALL && node.area !== filters.area) return false;
  return true;
}

type RawNormalizedEdge = Omit<RawEdge, "source" | "target" | "relation" | "strength" | "confidence"> & {
  source: string;
  target: string;
  relation: string;
  strength: number;
  confidence: number;
};

function normalizeEdge(edge: RawEdge): RawNormalizedEdge | null {
  const source = String(edge.source || "").trim();
  const target = String(edge.target || "").trim();
  if (!source || !target) return null;
  const confidence = clamp(Number(edge.confidence ?? edge.strength ?? 0), 0, 1);
  const strength = clamp(Number(edge.strength ?? confidence), 0, 1);
  return {
    ...edge,
    source,
    target,
    relation: String(edge.relation || "related").trim(),
    confidence,
    strength,
  };
}

function uniqueSorted(values: Array<string | undefined>): string[] {
  return [...new Set(values.map((value) => String(value || "").trim()).filter(Boolean))].sort((a, b) =>
    a.localeCompare(b),
  );
}

function clamp(value: number, min: number, max: number): number {
  if (!Number.isFinite(value)) return min;
  return Math.max(min, Math.min(max, value));
}
