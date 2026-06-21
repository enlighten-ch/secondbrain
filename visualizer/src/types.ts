export type RawGraph = {
  schema_version?: string;
  generated_at?: string;
  nodes: RawNode[];
  edges: RawEdge[];
};

export type RawNode = {
  id: string;
  title?: string;
  type?: string;
  path?: string;
  project?: string;
  area?: string;
  tags?: string[];
  salience?: string;
  semantic_density?: string;
  narrative_axis?: string[];
  is_raw?: boolean;
  is_sensitive?: boolean;
};

export type RawEdge = {
  id?: string;
  source: string;
  target: string;
  relation?: string;
  confidence?: number;
  strength?: number;
  status?: string;
  write_to_obsidian?: boolean;
  graph_only?: boolean;
  rationale?: string;
};

export type GraphNode = RawNode & {
  degree: number;
  weightedDegree: number;
  visibleLabel: string;
};

export type GraphEdge = Omit<RawEdge, "source" | "target"> & {
  source: string | GraphNode;
  target: string | GraphNode;
  relation: string;
  strength: number;
  confidence: number;
};

export type PreparedGraph = {
  nodes: GraphNode[];
  links: GraphEdge[];
  projects: string[];
  areas: string[];
  relations: string[];
  stats: {
    rawNodes: number;
    rawEdges: number;
    visibleNodes: number;
    visibleEdges: number;
    maxDegree: number;
  };
};

export type GraphFilters = {
  project: string;
  area: string;
  relation: string;
  minStrength: number;
  includeGraphOnly: boolean;
  includeWeakSimilarity: boolean;
  showIsolated: boolean;
  nodeSizeScale: number;
  linkWidthScale: number;
  linkOpacityScale: number;
  chargeStrength: number;
  linkDistance: number;
  autoRotate: boolean;
  rotationAxis: "y" | "x" | "z";
  rotationRate: number;
};

export type GraphCommand =
  | { type: "focusNode"; nodeId: string }
  | { type: "clearFocus" }
  | { type: "filterProject"; project: string }
  | { type: "filterArea"; area: string };
