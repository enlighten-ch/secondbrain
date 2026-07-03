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

export type NodeColorMode = "type" | "project" | "area" | "salience";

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
  nodeColorMode: NodeColorMode;
  nodeColorOverrides: Record<string, string>;
  categoryFocusUnrelatedLinkOpacity: number;
  chargeStrength: number;
  linkDistance: number;
  autoRotate: boolean;
  rotationAxis: "y" | "x" | "z";
  rotationRate: number;
  showMultiNeighborLinks: boolean;
  neuralActivation: boolean;
  activationRate: number;
  performanceMode: boolean;
  settleSeconds: number;
};

export type GraphCommand =
  | { type: "focusNode"; nodeId: string }
  | { type: "clearFocus" }
  | { type: "filterProject"; project: string }
  | { type: "filterArea"; area: string };

export type EvaluationEvent = {
  event: string;
  source?: string;
  target?: string;
  relation?: string;
  confidence?: number;
  progress?: number;
  edge_index?: number;
  total_edges?: number;
  stage?: string;
  overall_quality?: number;
  verdict?: string;
  timestamp?: string;
};

export type SecondbrainNotification = {
  severity?: "info" | "success" | "warning" | "error" | "action_required" | string;
  title?: string;
  message?: string;
  action_label?: string;
  secondary_action_label?: string;
};

export type SecondbrainPipelineStage = {
  stage?: string;
  name?: string;
  status?: string;
  started_at?: string;
  completed_at?: string;
  current_item?: string;
  progress?: number;
  error?: string;
  next_action?: string;
};

export type SecondbrainStatus = {
  status?: string;
  current_cycle?: string;
  current_step?: string;
  updated_at?: string;
  last_error?: string;
  user_action_required?: string;
  notification?: SecondbrainNotification;
  pipeline?: SecondbrainPipelineStage[];
  chatgpt_export?: {
    ready?: boolean;
    message_id?: string;
    subject?: string;
    received_at?: string;
    download_url_hash?: string;
    planned_path?: string;
    registered_zip_path?: string;
    sha256?: string;
  };
  last_gpt_export_fetch_status?: string;
  last_gpt_export_fetch_completed_at?: string;
  last_update_status?: string;
  last_update_completed_at?: string;
  next_fetch_due_at?: string;
  graph?: {
    nodes?: number;
    edges?: number;
    generated_at?: string;
  };
};
