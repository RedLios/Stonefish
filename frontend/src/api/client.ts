declare global {
  interface Window {
    stonefishDesktop?: {
      isElectron: boolean;
      apiBaseUrl: string;
    };
  }
}

const API_BASE =
  typeof window !== "undefined" && window.stonefishDesktop?.apiBaseUrl
    ? window.stonefishDesktop.apiBaseUrl
    : "";

async function requestJson<T>(path: string, init?: RequestInit): Promise<T> {
  const res = await fetch(`${API_BASE}${path}`, {
    headers: { "Content-Type": "application/json" },
    ...init,
  });
  const data = await res.json();
  if (!res.ok) {
    throw new Error(data?.error || `HTTP ${res.status}`);
  }
  return data as T;
}

export interface HealthResponse {
  ok: boolean;
  mode: string;
  schema_version: string;
  operator_count: number;
  loadout_count: number;
  codebook_stages: number;
  codebook_k_3x3: number;
  codebook_k_4x3: number;
  clear_record_count: number;
}

export interface OperatorItem {
  char_id: string;
  name: string;
  appellation: string;
  rarity: number;
  profession: string;
  sub_profession_id: string;
  sub_profession_name: string;
  position: string;
  nation_id: string;
  group_id: string;
  team_id: string;
  cost: number;
  block_cnt: number;
  max_hp: number;
  atk: number;
  defense: number;
  magic_resistance: number;
  skills: { slot: number; name: string; sp_cost: number; skill_type: string }[];
  talents: { name: string; description: string }[];
  avatar_url: string | null;
}

export interface LoadoutSummary {
  loadout_id: string;
  char_id: string;
  name: string;
  rarity: number;
  profession: string;
  sub_profession_name: string;
  nation_id: string;
  group_id: string;
  skill_slot: number;
  skill_name: string;
  cost: number;
  cycle_single_dps: number;
  active_multi_dps: number;
  capabilities: string[];
  avatar_url: string | null;
}

export interface SimilarLoadoutsResponse {
  source: LoadoutSummary;
  matches: (LoadoutSummary & {
    similarity: number;
    group_similarities: Record<string, number>;
  })[];
}

export interface StageListItem {
  stage_id: string;
  code: string;
  name: string;
  zone_id: string;
  stage_type: string;
  danger_level: string;
}

export interface TileCell {
  row: number;
  col: number;
  tile_key: string;
  buildable_type: string;
  height_type: string;
  passable_mask: string;
}

export interface MotifShare {
  motif_id: number;
  scale_label: string;
  name_kr: string;
  description_kr: string;
  tactical_role_hint: string;
  patch_count: number;
  share_ratio: number;
  preview_grid: string[][];
  matched_cells: [number, number][];
}

export interface StageDetailResponse {
  stage_id: string;
  code: string;
  name: string;
  danger_level: string;
  character_limit: number;
  max_life_point: number;
  initial_cost: number;
  rows: number;
  cols: number;
  tile_grid: TileCell[][];
  routes_preview: { motion_mode: string; points: [number, number][] }[];
  enemies: {
    enemy_id: string;
    name: string;
    level_type: string;
    count: number;
    max_hp: number;
    atk: number;
    defense: number;
    magic_resistance: number;
    motion: string;
    gimmick_tags: string[];
  }[];
  enemy_summary: {
    total_enemies: number;
    boss_count: number;
    elite_count: number;
    aerial_count: number;
    max_def: number;
    max_res: number;
  };
  patterns: {
    total_patches: number;
    total_patches_3x3: number;
    total_patches_4x3: number;
    fidelity: number;
    fidelity_3x3: number;
    fidelity_4x3: number;
    dominant_motifs: MotifShare[];
    similar_stages: {
      stage_id: string;
      stage_code: string;
      stage_name: string;
      pattern_similarity: number;
      shared_motifs: string[];
    }[];
  };
}

export interface NextOpSuggestion {
  loadout_id: string;
  char_id: string;
  name: string;
  rarity: number;
  profession: string;
  sub_profession_name: string;
  nation_id: string;
  group_id: string;
  skill_slot: number;
  skill_name: string;
  phase: number;
  level: number;
  total_score: number;
  probability: number;
  stage_gap_score: number;
  talent_synergy_score: number;
  spatial_synergy_score: number;
  neural_residual: number;
  synergy_reasons: string[];
  best_partner_name: string;
  avatar_url: string | null;
}

export interface NextOpResponse {
  stage_id: string;
  stage_code: string;
  stage_name: string;
  seeds: {
    loadout_id: string;
    char_id: string;
    name: string;
    skill_slot: number;
    rarity: number;
    profession: string;
  }[];
  suggestions: NextOpSuggestion[];
}

export interface MinSpecResponse {
  stage_id: string;
  stage_code: string;
  stage_name: string;
  clear_prob: number;
  total_spec_cost: number;
  sim_verified_stars: number;
  members: {
    loadout_id: string;
    char_id: string;
    name: string;
    rarity: number;
    profession: string;
    skill_slot: number;
    phase: number;
    level: number;
    role_tag: string;
    primary_gate_name: string;
  }[];
  placements: {
    char_id: string;
    name: string;
    skill_slot: number;
    row: number;
    col: number;
    direction: number;
    role_tag: string;
    is_token: boolean;
    reason: string;
    base_range_cells: [number, number][];
  }[];
}

export interface RecordsResponse {
  total: number;
  contributors: {
    contributor_id: string;
    display_name: string;
    status: string;
    record_count: number;
    clear_count: number;
  }[];
  items: {
    record_id: string;
    stage_id: string;
    stage_code: string;
    cleared: boolean;
    stars: number;
    source: string;
    contributor_id: string;
    created_at: string;
    notes: string;
    squad: { char_id: string; skill_slot: number; phase: number; level: number }[];
    placement_count: number;
  }[];
}

export const api = {
  health: () => requestJson<HealthResponse>("/api/health"),
  operators: (q = "", profession = "ALL", limit = 80) =>
    requestJson<{ total: number; items: OperatorItem[] }>(
      `/api/operators?q=${encodeURIComponent(q)}&profession=${encodeURIComponent(profession)}&limit=${limit}`
    ),
  similarLoadouts: (query: string, skill?: number, topK = 12) => {
    const sk = skill !== undefined ? `&skill=${skill}` : "";
    return requestJson<SimilarLoadoutsResponse>(
      `/api/loadout/similar?query=${encodeURIComponent(query)}${sk}&top_k=${topK}`
    );
  },
  stages: (q = "", type = "ALL", limit = 80) =>
    requestJson<{ total: number; items: StageListItem[] }>(
      `/api/stages?q=${encodeURIComponent(q)}&type=${encodeURIComponent(type)}&limit=${limit}`
    ),
  stageDetail: (stageId: string) =>
    requestJson<StageDetailResponse>(`/api/stages/${encodeURIComponent(stageId)}`),
  nextOperators: (stageId: string, seeds: string[], topK = 10) =>
    requestJson<NextOpResponse>("/api/synergy/next-op", {
      method: "POST",
      body: JSON.stringify({ stage_id: stageId, seeds, top_k: topK }),
    }),
  minSpecRecommend: (stageId: string) =>
    requestJson<MinSpecResponse>("/api/recommend/min-spec", {
      method: "POST",
      body: JSON.stringify({ stage_id: stageId, target_prob: 0.65, verify_with_sim: false }),
    }),
  records: (limit = 60) => requestJson<RecordsResponse>(`/api/records?limit=${limit}`),
  assetUrl: (rel: string | null) => (rel ? `${API_BASE}${rel}` : null),
};
