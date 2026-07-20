export type TopicInfo = {
  name: string;
  msg_type: string;
  message_count: number;
  start_time: number;
  end_time: number;
  duration: number;
  frame_ids: string[];
  csv_path: string;
  csv_row_count: number;
  cache_state: string;
};

export type BagState = {
  ready: boolean;
  path?: string;
  backend?: string;
  cache_dir: string;
  cache_reused?: boolean;
  topics: TopicInfo[];
};

export type JobEvent = {
  type: string;
  job_id: string;
  stage: string;
  current: number;
  total: number;
  message: string;
  status: "queued" | "running" | "completed" | "failed" | "cancelled";
  error?: string | null;
  result?: any;
};

export type Settings = {
  cache_dir: string;
  show_all: boolean;
  show_actual: boolean;
  show_expected: boolean;
  show_current_position: boolean;
  show_local_grid: boolean;
  reference_source: "topic" | "xml";
  reference_topic: string;
  reference_xml_path: string;
  reference_time_offset: number;
  pose_show_reference_curve: boolean;
  theme: "system" | "light" | "dark";
  language: "zh-CN" | "en-US";
};

export type PoseSeries = {
  timestamp: number[];
  x: number[];
  y: number[];
  z: number[];
  roll: number[];
  pitch: number[];
  yaw: number[];
  total_points: number;
  sampled_points: number;
};

export type ReferenceSeries = PoseSeries & {
  point_times: number[];
  offsets: number[];
  source: { source: "topic" | "xml"; topic: string; xml_path: string; bag_start: number };
};

export type GridMetadata = {
  map_id: string;
  width: number;
  height: number;
  origin: [number, number];
  resolution: number;
  dtype: "int8";
  occupied_value: number;
  free_value: number;
  unknown_value: number;
  statistics: Record<string, number>;
};
