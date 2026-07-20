import { create } from "zustand";
import type { BagState, JobEvent, ReferenceSeries, Settings, TopicInfo } from "./types";

export type Workspace = "overview" | "transform" | "pose" | "mapping" | "logs";

type AppState = {
  workspace: Workspace;
  bag: BagState;
  topics: TopicInfo[];
  selectedTopics: string[];
  filter: string;
  activeJob?: JobEvent;
  settings?: Settings;
  reference?: ReferenceSeries;
  setWorkspace: (value: Workspace) => void;
  setBag: (value: BagState) => void;
  setTopics: (value: TopicInfo[]) => void;
  toggleTopic: (name: string) => void;
  setFilter: (value: string) => void;
  setJob: (value?: JobEvent) => void;
  setSettings: (value: Settings) => void;
  patchSettings: (value: Partial<Settings>) => void;
  setReference: (value?: ReferenceSeries) => void;
};

const emptyBag: BagState = { ready: false, cache_dir: "", topics: [] };

export const useAppStore = create<AppState>((set) => ({
  workspace: "overview",
  bag: emptyBag,
  topics: [],
  selectedTopics: [],
  filter: "",
  setWorkspace: (workspace) => set({ workspace }),
  setBag: (bag) => set({ bag, topics: bag.topics ?? [], selectedTopics: [] }),
  setTopics: (topics) => set({ topics }),
  toggleTopic: (name) => set((state) => ({
    selectedTopics: state.selectedTopics.includes(name)
      ? state.selectedTopics.filter((value) => value !== name)
      : [...state.selectedTopics, name],
  })),
  setFilter: (filter) => set({ filter }),
  setJob: (activeJob) => set({ activeJob }),
  setSettings: (settings) => set({ settings }),
  patchSettings: (value) => set((state) => ({ settings: state.settings ? { ...state.settings, ...value } : state.settings })),
  setReference: (reference) => set({ reference }),
}));
