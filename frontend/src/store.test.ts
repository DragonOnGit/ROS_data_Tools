import { beforeEach, describe, expect, it } from "vitest";
import { useAppStore } from "./store";

describe("shared workspace state", () => {
  beforeEach(() => {
    useAppStore.setState({
      workspace: "overview", bag: { ready: false, cache_dir: "", topics: [] }, topics: [],
      selectedTopics: [], filter: "", activeJob: undefined, settings: undefined, reference: undefined,
    });
  });

  it("keeps point cloud selections independent and toggleable", () => {
    useAppStore.getState().toggleTopic("/cloud");
    useAppStore.getState().toggleTopic("/pose");
    expect(useAppStore.getState().selectedTopics).toEqual(["/cloud", "/pose"]);
    useAppStore.getState().toggleTopic("/cloud");
    expect(useAppStore.getState().selectedTopics).toEqual(["/pose"]);
  });

  it("shares mapping and reference settings across workspaces", () => {
    useAppStore.getState().setSettings({
      cache_dir: "", show_all: true, show_actual: true, show_expected: true,
      show_current_position: true, show_local_grid: false, reference_source: "xml",
      reference_topic: "", reference_xml_path: "reference.xml", reference_time_offset: 0.5,
      pose_show_reference_curve: true, theme: "system", language: "zh-CN",
    });
    useAppStore.getState().setWorkspace("pose");
    useAppStore.getState().patchSettings({ show_local_grid: true });
    useAppStore.getState().setWorkspace("mapping");
    expect(useAppStore.getState().settings?.show_local_grid).toBe(true);
    expect(useAppStore.getState().settings?.reference_xml_path).toBe("reference.xml");
  });
});
