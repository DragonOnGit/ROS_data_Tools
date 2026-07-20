import i18next from "i18next";

void i18next.init({
  lng: "zh-CN",
  fallbackLng: "en-US",
  resources: {
    "zh-CN": { translation: {
      appName: "ROS Data Tools", openBag: "打开 Bag", cache: "缓存",
      overview: "数据概览", transform: "坐标转换", pose: "位姿分析",
      mapping: "建图", logs: "日志", noBag: "尚未加载 Bag 文件",
      topics: "话题数据", filterTopics: "筛选名称、类型或坐标系",
      forceRebuild: "强制重建", clearCache: "清理当前缓存", changeCache: "修改缓存目录",
      noMatchingTopics: "没有匹配话题", noMatchingTopicsBody: "调整筛选条件或先打开一个 bag 文件。",
      selected: "已选择", topicUnit: "个话题", overviewStart: "从一个 bag 文件开始",
      overviewStartBody: "打开文件后，所有话题会按 CSV 缓存并在此处显示。",
      switchTheme: "切换主题", switchLanguage: "Switch to English", settings: "应用设置",
    }},
    "en-US": { translation: {
      appName: "ROS Data Tools", openBag: "Open bag", cache: "Cache",
      overview: "Overview", transform: "Transforms", pose: "Pose",
      mapping: "Mapping", logs: "Logs", noBag: "No bag loaded",
      topics: "Topics", filterTopics: "Filter by name, type, or frame",
      forceRebuild: "Rebuild cache", clearCache: "Clear current cache", changeCache: "Change cache directory",
      noMatchingTopics: "No matching topics", noMatchingTopicsBody: "Change the filter or open a bag file.",
      selected: "Selected", topicUnit: "topics", overviewStart: "Start with a bag file",
      overviewStartBody: "Topics are streamed to CSV and shown here after import.",
      switchTheme: "Switch theme", switchLanguage: "切换到中文", settings: "Settings",
    }},
  },
});

export default i18next;
