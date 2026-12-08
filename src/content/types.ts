export type TaskId =
  | "classification"
  | "regression"
  | "clustering"
  | "dimensionality"
  | "anomaly"
  | "ranking"
  | "timeseries"
  | "vision"
  | "nlp"
  | "graph"
  | "rl"
  | "generative"
  | "ensemble"
  | "probabilistic"
  | "representation";

export interface Task {
  id: TaskId;
  /** 任务页标题 */
  name: string;
  /** 筛选芯片与侧栏用的短名 */
  short: string;
  group: string;
  lede: string;
  body: string[];
  /** 什么信号出现时，先想到这一类 */
  cues: string[];
}

export interface Formula {
  tex: string;
  caption?: string;
}

export interface PrincipleBlock {
  title: string;
  paragraphs: string[];
  formula?: Formula;
  /** 算法步骤，按顺序渲染成有序列表 */
  steps?: string[];
}

export interface CodeSample {
  filename: string;
  caption: string;
  /** 需要单独安装的库，用中文顿号分隔 */
  requires: string;
  code: string;
}

export interface Knob {
  name: string;
  hint: string;
}

export interface Pitfall {
  title: string;
  detail: string;
}

export interface Method {
  id: string;
  name: string;
  nameEn: string;
  /** 一句话简介 */
  summary: string;
  family: string;
  tasks: TaskId[];
  libraries: string[];
  /** 检索用别名，不直接展示 */
  aliases: string[];
  principle: PrincipleBlock[];
  pros: string[];
  cons: string[];
  pitfalls: Pitfall[];
  knobs: Knob[];
  python: CodeSample[];
  related: string[];
  sources: string[];
}
