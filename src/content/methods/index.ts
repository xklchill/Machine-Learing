import type { Method } from "../types";
import { appliedExtraMethods } from "./niche-applied";
import { classicalExtraMethods } from "./niche-classical";
import { clusterExtraMethods } from "./niche-cluster";
import { deepExtraMethods } from "./niche-deep";
import { manifoldExtraMethods } from "./niche-manifold";
import { paradigmMethods } from "./niche-paradigms";
import { probabilisticExtraMethods } from "./niche-probabilistic";
import { deepMethods } from "./deep";
import { generativeMethods } from "./generative";
import { sequentialMethods } from "./sequential";
import { supervisedMethods } from "./supervised";
import { treeMethods } from "./trees";
import { unsupervisedMethods } from "./unsupervised";

export const methods: Method[] = [
  ...supervisedMethods,
  ...treeMethods,
  ...unsupervisedMethods,
  ...deepMethods,
  ...generativeMethods,
  ...sequentialMethods,
  ...manifoldExtraMethods,
  ...clusterExtraMethods,
  ...classicalExtraMethods,
  ...probabilisticExtraMethods,
  ...appliedExtraMethods,
  ...deepExtraMethods,
  ...paradigmMethods,
];

export const methodMap: Record<string, Method> = Object.fromEntries(methods.map((method) => [method.id, method]));
