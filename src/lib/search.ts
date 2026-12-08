import { methodMap, methods, taskMap, tasks } from "../content";
import type { Method, TaskId } from "../content";

const blobs = new Map<string, string>();

function blob(method: Method): string {
  const cached = blobs.get(method.id);
  if (cached) return cached;
  const parts: string[] = [
    method.name,
    method.nameEn,
    method.summary,
    method.family,
    ...method.aliases,
    ...method.libraries,
    ...method.tasks.map((id) => `${taskMap[id].name} ${taskMap[id].short}`),
  ];
  for (const block of method.principle) {
    parts.push(block.title, ...block.paragraphs, block.formula?.caption ?? "", ...(block.steps ?? []));
  }
  parts.push(...method.pros, ...method.cons, ...method.pitfalls.flatMap((item) => [item.title, item.detail]));
  parts.push(...method.knobs.flatMap((knob) => [knob.name, knob.hint]));
  const text = parts.join("\n").toLowerCase();
  blobs.set(method.id, text);
  return text;
}

export function filterMethods(query: { q: string; taskIds: string[]; mode: "any" | "all" }): Method[] {
  const q = query.q.trim().toLowerCase();
  const known = new Set(tasks.map((task) => task.id));
  const taskIds = query.taskIds.filter((id): id is TaskId => known.has(id as TaskId));
  return methods.filter((method) => {
    const taskOk =
      taskIds.length === 0 ||
      (query.mode === "all"
        ? taskIds.every((id) => method.tasks.includes(id))
        : taskIds.some((id) => method.tasks.includes(id)));
    if (!taskOk) return false;
    if (!q) return true;
    return blob(method).includes(q);
  });
}

export function getMethod(id: string): Method | undefined {
  return methodMap[id];
}
