import { execFileSync } from "node:child_process";
import { mkdtempSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import katex from "katex";
import { methods, tasks } from "../src/content";

const problems: string[] = [];

function fail(message: string) {
  problems.push(message);
}

const ids = new Set<string>();
for (const method of methods) {
  if (ids.has(method.id)) fail(`重复 id：${method.id}`);
  ids.add(method.id);
  if (method.summary.length < 18) fail(`${method.id} 简介过短`);
  if (method.principle.length < 3) fail(`${method.id} 原理段落不足`);
  if (method.pros.length < 3 || method.cons.length < 2) fail(`${method.id} 优缺点不足`);
  if (method.pitfalls.length < 2 || method.knobs.length < 2) fail(`${method.id} 坑或旋钮不足`);
  if (method.related.length < 2) fail(`${method.id} 相关方法不足`);
  if (method.sources.length < 1) fail(`${method.id} 缺少文献`);
  if (method.tasks.length < 1) fail(`${method.id} 没有任务`);
  if (method.python.length < 1 || method.python.some((sample) => sample.code.split("\n").length < 8)) {
    fail(`${method.id} 的 Python 示例过短`);
  }
  const blob = JSON.stringify(method);
  if (/lorem|TODO|placeholder|占位/i.test(blob)) fail(`${method.id} 含有占位文本`);
  for (const taskId of method.tasks) {
    if (!tasks.some((task) => task.id === taskId)) fail(`${method.id} 引用了未知任务 ${taskId}`);
  }
  for (const related of method.related) {
    if (related === method.id) fail(`${method.id} 关联了自己`);
    if (!methods.some((item) => item.id === related)) fail(`${method.id} 关联了未知方法 ${related}`);
  }
  for (const block of method.principle) {
    const text = block.paragraphs.join("");
    if (text.length < 80) fail(`${method.id} / ${block.title} 正文过短`);
    if (block.formula) render(method.id, block.formula.tex, true);
  }
  collectMath(method.id, blob);
}

for (const task of tasks) {
  const count = methods.filter((method) => method.tasks.includes(task.id)).length;
  if (count < 2) fail(`任务 ${task.id} 只有 ${count} 个方法`);
  if (task.body.some((paragraph) => paragraph.length < 40)) fail(`任务 ${task.id} 说明过短`);
}

const dir = mkdtempSync(join(tmpdir(), "ml-handbook-"));
methods.forEach((method, index) => {
  method.python.forEach((sample, sampleIndex) => {
    const file = join(dir, `${index}-${sampleIndex}.py`);
    writeFileSync(file, sample.code, "utf8");
    try {
      execFileSync("python3", ["-m", "py_compile", file], { stdio: "pipe" });
    } catch (error) {
      const stderr = error instanceof Error && "stderr" in error ? String(error.stderr) : String(error);
      fail(`${method.id} Python 语法错误\n${stderr}`);
    }
  });
});

if (problems.length) {
  console.error(problems.join("\n\n"));
  process.exit(1);
}

const counts = tasks.map((task) => `${task.short} ${methods.filter((method) => method.tasks.includes(task.id)).length}`);
console.log(`方法 ${methods.length} 个；${counts.join("，")}`);

function render(id: string, tex: string, display: boolean) {
  try {
    katex.renderToString(tex, { throwOnError: true, displayMode: display });
  } catch (error) {
    fail(`${id} 公式无法渲染：${tex}\n${error instanceof Error ? error.message : String(error)}`);
  }
}

function collectMath(id: string, blob: string) {
  const matches = blob.matchAll(/\$([^$]+)\$/g);
  for (const match of matches) render(id, match[1], false);
}
