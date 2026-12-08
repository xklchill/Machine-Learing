/** 去掉示例代码的公共缩进，保留换行。模板字符串里不要写 ${}。 */
export function code(raw: string): string {
  const lines = raw.replace(/^\n/, "").replace(/\s+$/, "").split("\n");
  const widths = lines
    .filter((line) => line.trim().length > 0)
    .map((line) => line.match(/^ */)?.[0].length ?? 0);
  const n = widths.length ? Math.min(...widths) : 0;
  return lines.map((line) => (line.trim().length === 0 ? "" : line.slice(n))).join("\n") + "\n";
}
