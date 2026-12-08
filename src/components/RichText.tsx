import katex from "katex";
import type { ReactNode } from "react";

export function Formula({ tex, display = false }: { tex: string; display?: boolean }) {
  const html = katex.renderToString(tex, { throwOnError: false, displayMode: display, output: "html" });
  if (display) {
    return <div className="formula" dangerouslySetInnerHTML={{ __html: html }} />;
  }
  return <span className="inline-math" dangerouslySetInnerHTML={{ __html: html }} />;
}

export function Rich({ text }: { text: string }) {
  const parts = text.split(/(\$[^$]+\$)/g);
  const nodes: ReactNode[] = parts.map((part, index) => {
    if (part.startsWith("$") && part.endsWith("$") && part.length > 2) {
      return <Formula key={index} tex={part.slice(1, -1)} />;
    }
    return <span key={index}>{part}</span>;
  });
  return <>{nodes}</>;
}
