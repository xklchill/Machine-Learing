import { useState } from "react";

const KEYWORDS = new Set(
  "import from as def class return if elif else for while in not and or with None True False lambda try except finally raise yield pass break continue assert del is".split(
    " ",
  ),
);

type Token = { kind: string; text: string };

function highlight(code: string): Token[] {
  const pattern =
    /(#.*)|("""[\s\S]*?"""|'''[\s\S]*?'''|"(?:\\.|[^"\\])*"|'(?:\\.|[^'\\])*')|(\b\d+(?:\.\d+)?(?:e[+-]?\d+)?\b)|(\b[A-Za-z_]\w*\b)|(\s+)|([\s\S])/g;
  const tokens: Token[] = [];
  for (const match of code.matchAll(pattern)) {
    const text = match[0];
    let kind = "plain";
    if (match[1]) kind = "cm";
    else if (match[2]) kind = "str";
    else if (match[3]) kind = "num";
    else if (match[4]) kind = KEYWORDS.has(text) ? "kw" : "plain";
    tokens.push({ kind, text });
  }
  return tokens;
}

export function CodeBlock({ filename, code }: { filename: string; code: string }) {
  const [copied, setCopied] = useState(false);

  async function copy() {
    try {
      await navigator.clipboard.writeText(code);
      setCopied(true);
      window.setTimeout(() => setCopied(false), 1400);
    } catch {
      setCopied(false);
    }
  }

  return (
    <div className="code-window">
      <div className="code-bar">
        <span>{filename}</span>
        <button type="button" onClick={() => void copy()}>
          {copied ? "已复制" : "复制"}
        </button>
      </div>
      <pre>
        <code>
          {highlight(code).map((token, index) => (
            <span key={index} className={token.kind === "plain" ? undefined : `tok-${token.kind}`}>
              {token.text}
            </span>
          ))}
        </code>
      </pre>
    </div>
  );
}
