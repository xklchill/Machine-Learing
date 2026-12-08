import { useEffect, useRef, useState } from "react";
import { useLocation, useNavigate } from "react-router-dom";

export function SearchBox() {
  const location = useLocation();
  const navigate = useNavigate();
  const inputRef = useRef<HTMLInputElement>(null);
  const composing = useRef(false);
  const params = new URLSearchParams(location.search);
  const urlQuery = location.pathname === "/" ? (params.get("q") ?? "") : "";
  const [draft, setDraft] = useState(urlQuery);

  useEffect(() => {
    function onKey(event: KeyboardEvent) {
      const target = event.target as HTMLElement | null;
      const typing = target && (target.tagName === "INPUT" || target.tagName === "TEXTAREA");
      if (event.key === "/" && !typing) {
        event.preventDefault();
        inputRef.current?.focus();
      }
    }
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, []);

  useEffect(() => {
    if (location.pathname !== "/") return;
    if (document.activeElement === inputRef.current) return;
    setDraft(new URLSearchParams(location.search).get("q") ?? "");
  }, [location.pathname, location.search]);

  function commit(value: string, replace: boolean) {
    const onHome = window.location.pathname === "/";
    const next = new URLSearchParams(onHome ? window.location.search : "");
    const trimmed = value.trim();
    if (trimmed) next.set("q", trimmed);
    else next.delete("q");
    navigate({ pathname: "/", search: next.toString() }, { replace: onHome ? replace : false });
  }

  return (
    <form
      className="search"
      role="search"
      onSubmit={(event) => {
        event.preventDefault();
        commit(draft, false);
      }}
    >
      <input
        ref={inputRef}
        value={draft}
        onChange={(event) => {
          const value = event.target.value;
          setDraft(value);
          if (!composing.current && location.pathname === "/") commit(value, true);
        }}
        onCompositionStart={() => {
          composing.current = true;
        }}
        onCompositionEnd={(event) => {
          composing.current = false;
          if (location.pathname === "/") commit(event.currentTarget.value, true);
        }}
        placeholder="检索方法、缩写或任务"
        aria-label="检索方法"
        spellCheck={false}
      />
    </form>
  );
}
