import { useEffect } from "react";

export function useTitle(title: string) {
  useEffect(() => {
    document.title = title === "机器学习方法手册" ? title : `${title} · 机器学习方法手册`;
  }, [title]);
}
