import { Link } from "react-router-dom";
import { useTitle } from "../lib/useTitle";

export function NotFound() {
  useTitle("未找到页面");
  return (
    <div className="missing">
      <h1>没有这一页</h1>
      <p>方法与任务都从目录进入。</p>
      <Link to="/">返回目录</Link>
    </div>
  );
}
