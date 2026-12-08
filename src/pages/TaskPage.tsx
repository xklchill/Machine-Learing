import { Link, useParams } from "react-router-dom";
import { methods, taskMap } from "../content";
import type { TaskId } from "../content";
import { MethodCard } from "../components/MethodCard";
import { useTitle } from "../lib/useTitle";

export function TaskPage() {
  const { taskId = "" } = useParams();
  const task = taskMap[taskId as TaskId];
  useTitle(task ? task.name : "未找到任务");
  if (!task) {
    return (
      <div className="missing">
        <h1>没有这个任务</h1>
        <p>左侧目录列出了全部任务。</p>
        <Link to="/">返回目录</Link>
      </div>
    );
  }
  const listed = methods.filter((method) => method.tasks.includes(task.id));
  return (
    <article className="task-page">
      <p className="kicker">任务</p>
      <h1>{task.name}</h1>
      <p className="lede">{task.lede}</p>
      {task.body.map((paragraph) => (
        <p key={paragraph}>{paragraph}</p>
      ))}
      <h2>先想到它，如果</h2>
      <ul className="cues">
        {task.cues.map((cue) => (
          <li key={cue}>{cue}</li>
        ))}
      </ul>
      <h2>本任务下的方法</h2>
      <p className="hint">{listed.length} 个方法带有这个标签。带多个标签的方法也会出现在其他任务页。</p>
      <div className="card-grid">
        {listed.map((method) => (
          <MethodCard key={method.id} method={method} />
        ))}
      </div>
    </article>
  );
}
