import { useSearchParams } from "react-router-dom";
import { GROUP_ORDER, methods, tasks } from "../content";
import { MethodCard } from "../components/MethodCard";
import { filterMethods } from "../lib/search";
import { useTitle } from "../lib/useTitle";

export function HomePage() {
  useTitle("机器学习方法手册");
  const [params, setParams] = useSearchParams();
  const q = params.get("q") ?? "";
  const mode = params.get("mode") === "all" ? "all" : "any";
  const taskIds = (params.get("tasks") ?? "").split(",").filter((id) => tasks.some((task) => task.id === id));
  const filtered = filterMethods({ q, taskIds, mode });

  function update(mutate: (next: URLSearchParams) => void) {
    setParams(
      (prev) => {
        const next = new URLSearchParams(prev);
        mutate(next);
        return next;
      },
      { replace: true },
    );
  }

  function toggleTask(id: string) {
    update((next) => {
      const current = (next.get("tasks") ?? "").split(",").filter(Boolean);
      const value = current.includes(id) ? current.filter((item) => item !== id) : [...current, id];
      if (value.length) next.set("tasks", value.join(","));
      else next.delete("tasks");
    });
  }

  const selected = tasks.filter((task) => taskIds.includes(task.id));

  return (
    <div className="home">
      <section className="hero">
        <div>
          <p className="kicker">先确认任务，再读方法</p>
          <h1>一个方法可以属于多个任务。</h1>
          <p className="lede">
            按你要解决的问题查找主流机器学习方法。每页说明它优化什么、依赖什么假设、容易错在哪里，并给出一份可运行的 Python 最小示例。
          </p>
        </div>
        <dl className="stats">
          <div>
            <dt>方法</dt>
            <dd>{methods.length}</dd>
          </div>
          <div>
            <dt>任务</dt>
            <dd>{tasks.length}</dd>
          </div>
        </dl>
      </section>

      <section className="filters" aria-label="按任务筛选">
        <div className="filters-head">
          <h2>任务筛选</h2>
          <div className="mode" role="group" aria-label="多任务匹配方式">
            <button type="button" aria-pressed={mode === "any"} onClick={() => update((next) => next.delete("mode"))}>
              包含任一
            </button>
            <button
              type="button"
              aria-pressed={mode === "all"}
              onClick={() => update((next) => next.set("mode", "all"))}
            >
              同时包含
            </button>
          </div>
          {q || taskIds.length ? (
            <button
              type="button"
              className="text-button"
              onClick={() =>
                update((next) => {
                  next.delete("q");
                  next.delete("tasks");
                  next.delete("mode");
                })
              }
            >
              清空
            </button>
          ) : null}
        </div>
        <p className="hint">可多选。选中至少两个任务时，「同时包含」只保留同时带有这些标签的方法。任务说明在目录中。</p>
        {GROUP_ORDER.map((group) => (
          <div className="filter-group" key={group}>
            <span>{group}</span>
            <div>
              {tasks
                .filter((task) => task.group === group)
                .map((task) => {
                  const count = methods.filter((method) => method.tasks.includes(task.id)).length;
                  const on = taskIds.includes(task.id);
                  return (
                    <button
                      key={task.id}
                      type="button"
                      className="chip"
                      aria-pressed={on}
                      aria-label={`${task.name}，${count} 个方法`}
                      title={task.name}
                      onClick={() => toggleTask(task.id)}
                    >
                      {task.short}
                      <span aria-hidden="true">{count}</span>
                    </button>
                  );
                })}
            </div>
          </div>
        ))}
      </section>

      <p className="result-count" aria-live="polite">
        {filtered.length} 个方法
        {selected.length ? ` · ${mode === "all" ? "同时属于" : "属于"} ${selected.map((task) => task.short).join("、")}` : ""}
        {q ? ` · 检索「${q.trim()}」` : ""}
      </p>

      {filtered.length === 0 ? (
        <p className="empty">没有匹配的方法。试试任务名、英文缩写，或减少已选任务。</p>
      ) : (
        <div className="card-grid">
          {filtered.map((method) => (
            <MethodCard key={method.id} method={method} />
          ))}
        </div>
      )}
    </div>
  );
}
