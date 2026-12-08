import { NavLink, Outlet } from "react-router-dom";
import { GROUP_ORDER, methods, tasks } from "../content";
import { SearchBox } from "./SearchBox";
import { useTheme } from "./Theme";

export function Layout() {
  const { theme, toggle } = useTheme();
  return (
    <>
      <a className="skip" href="#main">
        跳到内容
      </a>
      <header className="header">
        <NavLink to="/" className="brand" end>
          <span className="seal" aria-hidden="true">
            册
          </span>
          <span>
            <strong>机器学习方法手册</strong>
            <small>按任务查阅原理与用法</small>
          </span>
        </NavLink>
        <SearchBox />
        <button type="button" className="theme-toggle" onClick={toggle} aria-label={theme === "dark" ? "切换到浅色" : "切换到深色"}>
          {theme === "dark" ? "浅色" : "深色"}
        </button>
      </header>
      <div className="frame">
        <nav className="sidenav" aria-label="任务">
          <NavLink to="/" end className="task-link home-link">
            全部方法
            <span>{methods.length}</span>
          </NavLink>
          {GROUP_ORDER.map((group) => (
            <div className="nav-group" key={group}>
              <p className="group-label">{group}</p>
              {tasks
                .filter((task) => task.group === group)
                .map((task) => {
                  const count = methods.filter((method) => method.tasks.includes(task.id)).length;
                  return (
                    <NavLink key={task.id} to={`/tasks/${task.id}`} className="task-link" title={task.name}>
                      {task.short}
                      <span>{count}</span>
                    </NavLink>
                  );
                })}
            </div>
          ))}
        </nav>
        <main id="main">
          <Outlet />
        </main>
      </div>
      <footer className="footer">
        <p>静态手册。示例在本地 Python 环境运行，网页不连接模型接口。</p>
      </footer>
    </>
  );
}
