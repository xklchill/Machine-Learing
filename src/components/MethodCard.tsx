import { Link } from "react-router-dom";
import { taskMap, type Method } from "../content";

export function MethodCard({ method }: { method: Method }) {
  return (
    <Link className="card" to={`/methods/${method.id}`}>
      <p className="kicker">{method.family}</p>
      <h2>{method.name}</h2>
      <p className="en">{method.nameEn}</p>
      <p className="summary">{method.summary}</p>
      <ul className="tag-row">
        {method.tasks.map((id) => (
          <li key={id}>{taskMap[id].short}</li>
        ))}
      </ul>
    </Link>
  );
}
