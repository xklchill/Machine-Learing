# Machine-Learing

中文机器学习方法手册。按任务查阅方法：主流方法和较少讲授的方法放在同一套目录里。每个方法页说明原理、适用边界和常见错误，并给出一份可在本地运行的 Python 最小示例。界面和解释为简体中文。

## 本地运行

需要 Node.js 20 或更新版本。

```bash
npm install
npm run dev
```

浏览器打开终端里给出的本地地址（默认 `http://127.0.0.1:5173`）。检索、筛选和页面跳转都在浏览器内完成，不需要登录或后端数据库。

生产构建：

```bash
npm run build
npm run preview
```

请通过开发服务器或 `vite preview` 打开。不要直接双击 `dist/index.html`，否则前端路由无法匹配路径。

`npm run build` 会先检查内容：任务链接是否存在、公式能否排版、示例是否为合法 Python，然后再做类型检查和打包。

## 页面

- 首页是方法目录，可检索名称、缩写和正文，并按任务多选筛选。匹配方式分「包含任一」和「同时包含」。
- 每个任务有单独的说明页，列出带该标签的方法。一个方法可以出现在多个任务下。
- 方法页包含一句话简介、可点击的任务标签、分步原理、优缺点、常见坑、关键旋钮、Python 示例和相关方法。

## 内容放在哪里

说明文字和示例都在 `src/content/`，不写在页面组件里。

| 路径 | 作用 |
| --- | --- |
| `src/content/tasks.ts` | 任务分类、短名、选型提示 |
| `src/content/methods/*.ts` | 方法条目 |
| `src/content/types.ts` | 条目的字段 |
| `scripts/check.ts` | 链接、公式和 Python 语法检查 |

新增一个方法时，在相应的 `methods/*.ts` 里追加一个对象，填好 `tasks`、`principle`、`python` 和 `related`，再在 `src/content/methods/index.ts` 的数组中保留该文件的导出。然后运行 `npm run check`。

当前收录 125 个方法、15 类任务：分类、回归、聚类、降维、异常检测、推荐、时间序列、视觉、自然语言、图、强化学习、生成模型、集成、概率与贝叶斯、表示学习。图学习单独成类；其余冷门方法按原有任务多标签归入，例如符号回归在回归、COPOD 在异常检测、霍普菲尔德网络在表示学习与生成模型。

## 示例代码的依赖

网站本身只需要 npm 依赖。页面上的 Python 不在网页里执行。经典方法示例使用 scikit-learn；神经网络示例使用 PyTorch；部分库需要单独安装：

- `xgboost`、`lightgbm`、`catboost`
- `umap-learn`
- `statsmodels`（含霍尔特-温特斯）
- `prophet`
- `transformers`（BERT 示例还会下载模型权重）
- 可选：`scikit-fuzzy`、`sklearn-crfsuite`、`gplearn`、`imbalanced-learn`、`pyod`、`ruptures`、`dowhy`。页面在对应方法里写了 `pip install`，示例本身尽量用 NumPy 或 scikit-learn 把核心迭代写出来，不依赖这些包也能读懂。

只使用 NumPy 的示例（矩阵分解、HMM、检测后处理）没有这些额外依赖。示例数据是合成的，用来看清接口和张量形状，不是性能比较。

## 界面截图

- [首页目录与任务筛选](screenshots/01-home-catalog.png)（含第二批方法后的总数）
- [霍普菲尔德网络](screenshots/06-method-hopfield.png)（冷门方法页）
- [分类任务页](screenshots/02-task-classification.png)
- [逻辑回归：原理与 Python 示例](screenshots/03-method-logistic.png)
- [多任务筛选加检索](screenshots/04-search-filters.png)
- [窄屏首页](screenshots/05-home-mobile.png)
