import type { Method } from "../types";
import { code } from "../text";

export const clusterExtraMethods: Method[] = [
  {
    id: "mean-shift",
    name: "均值漂移",
    nameEn: "Mean Shift",
    summary: "沿核密度的梯度把点挪向局部峰，峰的个数就是组数，不必事先指定。",
    family: "聚类",
    tasks: ["clustering"],
    libraries: ["scikit-learn"],
    aliases: ["Mean Shift", "均值漂移"],
    principle: [
      {
        title: "每个点走向自己附近的密度峰",
        paragraphs: [
          "给定带宽 h 的核（通常是平坦核或高斯），均值漂移计算当前点邻域内样本的加权平均，然后把点移到这个平均。反复做，点沿密度上升的方向移动，最后停在一个模上。停在同一个模的点被标成同一组。组数等于找到的模的个数，不是输入参数。",
          "带宽是唯一关键的尺度。h 小则峰多、容易把噪声当成组；h 大则峰被抹平，组被合并。sklearn 可以用 estimate_bandwidth 从数据给一个起点，那是分位数启发式，不是密度估计的最优带宽。",
        ],
      },
      {
        title: "和 KDE、k-means 的关系",
        paragraphs: [
          "均值漂移优化的是核密度的模，不最小化组内平方和。组可以是不规则的，只要每个组有一个密度峰。多个峰连成一座平顶时，漂移可能停在平台的不同位置，实现上会把足够近的峰合并。",
          "它比 k-means 贵：朴素实现每一步都要看邻域。样本上万、维数高时，距离集中，带宽很难设，应先降维或换 BIRCH、小批量 k-means。",
        ],
      },
      {
        title: "平的核与收敛",
        paragraphs: [
          "平坦核（半径 h 内权重相同）的均值漂移有收敛到局部峰的证明，并且步长由算法自己决定。高斯核在实践中更平滑，收敛论证要另外写。不要把迭代次数设得很小就停，未收敛的点还在半山腰，标签没有意义。",
        ],
      },
    ],
    pros: ["不必指定组数，组数来自密度的模。", "能发现非球形的组，只要各组有自己的峰。", "带宽有直接的长度单位，可以按领域尺度来想。"],
    cons: ["带宽敏感，高维距离失效。", "计算量随样本和邻域查询增长。", "平顶密度和重叠的峰会被合并规则影响。"],
    pitfalls: [
      { title: "不缩放就设带宽", detail: "h 的单位是特征空间的距离。某一列数值大一个数量级，邻域只由那一列决定。" },
      { title: "把 estimate_bandwidth 的结果当成最优", detail: "它只是起点。用一组带宽看组数是否稳定，再决定。" },
    ],
    knobs: [
      { name: "bandwidth", hint: "核半径。稳定的组数通常只出现在一段带宽区间里。" },
      { name: "bin_seeding", hint: "先把点放进格子再漂移，快一些，峰的位置略粗糙。" },
    ],
    python: [
      {
        filename: "mean_shift.py",
        caption: "两团高斯，带宽用分位数估计。打印的组数应接近 2；若变成几十，说明带宽太小。",
        requires: "scikit-learn",
        code: code(`
          import numpy as np
          from sklearn.cluster import MeanShift, estimate_bandwidth

          rng = np.random.default_rng(0)
          X = np.vstack([
              rng.normal(loc=0.0, scale=0.25, size=(80, 2)),
              rng.normal(loc=5.0, scale=0.25, size=(80, 2)),
          ])
          bw = estimate_bandwidth(X, quantile=0.3, random_state=0)
          labels = MeanShift(bandwidth=bw, bin_seeding=True).fit_predict(X)
          print("bandwidth", round(float(bw), 3), "clusters", len(set(labels)))
        `),
      },
    ],
    related: ["kde", "dbscan", "kmeans"],
    sources: ["Comaniciu 与 Meer, Mean shift: a robust approach toward feature space analysis, IEEE PAMI, 2002。"],
  },
  {
    id: "optics",
    name: "OPTICS",
    nameEn: "OPTICS",
    summary: "按可达距离把点排成一列，用这列的起伏同时看到不同密度尺度上的组。",
    family: "聚类",
    tasks: ["clustering"],
    libraries: ["scikit-learn"],
    aliases: ["OPTICS", "排序点"],
    principle: [
      {
        title: "DBSCAN 只有一个 eps",
        paragraphs: [
          "DBSCAN 用一个全局半径。稠密的一团和稀疏的一团若都是真的组，没有任何一个 eps 能同时做对。OPTICS 不先切组。它从一个点出发，按「可达距离」从小到大处理其余点。可达距离大致是：要么是核心距离（成为核心点所需的半径），要么是到前一个点的距离，取较大者。",
          "把可达距离按处理顺序画出来，就是可达图。山谷对应一组：谷底的点彼此可达、密度高，两侧的上坡是离开这组。不同深度的谷可以嵌套，所以一张图里能看到粗组和细组。",
        ],
      },
      {
        title: "从排序里提取组",
        paragraphs: [
          "真正的划分要再选一个提取规则。sklearn 可以用 xi 比较可达距离的陡降，或用一个 dbscan 式的 cluster_method 在给定 eps 上切割。xi 不需要单一的全局密度，但陡峭程度的阈值仍是参数。提取出来的标签不是唯一的「正确聚类」，换阈值会换层次。",
          "和 DBSCAN 一样，高维欧氏距离会变平。OPTICS 缓解的是密度尺度不统一，不缓解维数灾难。",
        ],
      },
      {
        title: "什么时候用它而不是 HDBSCAN",
        paragraphs: [
          "两者都想要层次化的密度聚类。OPTICS 的产物首先是排序和可达图，适合你要看着图选尺度的探索。HDBSCAN 把层次做成一棵树，并用稳定性自动抽出一组簇，少一次手工看图。数据量更大、希望默认抽出簇时，优先 HDBSCAN；需要解释「这个尺度上还有一个谷」时，看 OPTICS 的可达图。",
        ],
      },
    ],
    pros: ["一张排序同时呈现多个密度尺度。", "不必承诺单一 eps。", "可达图本身可以给人看，不只是一串标签。"],
    cons: ["最后仍要一个提取规则才能变成标签。", "计算近邻，大数据上不便宜。", "高维距离失效的问题和 DBSCAN 一样。"],
    pitfalls: [
      { title: "不画可达图，只看默认标签", detail: "默认提取可能把你关心的粗组切碎。先看可达距离的起伏，再定 xi 或 eps。" },
      { title: "min_samples 设得比局部密度还大", detail: "核心距离全体变大，山谷被填平，图上看不到组。" },
    ],
    knobs: [
      { name: "min_samples", hint: "成为核心点所需的近邻数，决定核心距离的尺度。" },
      { name: "xi", hint: "可达图上多陡才算一组的边界。越小，切得越细。" },
    ],
    python: [
      {
        filename: "optics.py",
        caption: "一密一疏的两团。OPTICS 的标签里 -1 仍是噪声。可达距离的排列存在 ordering_。",
        requires: "scikit-learn",
        code: code(`
          import numpy as np
          from sklearn.cluster import OPTICS

          rng = np.random.default_rng(0)
          dense = rng.normal(loc=0.0, scale=0.2, size=(80, 2))
          loose = rng.normal(loc=5.0, scale=0.2, size=(80, 2))
          X = np.vstack([dense, loose])
          model = OPTICS(min_samples=8, xi=0.15, min_cluster_size=15)
          labels = model.fit_predict(X)
          n_clusters = len(set(labels) - {-1})
          print("clusters", n_clusters, "noise", int(np.sum(labels == -1)))
        `),
      },
    ],
    related: ["dbscan", "hdbscan", "mean-shift"],
    sources: ["Ankerst、Breunig、Kriegel、Sander, OPTICS: ordering points to identify the clustering structure, SIGMOD, 1999。"],
  },
  {
    id: "affinity-propagation",
    name: "亲和传播",
    nameEn: "Affinity Propagation",
    summary: "点与点传递「谁适合当范例」的消息，直到一组范例和它们的追随者稳定下来。",
    family: "聚类",
    tasks: ["clustering"],
    libraries: ["scikit-learn"],
    aliases: ["AP", "亲和传播", "Affinity Propagation"],
    principle: [
      {
        title: "范例不是均值",
        paragraphs: [
          "每个组由一个真实的样本代表，叫做范例（exemplar），而不是组内坐标的平均。这在「代表必须是一个真实的人、一张真实的图」时有用，均值可能落在没有任何样本的地方。输入是相似度矩阵，通常是负的欧氏距离，越大越相似。",
          "算法在两类消息之间迭代。责任度 r(i, k) 是点 i 认为 k 适合做自己范例的程度，要和 i 对其他候选的态度比较。可用度 a(i, k) 是 k 认为自己该被 i 选中的程度，来自其他点对 k 的支持。两边用阻尼系数做指数滑动，否则消息会振荡。",
        ],
        formula: {
          tex: String.raw`r(i,k)\leftarrow s(i,k)-\max_{k'\neq k}\big(a(i,k')+s(i,k')\big)`,
          caption: "s(i,k) 是相似度。对角元 s(k,k) 是偏好，越大越容易变成范例。",
        },
      },
      {
        title: "偏好决定组数",
        paragraphs: [
          "没有单独的 k。每个点的自评 s(k,k) 越高，范例越多。sklearn 默认用相似度的中位数当偏好，这是一个中等组数的起点，不是数据里的真实组数。把偏好调低，范例变少、组变大。",
          "相似度矩阵是 O(n²)。几百个点很合适，几千个点就要考虑只保留近邻相似度或改用别的算法。阻尼 damping 接近 1 更稳但更慢；太小会振荡到最大迭代次数仍不收敛。",
        ],
      },
      {
        title: "不收敛时不要读标签",
        paragraphs: [
          "收敛指范例集合在若干次迭代里不再变。没收敛的标签是消息还在打架的快照。增大 damping、增加 max_iter，或把偏好设得更均匀再试。不同的相似度（余弦、负距离）会改变谁当范例，必须和缩放一起决定。",
        ],
      },
    ],
    pros: ["代表是真实样本，可以直接拿去给人看。", "组数由偏好决定，不必预先给定 k。", "相似度可以是非欧氏的，只要你能定义 s。"],
    cons: ["O(n²) 内存和消息传递。", "偏好和阻尼都敏感，可能振荡。", "对相似度的尺度没有不变性。"],
    pitfalls: [
      { title: "不看收敛标志", detail: "sklearn 的 fit 之后检查 n_iter_ 是否顶到上限。未收敛的簇中心不要写进报告。" },
      { title: "特征不缩放就用负欧氏距离", detail: "和 k-means 一样，大量纲的列主宰相似度，范例只代表那一列。" },
    ],
    knobs: [
      { name: "preference", hint: "越大范例越多。默认是相似度中位数。不确定时在中位数上下取几档。" },
      { name: "damping", hint: "0.5 到 0.99。振荡就加大，靠近 1。" },
    ],
    python: [
      {
        filename: "affinity_propagation.py",
        caption: "两团点。偏好用默认中位数。打印范例个数；若迭代顶满，先加大 damping 再解释。",
        requires: "scikit-learn",
        code: code(`
          import numpy as np
          from sklearn.cluster import AffinityPropagation

          rng = np.random.default_rng(0)
          X = np.vstack([
              rng.normal(size=(25, 2)),
              rng.normal(loc=4.0, size=(25, 2)),
          ])
          # 偏好低于相似度中位数时范例更少。默认中位数往往切得偏细。
          model = AffinityPropagation(damping=0.9, preference=-50, random_state=0)
          labels = model.fit_predict(X)
          print("exemplars", len(model.cluster_centers_indices_), "iters", model.n_iter_)
          print("labels", len(set(labels)))
        `),
      },
    ],
    related: ["kmeans", "mean-shift", "spectral"],
    sources: ["Frey 与 Dueck, Clustering by passing messages between data points, Science, 2007。"],
  },
  {
    id: "birch",
    name: "BIRCH",
    nameEn: "BIRCH",
    summary: "用聚类特征树把数据压缩成子簇摘要，再在摘要上做一次普通聚类，适合一次扫过的大数据。",
    family: "聚类",
    tasks: ["clustering"],
    libraries: ["scikit-learn"],
    aliases: ["BIRCH", "聚类特征"],
    principle: [
      {
        title: "聚类特征是足够的摘要",
        paragraphs: [
          "一个子集若只用均值来代表，会丢掉大小和散布。BIRCH 的聚类特征 CF 记下点数、线性和、平方和。合并两个子集时，CF 可以相加，不必回到原始点。由 CF 能算出均值和方差。这是它能单遍扫描的原因。",
          "CF 树类似 B+ 树。每个叶存放若干子簇的 CF，内部节点存放子节点 CF 的汇总。新点从根走到最近的叶，若放进最近子簇后半径仍小于阈值就吸收，否则新建子簇；叶满了就分裂。阈值 threshold 决定子簇有多紧，从而决定压缩有多狠。",
        ],
      },
      {
        title: "树是压缩，不是最终分组",
        paragraphs: [
          "叶上的子簇通常远多于你想要的组数。sklearn 默认再对子簇中心跑一次凝聚聚类，得到 n_clusters 组。也可以把子簇中心交给别的算法。所以 BIRCH 的组数仍然是后一步决定的；threshold 决定的是摘要的分辨率。",
          "它偏爱球形子簇，因为用半径阈值吸收点。细长的流形会被切成一串小球，后一步聚类未必能把它们接回去。异常点会占用自己的子簇，必要时靠 branching_factor 和阈值限制树的大小。",
        ],
      },
      {
        title: "和全量层次聚类怎么选",
        paragraphs: [
          "数据放得进内存、又要精确的链接，用凝聚聚类。数据很大、可以接受先压缩成子簇，用 BIRCH。阈值设得太小，子簇数接近样本数，压缩没有发生，内存优势消失。阈值设得太大，不同的组在第一遍就被并进同一个 CF，后面无法拆开。",
        ],
      },
    ],
    pros: ["单遍或少数几遍扫描，内存由树的大小而不是样本数决定。", "CF 可加，合并不需要原始点。", "后一步可以接你熟悉的聚类算法。"],
    cons: ["子簇假设接近球形。", "阈值一旦把两组并错，无法撤销。", "最终仍要指定组数或再选一个算法。"],
    pitfalls: [
      { title: "不缩放就设 threshold", detail: "阈值是半径，单位和特征尺度绑在一起。先标准化，否则阈值无法迁移到另一份数据。" },
      { title: "把子簇个数当成最终组数", detail: "叶节点很多是正常的。报告的组来自第二步，不是 CF 的个数。" },
    ],
    knobs: [
      { name: "threshold", hint: "子簇半径上限。越小叶越多、越接近原始数据。" },
      { name: "n_clusters", hint: "对子簇中心再聚类的组数。设为 None 则只做压缩。" },
    ],
    python: [
      {
        filename: "birch.py",
        caption: "三团高斯。threshold 用标准化后的尺度。n_clusters 是第二步的组数。",
        requires: "scikit-learn",
        code: code(`
          import numpy as np
          from sklearn.cluster import Birch
          from sklearn.preprocessing import StandardScaler

          rng = np.random.default_rng(0)
          centers = np.array([[0.0, 0.0], [3.0, 0.2], [0.4, 2.5]])
          X = np.vstack([c + rng.normal(scale=0.25, size=(80, 2)) for c in centers])
          Xs = StandardScaler().fit_transform(X)
          labels = Birch(n_clusters=3, threshold=0.5).fit_predict(Xs)
          print("size", np.bincount(labels).tolist())
        `),
      },
    ],
    related: ["hierarchical", "kmeans", "hdbscan"],
    sources: ["Zhang、Ramakrishnan、Livny, BIRCH: an efficient data clustering method for large databases, SIGMOD, 1996。"],
  },
  {
    id: "hdbscan",
    name: "HDBSCAN",
    nameEn: "HDBSCAN",
    summary: "把密度层次做成一棵树，用簇的稳定性抽出一组簇，并允许不同簇有不同的密度。",
    family: "聚类",
    tasks: ["clustering"],
    libraries: ["scikit-learn"],
    aliases: ["HDBSCAN"],
    principle: [
      {
        title: "从互达距离到层次",
        paragraphs: [
          "先看每个点的核心距离：它到第 min_samples 个近邻有多远。两点的互达距离取「直接距离」和双方核心距离的较大者。稀疏区域里核心距离大，互达距离被抬高，于是稀疏点不会因为一条偶然的近边就和稠密簇粘在一起。",
          "对互达距离做单链接层次聚类，得到一棵树。若直接在某一高度切开，又退回单一密度阈值。HDBSCAN 改为看每个候选簇在树里能存活的高度区间，用稳定性（区间长度对密度的积分）决定哪些分支应被抽出来作为簇，其余点标成噪声。",
        ],
      },
      {
        title: "稳定性而不是一个 eps",
        paragraphs: [
          "一个簇若只在极窄的距离范围内存在，稳定性低，会被并进父簇或丢掉。一个簇若从很密一直持续到明显变疏，稳定性高，被保留。因此密簇和疏簇可以同时出现，只要它们各自在层次里站得住。",
          "min_cluster_size 是簇至少要有多少点。它比 DBSCAN 的 eps 好设：它是人数，不是距离。太小会抽出许多噪声小团；太大则只留下最粗的结构。",
        ],
      },
      {
        title: "和 OPTICS 的分工",
        paragraphs: [
          "OPTICS 把选择尺度留给看图的人。HDBSCAN 用稳定性自动选，并给出每个点属于该簇的软强度（概率）。sklearn 1.3 及以后自带 HDBSCAN。更早的环境用独立的 hdbscan 包，接口相近但参数名要核对。高维距离仍然是限制，通常先做 PCA 或 UMAP 到中等维数，再聚类；直接在二维 UMAP 上聚类会把可视化的扭曲当成密度。",
        ],
      },
    ],
    pros: ["不同密度的簇可以共存，不必共享一个 eps。", "自动抽出簇，并给出噪声点。", "min_cluster_size 用人数作单位，比半径直观。"],
    cons: ["层次和稳定性规则比 k-means 难向非专业读者讲清。", "近邻图仍然怕高维。", "簇的形状依赖互达距离，不是任意你心中的分组。"],
    pitfalls: [
      { title: "在 t-SNE 或 UMAP 的二维图上跑 HDBSCAN 当结论", detail: "二维嵌入的密度不是原空间的密度。若要可视化，嵌入和聚类应分开验证。" },
      { title: "把所有 -1 都当成测量错误", detail: "噪声是模型的输出。比例很高时，说明 min_cluster_size 太大或数据没有稳定的密度峰。" },
    ],
    knobs: [
      { name: "min_cluster_size", hint: "簇的最小人数。决定层次里多细的分支可以独立成簇。" },
      { name: "min_samples", hint: "核心距离用的近邻数，影响互达距离对噪声的保守程度。" },
    ],
    python: [
      {
        filename: "hdbscan_demo.py",
        caption: "sklearn 1.3 及以上内置 HDBSCAN。一密一疏两团加少量均匀噪声，-1 为噪声。",
        requires: "scikit-learn",
        code: code(`
          import numpy as np
          from sklearn.cluster import HDBSCAN

          rng = np.random.default_rng(0)
          dense = rng.normal(scale=0.2, size=(50, 2))
          loose = rng.normal(loc=(3.0, 0.5), scale=0.45, size=(50, 2))
          noise = rng.uniform(-2, 5, size=(15, 2))
          X = np.vstack([dense, loose, noise])
          labels = HDBSCAN(min_cluster_size=8, min_samples=3).fit_predict(X)
          print("clusters", len(set(labels) - {-1}), "noise", int(np.sum(labels == -1)))
        `),
      },
    ],
    related: ["optics", "dbscan", "birch"],
    sources: ["Campello、Moulavi、Sander, Density-based clustering based on hierarchical density estimates, PAKDD, 2013。"],
  },
  {
    id: "fuzzy-c-means",
    name: "模糊 C 均值",
    nameEn: "Fuzzy C-Means",
    summary: "每个点以隶属度同时属于多个组，组中心是隶属度加权后的均值。",
    family: "聚类",
    tasks: ["clustering"],
    libraries: ["NumPy"],
    aliases: ["FCM", "模糊聚类", "fuzzy c-means"],
    principle: [
      {
        title: "硬分配是隶属度的极端",
        paragraphs: [
          "k-means 强迫每个点属于唯一的组。模糊 C 均值让隶属度 u_ik 在 0 和 1 之间，且每个点对所有组的隶属度之和为 1。目标仍是到中心的加权平方距离，权重是隶属度的 m 次方。m 越接近 1，分配越硬；m 越大，隶属度越糊，中心越靠近全局均值。常用 m = 2。",
          "更新和 k-means 一样交替。固定隶属度，中心是隶属度加权均值。固定中心，隶属度由到各中心距离的幂决定：离得越近，隶属度越高。距离出现零时要单独处理，避免除零。",
        ],
        formula: {
          tex: String.raw`J=\sum_i\sum_k u_{ik}^{m}\|x_i-c_k\|^2,\quad \sum_k u_{ik}=1`,
          caption: "m > 1。m = 1 时最优隶属度退化为硬分配。",
        },
      },
      {
        title: "它和 GMM 的软分配不是一回事",
        paragraphs: [
          "高斯混合的责任度是后验概率，来自协方差和混合权重，有生成解释。模糊隶属度来自距离的归一化，没有噪声模型和似然。协方差不同的椭球、密度差很多的组，FCM 和 k-means 一样处理不好，因为它仍然用各向同性的距离。",
          "sklearn 不带 FCM。下面用 NumPy 写迭代，便于看清两步。若要现成工程接口，可用 scikit-fuzzy，安装是 pip install scikit-fuzzy。",
        ],
      },
      {
        title: "什么时候软标签有用",
        paragraphs: [
          "边界上的点本来就不该被写成非此即彼，例如过渡地带的客户、重叠的话题。把隶属度当特征交给下游，有时比硬标签稳。但隶属度不是校准过的概率，不要直接乘上金额当期望。组数 c 仍然要指定，模糊化并不自动选择 c。",
        ],
      },
    ],
    pros: ["边界点可以同时属于两组，信息比硬标签多。", "算法就是加权的 k-means，容易实现和调试。", "m 一个参数控制软硬。"],
    cons: ["没有概率模型，隶属度不能当后验。", "仍假设球形、用欧氏距离。", "c 要预先给定，目标非凸。"],
    pitfalls: [
      { title: "把隶属度写成概率并设置 0.5 阈值", detail: "两组时 0.5 只是距离的中垂面。多组时最大隶属度可以低于 0.5，仍然是最近的中心。" },
      { title: "m 取得很大还解释中心", detail: "m 很大时所有中心挤向全局均值，隶属度趋平，中心不再代表组。" },
    ],
    knobs: [
      { name: "c", hint: "组数。和 k-means 一样要试，软化本身不选择 c。" },
      { name: "m", hint: "模糊指数，通常 2。越接近 1 越像 k-means。" },
    ],
    python: [
      {
        filename: "fuzzy_c_means.py",
        caption: "纯 NumPy 的交替更新。隶属度每行和为 1。scikit-fuzzy 提供同样的算法和更多初始化。",
        requires: "NumPy",
        code: code(`
          import numpy as np

          rng = np.random.default_rng(0)
          X = np.vstack([
              rng.normal(loc=0.0, scale=0.3, size=(40, 2)),
              rng.normal(loc=3.0, scale=0.3, size=(40, 2)),
          ])
          n, c, m = len(X), 2, 2.0
          U = rng.random((n, c))
          U /= U.sum(axis=1, keepdims=True)
          for _ in range(25):
              um = U ** m
              centers = (um.T @ X) / um.sum(axis=0)[:, None]
              dist = np.linalg.norm(X[:, None, :] - centers[None, :, :], axis=2)
              dist = np.maximum(dist, 1e-8)
              inv = dist ** (-2.0 / (m - 1.0))
              U = inv / inv.sum(axis=1, keepdims=True)
          print(np.round(centers, 3))
          print(np.round(U[:2], 3))
        `),
      },
    ],
    related: ["kmeans", "gmm", "som"],
    sources: ["Bezdek、Ehrlich、Full, FCM: the fuzzy c-means clustering algorithm, Computers & Geosciences, 1984。"],
  },
  {
    id: "som",
    name: "自组织映射",
    nameEn: "Self-Organizing Map",
    summary: "用一张低维网格上的原型拟合数据，并让网格上相邻的原型表示相近的样本。",
    family: "表示学习",
    tasks: ["dimensionality", "clustering"],
    libraries: ["NumPy"],
    aliases: ["SOM", "Kohonen", "自组织映射", "自组织特征图"],
    principle: [
      {
        title: "网格上的原型",
        paragraphs: [
          "SOM 准备一组排在二维网格上的原型向量。每个样本找到与之最近的原型，即最佳匹配单元，然后不仅更新这个原型，还更新网格上它的邻居。于是网格坐标相近的原型被拉向相似的数据，地图保持拓扑：数据里相近的区域尽量落在网格的相邻格子上。",
          "这不是 PCA。没有方差最大的目标，也没有重构误差的全局最优。它是竞争学习加上邻域平滑。网格的宽和高是地图的分辨率，不是数据的内在维数证明。",
        ],
      },
      {
        title: "学习率和邻域要退火",
        paragraphs: [
          "开始时邻域半径大、学习率高，地图先铺开整体结构。之后半径缩小到只剩最佳单元附近，学习率下降，原型做细调。若半径一直很大，所有原型被拉向同一个均值，地图没有分化。若一开始半径就是零，算法退化成在线 k-means，网格的相邻关系没有被用到。",
          "量化误差是样本到最佳原型的平均距离，衡量拟合。拓扑误差是最佳单元和次佳单元在网格上是否相邻，衡量地图有没有打结。两个都要看：拟合好但拓扑差，说明网格被折叠了。",
        ],
      },
      {
        title: "怎么读这张地图",
        paragraphs: [
          "每个格子是一个原型，不是一个样本。U 矩阵用相邻原型的距离给格子着色，亮的边界常常对应数据里的空隙。把标签投影到最佳单元上，可以看类别在地图上是否分开。格子上的样本数差很多是正常的，空格子表示没有数据落到那一块原型附近。不要把网格的横纵坐标当成两个主成分。",
        ],
      },
    ],
    pros: ["二维地图便于浏览高维数据的拓扑。", "原型是真实的向量，可以还原成「典型样本」。", "邻域约束比独立的 k-means 中心更平滑。"],
    cons: ["没有全局损失保证，结果依赖退火日程。", "网格大小要人定，空格子和折叠都常见。", "不给出概率或密度。"],
    pitfalls: [
      { title: "不退火，半径保持常数", detail: "要么地图不分化，要么退化为没有拓扑的竞争学习。半径和学习率应随迭代下降。" },
      { title: "把网格坐标当二维嵌入的欧氏距离", detail: "相邻格子近，对角格子未必按欧氏意义可加。看的是邻接，不是坐标数值。" },
    ],
    knobs: [
      { name: "网格边长", hint: "格子多则原型细、也更容易折叠和空置。先用小网格看大结构。" },
      { name: "初始半径与学习率", hint: "半径从大约半个网格降到 1，学习率从 0.1 量级降到接近 0。" },
    ],
    python: [
      {
        filename: "som.py",
        caption: "4×4 网格、二维数据，便于看原型是否铺开。高维数据把输入维数换成特征数即可，更新式不变。",
        requires: "NumPy",
        code: code(`
          import numpy as np

          rng = np.random.default_rng(0)
          X = np.vstack([
              rng.normal(loc=(0, 0), scale=0.3, size=(40, 2)),
              rng.normal(loc=(2, 2), scale=0.3, size=(40, 2)),
          ])
          side = 4
          grid = np.stack(np.meshgrid(np.arange(side), np.arange(side), indexing="ij"), axis=-1).reshape(-1, 2)
          proto = rng.normal(scale=0.1, size=(side * side, 2))
          for t in range(200):
              x = X[rng.integers(0, len(X))]
              bmu = np.argmin(np.linalg.norm(proto - x, axis=1))
              radius = 2.0 * np.exp(-t / 80.0) + 1e-6
              lr = 0.2 * np.exp(-t / 80.0)
              dist = np.linalg.norm(grid - grid[bmu], axis=1)
              infl = np.exp(-(dist ** 2) / (2 * radius ** 2))
              proto += (lr * infl)[:, None] * (x - proto)
          print(np.round(proto[:4], 3))
        `),
      },
    ],
    related: ["kmeans", "pca", "tsne"],
    sources: ["Kohonen, The self-organizing map, Proceedings of the IEEE, 1990。"],
  },
];
