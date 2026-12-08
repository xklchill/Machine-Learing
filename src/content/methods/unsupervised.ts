import type { Method } from "../types";
import { code } from "../text";

export const unsupervisedMethods: Method[] = [
  {
    id: "kmeans",
    name: "k-means",
    nameEn: "k-Means",
    summary: "把样本分到 k 个组，使每个点到自己组均值的平方距离之和最小。",
    family: "聚类",
    tasks: ["clustering"],
    libraries: ["scikit-learn"],
    aliases: ["k均值", "k-means", "劳埃德算法"],
    principle: [
      {
        title: "目标是组内平方和",
        paragraphs: [
          "每组用一个中心 μ_c 代表，中心就是组内样本的均值。样本只能属于一组。目标函数对「谁属于哪组」是离散的，对中心是连续的，两边一起看非凸，所以只有局部最小。",
          "它隐含的组是球形、大小相近、密度靠均值就能代表的。椭球、环、密度差很多的组，平方欧氏距离会把它们切错。特征尺度不一致时，数值大的维主导距离，标准化是模型的一部分。",
        ],
        formula: {
          tex: String.raw`J(c,\mu)=\sum_{i=1}^{n}\|x_i-\mu_{c_i}\|^2`,
          caption: "c_i 是样本 i 的组别。固定中心时，最优分配是把点分给最近的中心。",
        },
      },
      {
        title: "劳埃德迭代",
        paragraphs: [
          "两步交替，每步都不会让 J 变大：先按当前中心重分配，再把中心换成新成员的均值。到分配不再变化或 J 的下降可以忽略为止。这不能保证全局最优。k-means++ 让初始中心彼此远离，减少特别差的起点，sklearn 默认用它，并多次重启取 J 最小的一次。",
          "空组会在实现里被重新摆放。你应检查每组人数，而不是只看一个总分数。",
        ],
        steps: [
          "用 k-means++ 放置 k 个初始中心。",
          "把每个点分给最近的中心。",
          "把中心更新为组内均值。",
          "重复分配和更新，直到分组稳定。多次重启，保留 J 最小的结果。",
        ],
      },
      {
        title: "k 怎么定",
        paragraphs: [
          "肘部法看 J 随 k 的下降，曲线常常没有清晰的肘。轮廓系数衡量点与自己组的距离相对于最近其他组的距离，对明显分离的球形组有用，对密度不均的数据会误导。业务上能命名的组，比分数最高的 k 重要。",
          "k-means 不产生「噪声点」。每个点都会被分进去。离群点会把中心拉偏，必要时先过滤，或改用高斯混合、DBSCAN。",
        ],
      },
    ],
    pros: [
      "实现和解释都简单：中心是组的平均原型。",
      "样本多、组近似球形时很快，小批量版本可以流式更新。",
      "多次重启后，结果通常足够稳定，便于作为聚类基线。",
    ],
    cons: [
      "必须预先指定 k，且只适合凸的、尺度相近的组。",
      "对离群点和特征尺度敏感。",
      "目标非凸，不同初始化会得到不同分组。",
    ],
    pitfalls: [
      {
        title: "不标准化",
        detail: "某一列的方差大一个数量级，分组就几乎只按那一列进行。",
      },
      {
        title: "用它切两个月牙或两个环",
        detail: "中心均值代表不了环。这种形状用谱聚类或 DBSCAN。",
      },
      {
        title: "在 t-SNE 的二维结果上跑 k-means 当作真实分组",
        detail: "t-SNE 的距离已经被扭曲。聚类应在你相信的距离所在的空间里做。",
      },
    ],
    knobs: [
      { name: "n_clusters", hint: "组数。用轮廓系数作参考，用可解释性作决定。" },
      { name: "n_init", hint: "重启次数。sklearn 的 \"auto\" 对劳埃德算法会重启多次。" },
      { name: "特征缩放", hint: "StandardScaler。不要用会受离群点支配的缩放，除非先处理离群点。" },
    ],
    python: [
      {
        filename: "kmeans.py",
        caption: "三团高斯。轮廓系数只说明这组超参在欧氏距离下分离得如何。",
        requires: "scikit-learn",
        code: code(`
          import numpy as np
          from sklearn.cluster import KMeans
          from sklearn.metrics import silhouette_score
          from sklearn.preprocessing import StandardScaler

          rng = np.random.default_rng(0)
          centers = np.array([[0.0, 0.0], [3.0, 0.2], [0.5, 2.8]])
          X = np.vstack([c + rng.normal(scale=0.35, size=(80, 2)) for c in centers])
          Xs = StandardScaler().fit_transform(X)

          model = KMeans(n_clusters=3, n_init=10, random_state=0)
          labels = model.fit_predict(Xs)
          print("inertia", round(float(model.inertia_), 2))
          print("silhouette", round(float(silhouette_score(Xs, labels)), 3))
          print("size", np.bincount(labels).tolist())
        `),
      },
    ],
    related: ["gmm", "hierarchical", "dbscan"],
    sources: ["Lloyd, Least squares quantization in PCM, IEEE Trans. IT, 1982（工作完成于 1957）。k-means++：Arthur 与 Vassilvitskii, 2007。"],
  },
  {
    id: "hierarchical",
    name: "层次聚类",
    nameEn: "Hierarchical Clustering",
    summary: "自底向上把最近的组合并，得到一棵树状图，再按高度切成若干组。",
    family: "聚类",
    tasks: ["clustering"],
    libraries: ["scikit-learn"],
    aliases: ["层次聚类", "凝聚聚类", "agglomerative", "树状图"],
    principle: [
      {
        title: "合并的是组，不只是点",
        paragraphs: [
          "开始时每个点自成一组。每一步把「最近」的两组合并，直到只剩一组。整个过程是一棵二叉树，叶是样本，内部节点的高度是合并时的距离。在某一高度水平切开，就得到一个划分；切得越低，组越多、越细。",
          "k 不必事先给定，但切开时仍然要选高度或组数。树状图的价值是让这个选择看得见：某一段高度里没有合并，说明那里有一个相对稳定的划分。",
        ],
      },
      {
        title: "链接方式决定「近」",
        paragraphs: [
          "单链接用两组之间最近点的距离，能发现细长的形状，也会把噪声串成一条链（链式效应）。全链接用最远点，偏向紧凑的组，对离群点敏感。平均链接取所有成对距离的平均。Ward 不用任意距离，而选择使组内平方和增加最少的合并，目标与 k-means 接近，要求欧氏距离，组偏向球形。",
          "Ward 是表格数据上最常用的默认。若你故意要非球形的流形，单链接或谱聚类更合适，同时要处理噪声。",
        ],
      },
      {
        title: "代价",
        paragraphs: [
          "朴素实现要维护所有组对的距离，时间和内存是 O(n²)。几万个点还可以，再大就应抽样、或改用 k-means / 小批量方法。特征同样要标准化，否则高度没有统一单位。",
          "层次聚类不重新分配早期的成员。一次错误合并会一直留在树上。它没有 k-means 那种「之后还可以改所属」的步骤。",
        ],
      },
    ],
    pros: [
      "树状图保留了多尺度结构，不必只承诺一个 k。",
      "链接方式可选，单链接能处理某些 k-means 做不了的形状。",
      "Ward 与组内平方和的关系清楚，便于和 k-means 对照。",
    ],
    cons: [
      "O(n²) 内存，大数据不适用。",
      "合并不可撤销。",
      "切树仍然是一个需要验证的决定。",
    ],
    pitfalls: [
      {
        title: "用 Ward 配非欧氏距离",
        detail: "Ward 的「方差增量」推导依赖欧氏空间。余弦距离应配平均链接或先把向量归一化再欧氏。",
      },
      {
        title: "在树状图上按自己的期望数组合并",
        detail: "高度代表的是距离。把差很远的两支只因为「希望有两大类」并在一起，组内并没有紧致性。",
      },
    ],
    knobs: [
      { name: "linkage", hint: "Ward 适合球形；单链接适合细长但怕噪声。" },
      { name: "n_clusters 或距离阈值", hint: "二选一。阈值看树状图的空隙。" },
      { name: "metric", hint: "与链接匹配。标准化后再计算。" },
    ],
    python: [
      {
        filename: "hierarchical.py",
        caption: "Ward 合并。linkage 矩阵的前几行是最早的合并，第三列是距离。画树状图需要 matplotlib，这里只打印矩阵。",
        requires: "scikit-learn",
        code: code(`
          import numpy as np
          from scipy.cluster.hierarchy import linkage
          from sklearn.cluster import AgglomerativeClustering
          from sklearn.preprocessing import StandardScaler

          rng = np.random.default_rng(0)
          centers = np.array([[0.0, 0.0], [2.5, 0.1], [0.4, 2.2]])
          X = np.vstack([c + rng.normal(scale=0.3, size=(40, 2)) for c in centers])
          Xs = StandardScaler().fit_transform(X)

          Z = linkage(Xs, method="ward")
          labels = AgglomerativeClustering(n_clusters=3, linkage="ward").fit_predict(Xs)
          print("first merges", np.round(Z[:3], 3))
          print("size", np.bincount(labels).tolist())
        `),
      },
    ],
    related: ["kmeans", "spectral", "dbscan"],
    sources: ["Ward, Hierarchical grouping to optimize an objective function, JASA, 1963。"],
  },
  {
    id: "spectral",
    name: "谱聚类",
    nameEn: "Spectral Clustering",
    summary: "先把样本做成相似图，再用图拉普拉斯的特征向量当坐标，在这个坐标里做 k-means。",
    family: "聚类",
    tasks: ["clustering"],
    libraries: ["scikit-learn"],
    aliases: ["谱聚类", "spectral clustering", "归一化割"],
    principle: [
      {
        title: "分组是图的割",
        paragraphs: [
          "用样本做顶点，相似的点之间连边，权重是相似度（常是 RBF：距离近则权重大）。一个好的划分应让组与组之间的边权小、组内的边权大。归一化割同时考虑切掉的权重和组的体积，避免切出一个孤立点就算「切得很干净」。",
          "这个组合问题很难。放松到实数解之后，最优方向正好是图拉普拉斯较小特征值对应的特征向量。于是算法变成：算拉普拉斯，取前 k 个特征向量当成每个点的新坐标，再在这个 k 维空间里做普通 k-means。",
        ],
        formula: {
          tex: String.raw`L_{\mathrm{sym}}=I-D^{-1/2}AD^{-1/2}`,
          caption: "A 是相似度矩阵，D 是度的对角矩阵。sklearn 默认使用归一化拉普拉斯。",
        },
      },
      {
        title: "它为什么能分开两个环",
        paragraphs: [
          "环上的点与环心距离并不近，k-means 的中心没有地方可放。相似图只连接局部邻居，同一只环沿边是连通的，两只环之间几乎没有边。拉普拉斯的特征向量会给两只环不同的坐标，k-means 在这些坐标上就能分开。",
          "代价是相似度的尺度。RBF 的 γ 或近邻个数决定了图是不是「该连的连上了、不该连的没连」。尺度太大，图接近完全图，谱嵌入退化；尺度太小，图碎成孤立点。",
        ],
      },
      {
        title: "和 PCA 的差别",
        paragraphs: [
          "PCA 看的是特征协方差的最大方差方向，是线性的。谱聚类看的是你定义的那张图，可以是非线性的邻域。它不负责压缩特征给下游回归用，也不保证嵌入坐标能解释方差。样本数大时，相似度矩阵是 O(n²)，要用近邻稀疏图。",
        ],
      },
    ],
    pros: [
      "能分开非凸的组，只要相似图连通得正确。",
      "和归一化割的关系明确，不是只靠可视化碰运气。",
      "sklearn 一行接口，适合作为 k-means 失败后的对照。",
    ],
    cons: [
      "相似度尺度是关键超参，而且没有目标函数可以直接交叉验证（无标签）。",
      "稠密相似图吃内存。",
      "仍然要指定组数 k。",
    ],
    pitfalls: [
      {
        title: "不缩放就用 RBF 相似图",
        detail: "和核 SVM 同一件事：距离被大量纲的列主导，图是错的，后面的特征向量没有意义。",
      },
      {
        title: "k 设对了但 γ 设错，却怪到谱方法",
        detail: "先用 k 近邻图（每点连固定个数的邻居）往往比在全局 γ 上猜更容易。",
      },
    ],
    knobs: [
      { name: "n_clusters", hint: "嵌入之后 k-means 的组数，也是所取特征向量的个数。" },
      { name: "affinity", hint: "rbf 或 nearest_neighbors。近邻图对尺度更稳。" },
      { name: "gamma 或 n_neighbors", hint: "相似图的局部尺度。可以用一小份数据看图是否连成预期的块。" },
    ],
    python: [
      {
        filename: "spectral.py",
        caption: "两个同心环用 5 近邻图，应分成各 60 点。sklearn 可能警告图不连通：两环互不连接正是要分开的原因。邻居再多，环会被连在一起。",
        requires: "scikit-learn",
        code: code(`
          import numpy as np
          from sklearn.cluster import SpectralClustering
          from sklearn.preprocessing import StandardScaler

          rng = np.random.default_rng(0)
          theta = rng.uniform(0, 2 * np.pi, size=120)
          inner = np.column_stack([np.cos(theta[:60]), np.sin(theta[:60])])
          outer = 2.2 * np.column_stack([np.cos(theta[60:]), np.sin(theta[60:])])
          X = np.vstack([inner, outer]) + rng.normal(scale=0.08, size=(120, 2))
          Xs = StandardScaler().fit_transform(X)

          labels = SpectralClustering(
              n_clusters=2,
              affinity="nearest_neighbors",
              n_neighbors=5,
              random_state=0,
              assign_labels="kmeans",
          ).fit_predict(Xs)
          print("size", np.bincount(labels).tolist())
        `),
      },
    ],
    related: ["kmeans", "hierarchical", "pca"],
    sources: ["Ng、Jordan、Weiss, On spectral clustering: analysis and an algorithm, NIPS, 2002。"],
  },
  {
    id: "dbscan",
    name: "DBSCAN",
    nameEn: "DBSCAN",
    summary: "把密度足够高且连成一片的区域当成一组，把哪里都不密的点标成噪声。",
    family: "聚类",
    tasks: ["clustering"],
    libraries: ["scikit-learn"],
    aliases: ["dbscan", "密度聚类"],
    principle: [
      {
        title: "核心点、边界点、噪声",
        paragraphs: [
          "给定半径 eps 和个数 min_samples。一个点的 eps 邻域里若至少有 min_samples 个点（sklearn 把点自己算进去），它就是核心点。核心点密度可达的核心点属于同一组：中间可以经过一串彼此落在 eps 内的核心点。落在某个核心点邻域里、但自己不是核心的，是边界点，归入该组。其余点是噪声，标签为 -1。",
          "因此组可以是任意形状，只要形状内部密度连得上。组数不需要事先给定。噪声是一等输出，不是被勉强分进最近的中心。",
        ],
        steps: [
          "找出所有核心点。",
          "把密度可达的核心点连成一组。",
          "把相邻的边界点分给对应的组。",
          "剩下的点标成噪声。",
        ],
      },
      {
        title: "eps 从 k 距离图来",
        paragraphs: [
          "对每个点计算它到第 min_samples 个近邻的距离，排序后画出来。曲线突然变陡的位置，表示再远就要把稀疏区域也连进去，eps 取拐点附近。这只是启发式：拐点不明显时，密度聚类本身可能不适合这份数据。",
          "min_samples 控制「多密才算一组」。它越大，核心点越少，噪声越多。维度升高后欧氏邻域变空，eps 很难设，应先降维或换距离。",
        ],
      },
      {
        title: "密度不均时会失败",
        paragraphs: [
          "全局只有一个 eps。稠密的一组和稀疏的一组如果真实上都是组，稀疏的那组会被拆成噪声，或者你把 eps 放大后稠密的几组合并。这不是实现问题，是算法假设。密度变化大时用 OPTICS 或 HDBSCAN（层次化的密度聚类），它们不在这一页展开，但应知道 DBSCAN 的这个边界。",
        ],
      },
    ],
    pros: [
      "不必指定组数，能标噪声，能发现非凸形状。",
      "核心规则可以用邻域讲清楚。",
      "对已经分好的稠密区域，重复运行结果稳定（没有随机初始化）。",
    ],
    cons: [
      "全局 eps 处理不了密度差异大的组。",
      "高维距离失效。",
      "边界点的归属在两组相邻时依赖实现顺序。",
    ],
    pitfalls: [
      {
        title: "不标准化就设 eps",
        detail: "eps 的单位是特征空间的距离。各维尺度不同，这个半径没有意义。",
      },
      {
        title: "把 -1 丢掉而不报告",
        detail: "噪声比例是结果的一部分。若一半的点都是噪声，说明 eps 太小或数据没有密度结构。",
      },
    ],
    knobs: [
      { name: "eps", hint: "邻域半径。用 k 距离曲线的拐点作起点，再看噪声比例。" },
      { name: "min_samples", hint: "含自身。越大越保守。二维可视化数据上 4 或 5 是常见起点。" },
    ],
    python: [
      {
        filename: "dbscan.py",
        caption: "用 k 距离曲线上最陡的一跳当作 eps。这一跳之前环会被切碎，再大则会把噪声并进簇。正式使用仍应把曲线画出来看。",
        requires: "scikit-learn",
        code: code(`
          import numpy as np
          from sklearn.cluster import DBSCAN
          from sklearn.neighbors import NearestNeighbors
          from sklearn.preprocessing import StandardScaler

          rng = np.random.default_rng(0)
          blob = rng.normal(scale=0.25, size=(80, 2))
          theta = rng.uniform(0, 2 * np.pi, size=80)
          ring = np.column_stack([2.5 * np.cos(theta), 2.5 * np.sin(theta)])
          ring += rng.normal(scale=0.08, size=ring.shape)
          noise = rng.uniform(-4, 4, size=(20, 2))
          X = np.vstack([blob, ring, noise])
          Xs = StandardScaler().fit_transform(X)

          k = 5
          dists, _ = NearestNeighbors(n_neighbors=k).fit(Xs).kneighbors(Xs)
          kth = np.sort(dists[:, -1])
          # 在排序后的 k 距离上找最陡的一跳，避开最末端的离群距离
          deltas = np.diff(kth)
          knee = int(np.argmax(deltas[: int(0.95 * len(deltas))]))
          eps = float(kth[knee])
          labels = DBSCAN(eps=eps, min_samples=k).fit_predict(Xs)
          n_clusters = len(set(labels) - {-1})
          print("eps", round(eps, 3), "clusters", n_clusters, "noise", int(np.sum(labels == -1)))
        `),
      },
    ],
    related: ["kmeans", "gmm", "isolation-forest"],
    sources: ["Ester、Kriegel、Sander、Xu, A density-based algorithm for discovering clusters, KDD, 1996。"],
  },
  {
    id: "gmm",
    name: "高斯混合",
    nameEn: "Gaussian Mixture Model",
    summary: "假设数据来自若干高斯成分的加权和，用 EM 估计权重、均值和协方差，并给出软分配。",
    family: "概率模型",
    tasks: ["clustering", "anomaly", "probabilistic"],
    libraries: ["scikit-learn"],
    aliases: ["GMM", "高斯混合", "EM"],
    principle: [
      {
        title: "软分配的生成故事",
        paragraphs: [
          "先按类别权重 π 抽一个成分，再从该成分的高斯里抽 x。观测不到成分编号。边缘分布是若干高斯的加权和，所以一个点可以同时以不同概率属于多个成分。k-means 是它的一个极限：协方差相同且趋向无穷小、分配变成硬的。",
          "协方差的形式决定参数量。full 每成分一个完整矩阵，可以表示倾斜的椭球；diag 只有轴对齐的椭球；spherical 是圆；tied 让所有成分共用一个协方差。维度 p、成分数 K 时，full 的协方差参数是 O(K p²)，小样本上很容易奇异。",
        ],
        formula: {
          tex: String.raw`p(x)=\sum_{k=1}^{K}\pi_k\,\mathcal{N}(x\mid \mu_k,\Sigma_k)`,
          caption: "π_k > 0 且和为 1。聚类时用后验责任度 γ_ik = P(成分 k | x_i) 而不是只看硬标签。",
        },
      },
      {
        title: "EM 在优化什么",
        paragraphs: [
          "直接最大化边缘似然没有闭式，因为对数里套着求和。EM 引入责任度：E 步在当前参数下计算每个点属于每个成分的后验；M 步用责任度当权重，更新 π、均值和协方差，这一步有闭式。每轮边缘似然不下降。它收敛到局部最优，对初始化敏感，所以要多次重启。",
          "不要把「似然不再上升」理解成找到了真实成分。成分数错了或协方差形式错了，局部最优只是错模型里的一个驻点。",
        ],
        steps: [
          "初始化均值、协方差和 π（可用 k-means 的中心）。",
          "E 步：计算责任度 γ_ik。",
          "M 步：用 γ 加权更新 π、μ、Σ。",
          "计算边缘对数似然，重复直到增量很小。",
        ],
      },
      {
        title: "选 K，以及拿它做异常",
        paragraphs: [
          "BIC 在对数似然上惩罚参数个数，比较不同 K 和协方差形式时比肘部法有依据。它仍然假设模型族基本正确。",
          "训练好之后，每个点有边缘对数密度 score_samples。密度低的点是在这个混合下的异常。阈值用正常验证集的分位数。若异常在训练时大量混入，它们会变成自己的成分，密度反而不低。",
        ],
      },
    ],
    pros: [
      "软分配和密度是模型的一部分，不只是一个标签。",
      "椭球成分能表示 k-means 处理不了的倾斜形状。",
      "BIC 可以比较成分数，EM 的单调性也便于调试。",
    ],
    cons: [
      "局部最优，初始化重要。",
      "full 协方差在高维小样本上不稳定。",
      "真实分布不是高斯混合时，密度和异常分数都会偏。",
    ],
    pitfalls: [
      {
        title: "不标准化又用 spherical",
        detail: "圆形成分在各维方差差很多时会用更多成分去拼一个椭球，K 的意义被尺度破坏。",
      },
      {
        title: "协方差奇异却不处理",
        detail: "某一成分只分到沿直线分布的点时，full 协方差不可逆。加一点 reg_covar，或改用 diag。",
      },
    ],
    knobs: [
      { name: "n_components", hint: "成分数。用 BIC 比较，不要只看训练似然。" },
      { name: "covariance_type", hint: "样本少、维度高时用 diag 或 tied。" },
      { name: "reg_covar", hint: "加到协方差对角上的小数，防止奇异。" },
    ],
    python: [
      {
        filename: "gmm.py",
        caption: "比较 K = 1..4 的 BIC，并给出每个点的对数密度。密度最低的点可当作异常候选。",
        requires: "scikit-learn",
        code: code(`
          import numpy as np
          from sklearn.mixture import GaussianMixture
          from sklearn.preprocessing import StandardScaler

          rng = np.random.default_rng(0)
          centers = np.array([[0.0, 0.0], [3.0, 0.5], [1.0, 3.0]])
          X = np.vstack([
              rng.multivariate_normal(c, np.array([[0.4, 0.15], [0.15, 0.25]]), size=70)
              for c in centers
          ])
          Xs = StandardScaler().fit_transform(X)

          best = None
          for k in range(1, 5):
              gmm = GaussianMixture(n_components=k, covariance_type="full", n_init=3, random_state=0)
              gmm.fit(Xs)
              bic = gmm.bic(Xs)
              print("K", k, "BIC", round(float(bic), 1))
              if best is None or bic < best[0]:
                  best = (bic, gmm)
          gmm = best[1]
          resp = gmm.predict_proba(Xs)
          logdens = gmm.score_samples(Xs)
          print("chosen", gmm.n_components, "lowest logdens", round(float(logdens.min()), 2))
          print("max responsibility", round(float(resp.max(axis=1).mean()), 3))
        `),
      },
    ],
    related: ["kmeans", "hmm", "vae"],
    sources: ["Dempster、Laird、Rubin, Maximum likelihood from incomplete data via the EM algorithm, JRSS-B, 1977。"],
  },
  {
    id: "pca",
    name: "主成分分析",
    nameEn: "Principal Component Analysis",
    summary: "找到彼此正交、且能最大程度保留方差（等价地，最小化线性重构误差）的方向。",
    family: "降维",
    tasks: ["dimensionality"],
    libraries: ["scikit-learn"],
    aliases: ["PCA", "主成分"],
    principle: [
      {
        title: "最大方差与最小重构是同一件事",
        paragraphs: [
          "先把数据中心化。第一主成分是单位向量 u，使投影 Xu 的方差最大。接下来的成分同样最大方差，但必须和前面的成分正交。把数据投影到前 k 个成分再映回原空间，得到的线性重构在所有秩为 k 的重构里平方误差最小。",
          "计算上对中心化后的矩阵做奇异值分解，或对协方差矩阵做特征分解。主成分是协方差的特征向量，特征值是该方向的方差。不要形成又大又病态的协方差矩阵时，直接 SVD 更稳。",
        ],
        formula: {
          tex: String.raw`X_c=U\Sigma V^\top,\qquad z_i=x_i^\top v_{1:k}`,
          caption: "V 的列是主成分方向。前 k 个奇异值的平方占比就是解释方差比例。",
        },
      },
      {
        title: "缩放决定谁是「主」",
        paragraphs: [
          "方差的单位是特征单位的平方。某一列用毫米、另一列用米，毫米那列会占满第一主成分。若各列单位不可比，先标准化，这时 PCA 等于对相关矩阵而不是协方差做分解。若单位相同且方差本身有意义（例如同一传感器的不同通道），不要标准化，否则会把噪声通道抬到和信号一样高。",
          "解释方差比例用来选 k：保留 90% 或 95% 是常用门槛，不是定理。监督任务里，方差小的方向仍可能预测 y，要用下游验证集确认降维没有砍掉信号。",
        ],
      },
      {
        title: "载荷、得分，以及它不是聚类",
        paragraphs: [
          "得分是样本在主成分上的坐标，用来画散点。载荷是主成分在原始特征上的权重，用来解释这个方向主要由哪些特征组成。两者都依赖旋转：若两个特征值接近，对应方向在平面里可以转，解释不要过细。",
          "PCA 不做分组。两团点若沿一条长轴分开，第一主成分上会看到分离，那是方差的结果。环形、流形上的结构需要 t-SNE、UMAP 或自编码器，而不是更多的线性成分。",
        ],
      },
    ],
    pros: [
      "有闭式解，可逆（在保留的子空间里），新样本可以同一投影。",
      "能去共线，给回归一个正交的设计。",
      "解释方差是可报告的压缩质量。",
    ],
    cons: [
      "只做线性变换，保持不了弯曲的流形。",
      "对尺度和离群点敏感，一个异常点可以变成第一主成分。",
      "成分是全局方向，不一定对应可命名的因素。",
    ],
    pitfalls: [
      {
        title: "忘记中心化",
        detail: "不减均值时，第一成分会指向均值向量。sklearn 的 PCA 默认中心化。",
      },
      {
        title: "在全部数据上拟合再切分做监督评估",
        detail: "PCA 的方向用到了测试集。应只在训练集上 fit，再 transform 测试集。",
      },
    ],
    knobs: [
      { name: "n_components", hint: "整数是个数；0 到 1 之间的小数表示要保留的方差比例（需 full SVD）。" },
      { name: "是否标准化", hint: "单位不可比就标准化。这是建模决定，不是默认对或错。" },
      { name: "svd_solver", hint: "数据很大时用随机 SVD。要精确的方差比例用 full。" },
    ],
    python: [
      {
        filename: "pca.py",
        caption: "保留 90% 方差。Pipeline 保证缩放和 PCA 都只由训练集定义；这里数据是同一批演示，所以直接 fit_transform。",
        requires: "scikit-learn",
        code: code(`
          import numpy as np
          from sklearn.decomposition import PCA
          from sklearn.preprocessing import StandardScaler

          rng = np.random.default_rng(0)
          latent = rng.normal(size=(200, 2))
          W = rng.normal(size=(2, 8))
          X = latent @ W + rng.normal(scale=0.1, size=(200, 8))
          Xs = StandardScaler().fit_transform(X)

          pca = PCA(n_components=0.9, svd_solver="full")
          Z = pca.fit_transform(Xs)
          print("k", pca.n_components_)
          print("explained", np.round(pca.explained_variance_ratio_, 3))
          print("Z", Z.shape)
        `),
      },
    ],
    related: ["tsne", "umap", "autoencoder"],
    sources: ["Pearson, On lines and planes of closest fit, 1901。现代 SVD 观点见 ESL 第 14.5 节。"],
  },
  {
    id: "tsne",
    name: "t-SNE",
    nameEn: "t-SNE",
    summary: "把高维空间里的局部近邻关系，用二维上的重尾分布重新摆放，只为可视化。",
    family: "流形可视化",
    tasks: ["dimensionality"],
    libraries: ["scikit-learn"],
    aliases: ["t-SNE", "tsne"],
    principle: [
      {
        title: "高维用高斯，低维用 t 分布",
        paragraphs: [
          "对每个点，t-SNE 在高维里以它为中心放一个高斯，用困惑度（perplexity）决定这个高斯有多宽，也就是「有效邻居个数」。点对之间的相似度 pᵢⱼ 由这些条件分布对称化得到。低维坐标 y 则用自由度为 1 的 t 分布定义相似度 qᵢⱼ：距离远时 q 下降得比高斯慢。",
          "优化的是 KL(p ‖ q)。这个散度重罚「高维里很近、低维里很远」，不太罚「高维里很远、低维里被挤到一起」。所以图上分开的两团，通常在高维里也隔得开；图上两团的距离、团的大小、团的形状，不能反过来读。重尾就是为了缓解「拥挤」：高维等距的点无法真的嵌进平面，t 分布允许中等距离的点在平面上离得更远。",
        ],
        formula: {
          tex: String.raw`\mathrm{KL}(P\|Q)=\sum_{i\neq j}p_{ij}\log\frac{p_{ij}}{q_{ij}},\quad q_{ij}\propto(1+\|y_i-y_j\|^2)^{-1}`,
          caption: "对 y 做梯度下降。损失不是嵌入空间上的度量。",
        },
      },
      {
        title: "困惑度、初始化与随机性",
        paragraphs: [
          "困惑度大致是每个点考虑的邻居数，常见范围 5 到 50，且必须小于样本数。太小会得到许多细碎的小团，太大把局部结构抹平。它不是组数。",
          "损失非凸。PCA 初始化比随机初始化稳定，也通常更快。同一份数据不同种子，图的朝向、团的左右位置都会变。比较两张图之前先固定种子和困惑度。sklearn 的 TSNE 没有 transform：新样本不能放进旧图，除非整批重算或换一个支持外推的方法。",
        ],
      },
      {
        title: "正确的使用方式",
        paragraphs: [
          "先用 PCA 降到 30 到 50 维去掉噪声，再跑 t-SNE。图只用来产生假设（这里好像有几团、有没有离群），假设要回到原始特征和标签上验证。不要在 t-SNE 坐标上训练下游模型，也不要用团的面积比较类别占比。",
        ],
      },
    ],
    pros: [
      "局部近邻结构在平面上往往看得很清楚，适合检查嵌入和类别是否搅在一起。",
      "拥挤问题比早期的 SNE 轻。",
      "只依赖近邻，能显示非线性的分团。",
    ],
    cons: [
      "全局距离、团的大小没有可靠解释。",
      "慢，非凸，不能自然地嵌入新样本。",
      "超参和种子会改变图的外观。",
    ],
    pitfalls: [
      {
        title: "把图上的距离写成聚类结论",
        detail: "两团离得远，只说明算法选择把它们分开以保存局部结构，中间的空白不是「真实的间隔有多大」。",
      },
      {
        title: "困惑度大于样本数",
        detail: "条件分布无法定义。小样本要把困惑度降到远小于 n。",
      },
    ],
    knobs: [
      { name: "perplexity", hint: "有效邻居数。同一份数据用 10、30、50 各看一次，稳定出现的结构才值得追究。" },
      { name: "init", hint: "用 pca，不要用随机，除非你在比较初始化的影响。" },
      { name: "learning_rate", hint: "sklearn 的 auto 按样本数设置。过低会挤成一团，过高会像一堆球。" },
    ],
    python: [
      {
        filename: "tsne.py",
        caption: "先 PCA 再 t-SNE。n_samples 必须大于 perplexity。输出坐标只用于画图。",
        requires: "scikit-learn",
        code: code(`
          import numpy as np
          from sklearn.decomposition import PCA
          from sklearn.manifold import TSNE

          rng = np.random.default_rng(0)
          a = rng.normal(loc=-2.0, scale=0.4, size=(80, 20))
          b = rng.normal(loc=2.0, scale=0.4, size=(80, 20))
          X = np.vstack([a, b])
          X50 = PCA(n_components=10, random_state=0).fit_transform(X)
          Z = TSNE(
              n_components=2,
              perplexity=30,
              init="pca",
              learning_rate="auto",
              random_state=0,
          ).fit_transform(X50)
          print(Z.shape, Z.mean(axis=0).round(2))
        `),
      },
    ],
    related: ["umap", "pca", "spectral"],
    sources: ["van der Maaten 与 Hinton, Visualizing data using t-SNE, JMLR, 2008。"],
  },
  {
    id: "umap",
    name: "UMAP",
    nameEn: "UMAP",
    summary: "在近邻图上构造模糊拓扑，再找一个低维布局，使两边的交叉熵最小。",
    family: "流形可视化",
    tasks: ["dimensionality"],
    libraries: ["umap-learn"],
    aliases: ["UMAP"],
    principle: [
      {
        title: "局部流形假设",
        paragraphs: [
          "UMAP 假设数据近似落在一个低维流形上，并且这个流形局部像欧氏空间。它先建 k 近邻图，再把距离变成边权：每个点有自己的局部尺度，使得至少有一个邻居以权重 1 相连，从而把密度不同的区域拉到可比较的连接强度上。这些权重被解释成一个模糊单纯复形，也就是「谁和谁以多大把握相连」。",
          "低维坐标上用另一套距离定义连接强度。优化目标是两边连接权重的交叉熵：该连的要连上（吸引），不该连的不要连（排斥）。min_dist 控制低维里点可以靠多近，越小越紧。",
        ],
      },
      {
        title: "和 t-SNE 的实际差别",
        paragraphs: [
          "两者都主要保存局部近邻。UMAP 的近邻数 n_neighbors 越大，优化时考虑的范围越广，图看起来更「全局」一点；这是实践观察，不是一张图上的距离突然变得可度量。它通常比 t-SNE 快，并且拟合过的映射可以对新样本做近似变换（transform），因为低维布局来自一个参数化的近邻优化，而不是每个点完全自由。",
          "新样本的 transform 是近似，分布漂移很大时不要默认它落在正确的位置。比较实验条件时，仍然要固定 n_neighbors、min_dist 和随机种子。",
        ],
      },
      {
        title: "不要把它当通用降维预处理",
        paragraphs: [
          "二维 UMAP 给监督模型当特征，常常比原始特征更差，还会在折之间不稳定。若目的是压缩给下游用，优先 PCA 或监督的表示学习。UMAP 的位置是可视化和探索；高维 UMAP（例如 10 到 50 维）有时被用作近邻检索的加速，那要单独验证检索质量。",
        ],
      },
    ],
    pros: [
      "近邻结构的可视化通常清楚，速度适合比 t-SNE 更大的数据。",
      "有 transform，可以把新点放进已有坐标做探索。",
      "n_neighbors 和 min_dist 的作用相对好解释。",
    ],
    cons: [
      "坐标轴和簇间距离仍然不能当主成分或真实距离来读。",
      "依赖近邻数和随机性，图会被超参改变。",
      "理论假设（均匀流形、局部常数度量）在真实数据上往往不成立，算法仍能跑，但保证随之减弱。",
    ],
    pitfalls: [
      {
        title: "用簇的距离下结论",
        detail: "和 t-SNE 一样，拉开的空白是布局的结果。要验证分离，回到原始空间的距离或下游标签。",
      },
      {
        title: "不缩放数值特征",
        detail: "近邻图由距离决定。尺度不统一时，图在第一步就错了。",
      },
    ],
    knobs: [
      { name: "n_neighbors", hint: "局部与较大范围结构的折中。5 很局部，50 更看大块。" },
      { name: "min_dist", hint: "点在图上的最小间距。可视化想看清团就取小，想看散布就取大。" },
      { name: "metric", hint: "默认欧氏。余弦适合已经代表方向的嵌入向量，先归一化。" },
    ],
    python: [
      {
        filename: "umap_vis.py",
        caption: "umap-learn 的包名是 umap。transform 演示新点可以进入同一坐标，前提是和训练点同一分布。",
        requires: "umap-learn",
        code: code(`
          import numpy as np
          import umap

          rng = np.random.default_rng(0)
          a = rng.normal(loc=-1.5, scale=0.3, size=(100, 16))
          b = rng.normal(loc=1.5, scale=0.3, size=(100, 16))
          X = np.vstack([a, b])
          reducer = umap.UMAP(n_neighbors=15, min_dist=0.1, n_components=2, random_state=0)
          Z = reducer.fit_transform(X)
          Z_new = reducer.transform(X[:5])
          print(Z.shape, Z_new.shape)
        `),
      },
    ],
    related: ["tsne", "pca", "autoencoder"],
    sources: ["McInnes、Healy、Melville, UMAP: Uniform Manifold Approximation and Projection, 2018。"],
  },
  {
    id: "isolation-forest",
    name: "隔离森林",
    nameEn: "Isolation Forest",
    summary: "用随机切分把点孤立起来，异常点通常更快被分到自己的叶子，路径更短。",
    family: "异常检测",
    tasks: ["anomaly"],
    libraries: ["scikit-learn"],
    aliases: ["孤立森林", "iforest", "IsolationForest"],
    principle: [
      {
        title: "异常更容易被孤立",
        paragraphs: [
          "每棵树随机选一个特征、在该特征当前取值范围内随机选一个切分点，递归切开，直到点被单独放下或达到高度上限。密集区域里的点需要很多次切分才分得开；落在稀疏处的点往往一两刀就被单独隔开。路径长度因此是「有多容易被孤立」的度量。",
          "森林把许多棵这样的随机树平均。分数由平均路径长度换算到 (0, 1)：越接近 1 越异常。sklearn 的 score_samples 方向相反，越大越正常，使用前先看文档，不要只看数值大小。",
        ],
        formula: {
          tex: String.raw`s(x,n)=2^{-\mathbb{E}[h(x)]/c(n)}`,
          caption: "h 是路径长度，c(n) 是 n 个点的二叉搜索树平均路径长度，用来标准化。",
        },
      },
      {
        title: "contamination 只动阈值",
        paragraphs: [
          "树的结构由随机切分和子样本决定，不看你猜的异常比例。contamination 用来放置决策阈值，使大约这个比例的训练点被 predict 标成 -1。它不是训练目标里的先验，除非你真的相信训练集里异常约占这个比例。更干净的做法是用正常验证集选阈值。",
          "子采样让每棵树只看一小部分点，既加快速度，也避免特别大的正常团把切分范围撑满。这是算法的一部分，不是简陋实现。",
        ],
      },
      {
        title: "它抓不到的异常",
        paragraphs: [
          "成片出现、内部还挺密的异常团，并不容易被孤立：它们看起来像另一个正常簇。局部密度只比周围略低、但维数很高、差异又分散在许多坐标上的情况，随机选到关键特征的机会变小。这时密度模型或重构误差可能更合适。隔离森林不需要标签，也不假设高斯。",
        ],
      },
    ],
    pros: [
      "不需要假设分布形式，训练线性于样本数，适合作为默认检测器。",
      "对全局离群点有效，对特征尺度的敏感度低于基于距离的 k 近邻。",
      "有现成的分数，阈值可以按误报率调整。",
    ],
    cons: [
      "密集的异常簇路径并不短。",
      "随机切分忽略特征依赖，轴对齐的局限和单棵树类似。",
      "分数没有概率含义，不同数据集之间不能直接比数值。",
    ],
    pitfalls: [
      {
        title: "用含大量异常的数据训练，又把 contamination 设得很小",
        detail: "阈值会把真正的异常留在「正常」一侧。先确认训练集是否足够干净。",
      },
      {
        title: "搞反 sklearn 分数的方向",
        detail: "decision_function 和 score_samples 越大越正常，predict 里 -1 才是异常。",
      },
    ],
    knobs: [
      { name: "n_estimators", hint: "树的棵数。100 到 300 通常够，再加是在降分数的方差。" },
      { name: "max_samples", hint: "每棵树的子样本数。默认 \"auto\" 即 256，这个小样本是论文建议的。" },
      { name: "contamination", hint: "只影响阈值。不知道比例时按验证集上的误报率调。" },
    ],
    python: [
      {
        filename: "isolation_forest.py",
        caption: "绝大多数点来自二维高斯，少量点在远处。predict 的 -1 是异常。",
        requires: "scikit-learn",
        code: code(`
          import numpy as np
          from sklearn.ensemble import IsolationForest

          rng = np.random.default_rng(0)
          normal = rng.normal(size=(400, 2))
          outliers = rng.uniform(-8, 8, size=(15, 2))
          X = np.vstack([normal, outliers])
          clf = IsolationForest(n_estimators=200, contamination=0.04, random_state=0)
          pred = clf.fit_predict(X)
          # score_samples 越大越正常
          scores = clf.score_samples(X)
          print("flagged", int(np.sum(pred == -1)))
          print("mean score normal/out", round(float(scores[:400].mean()), 3), round(float(scores[400:].mean()), 3))
        `),
      },
    ],
    related: ["one-class-svm", "dbscan", "autoencoder"],
    sources: ["Liu、Ting、Zhou, Isolation Forest, ICDM, 2008。"],
  },
  {
    id: "one-class-svm",
    name: "单类支持向量机",
    nameEn: "One-Class SVM",
    summary: "只用正常样本，在核空间里找一个把数据与原点分开的超平面，平面外视为异常。",
    family: "异常检测",
    tasks: ["anomaly"],
    libraries: ["scikit-learn"],
    aliases: ["one-class svm", "OCSVM", "单类 SVM"],
    principle: [
      {
        title: "把正常数据与原点分开",
        paragraphs: [
          "Schölkopf 的单类 SVM 把特征映射到核空间，寻找一个超平面，使大部分映射点落在正侧，同时超平面尽量远离原点。落在负侧或间隔里的点是异常。它不估计密度，只估计一个区域的边界。ν 同时控制两个近似：训练点中落在边界外的比例上限，以及成为支持向量的比例下限。",
          "常用 RBF 核。γ 决定边界贴训练点贴多紧。γ 过大时，每个正常点周围一个小泡，稍微偏离就被判异常；γ 过小时，边界松成一大块，异常也包进去。",
        ],
        formula: {
          tex: String.raw`\min_{w,\rho,\xi}\ \frac12\|w\|^2-\rho+\frac{1}{\nu n}\sum_i\xi_i\quad\text{s.t. } w^\top\Phi(x_i)\ge \rho-\xi_i`,
          caption: "训练点应来自正常类。决策函数的符号表示在边界内还是外。",
        },
      },
      {
        title: "和隔离森林怎么选",
        paragraphs: [
          "单类 SVM 适合正常样本的边界比较复杂、样本量在几千以内、你愿意仔细缩放和调 γ 的时候。数据很大、维度高、只是要抓全局离群点时，隔离森林更省事，也不需要核矩阵。两者都假设训练阶段异常很少；单类 SVM 对混入的异常更敏感，因为那些点会参与支撑边界。",
          "它输出的是有符号距离，不是概率，也不是密度。不同 γ 下的数值不能横向比较。",
        ],
      },
      {
        title: "缩放是前提",
        paragraphs: [
          "核距离依赖特征尺度，和普通 SVM 一样必须标准化。标准化器只用正常训练集拟合，再应用到后来的检测数据上。若某一维几乎是常数，先去掉，否则数值噪声会在缩放后变成假的变化，γ 的含义也随之漂移。",
        ],
      },
    ],
    pros: [
      "边界可以很复杂，不假设高斯。",
      "ν 有相对明确的比例含义，便于从允许的训练误报出发。",
      "只用正常样本，符合许多检测场景的数据条件。",
    ],
    cons: [
      "核方法的内存和训练时间随样本数上升得快。",
      "对 γ、尺度和混入的异常敏感。",
      "没有密度值，异常的「程度」只是到边界的距离。",
    ],
    pitfalls: [
      {
        title: "用含异常的数据当正常类去拟合",
        detail: "支持向量会把异常包进边界里。先清洗，或改用对污染更稳的方法。",
      },
      {
        title: "ν 设成测试集上的真实异常率",
        detail: "ν 约束的是训练过程，不是测试集的检出率。测试异常率可以完全不同。",
      },
    ],
    knobs: [
      { name: "nu", hint: "训练异常比例的上界。不确定时从 0.01 到 0.1 试，并用验证误报确认。" },
      { name: "gamma", hint: "RBF 尺度。与 StandardScaler 一起调。" },
      { name: "kernel", hint: "边界接近线性时用线性核，更快，也更不容易贴着噪声走。" },
    ],
    python: [
      {
        filename: "one_class_svm.py",
        caption: "只用正常点拟合。测试时把正常与异常拼在一起，-1 表示边界外。",
        requires: "scikit-learn",
        code: code(`
          import numpy as np
          from sklearn.pipeline import make_pipeline
          from sklearn.preprocessing import StandardScaler
          from sklearn.svm import OneClassSVM

          rng = np.random.default_rng(0)
          normal = rng.normal(size=(300, 2))
          attack = rng.normal(loc=4.0, scale=0.4, size=(20, 2))
          clf = make_pipeline(StandardScaler(), OneClassSVM(kernel="rbf", gamma="scale", nu=0.05))
          clf.fit(normal)
          pred = clf.predict(np.vstack([normal[:50], attack]))
          print("flagged among 50 normal", int(np.sum(pred[:50] == -1)))
          print("flagged among 20 attack", int(np.sum(pred[50:] == -1)))
        `),
      },
    ],
    related: ["isolation-forest", "svm", "gmm"],
    sources: ["Schölkopf 等, Estimating the support of a high-dimensional distribution, Neural Computation, 2001。"],
  },
];
