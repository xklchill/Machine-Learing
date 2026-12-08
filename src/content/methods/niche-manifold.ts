import type { Method } from "../types";
import { code } from "../text";

export const manifoldExtraMethods: Method[] = [
  {
    id: "nmf",
    name: "非负矩阵分解",
    nameEn: "Non-negative Matrix Factorization",
    summary: "把非负矩阵拆成两个非负低秩因子，用可加的部件而不是可正可负的对比来重构。",
    family: "降维",
    tasks: ["dimensionality"],
    libraries: ["scikit-learn"],
    aliases: ["NMF", "非负矩阵分解"],
    principle: [
      {
        title: "非负是模型，不是数值技巧",
        paragraphs: [
          "数据矩阵 X 的元素都大于等于零，例如像素、词频或计数。NMF 寻找 W 和 H，使 X 近似等于 WH，并且 W、H 的元素也非负。秩 k 远小于行数和列数，所以这是低秩分解。和 PCA 不同，这里没有正交约束，因子可以重叠。",
          "非负使重构只能做加法。一个主题是一组词的非负权重，一篇文档是若干主题的非负混合，不能用「减去一个主题」来解释。Lee 与 Seung 因此把它说成部件表示。若数据里本来就有抵消（差分、已中心化的特征），先别用 NMF。",
        ],
        formula: {
          tex: String.raw`\min_{W\ge 0,\,H\ge 0}\|X-WH\|_F^2`,
          caption: "也可用 KL 型的散度。sklearn 的 beta_loss 用来切换损失。",
        },
      },
      {
        title: "乘法更新停在局部最优",
        paragraphs: [
          "目标对 W 和 H 联合起来非凸，固定其中一个则是凸的。经典算法用乘法更新，每步保持非负，损失不上升，但只保证停在稳定点。不同初始化会得到不同的部件，解释之前应多跑几次，看哪些词或像素反复出现。",
          "稀疏可以加在 W 或 H 上。文档主题通常希望 H 稀疏（每篇文档只用少数主题），图像部件则希望 W 稀疏。稀疏不是自动来的，要显式惩罚。",
        ],
      },
      {
        title: "和主题模型、PCA 的边界",
        paragraphs: [
          "词频上的 NMF 常被当成主题模型的确定性表亲。它没有狄利克雷先验，也不给出主题的后验。需要不确定性和可生成的文档模型时用潜在狄利克雷分配。需要正交方向和解释方差时用 PCA 或截断 SVD。NMF 的坐标没有「解释了百分之几方差」这种分解。",
        ],
      },
    ],
    pros: ["部件可加，非负数据上比主成分好讲。", "能重叠，一个样本可以同时属于多个因子。", "sklearn 有现成的乘性与坐标下降实现。"],
    cons: ["只有局部最优，初始化会影响你命名的主题。", "不能处理负数，中心化之后的矩阵不适合。", "没有正交性和方差分解。"],
    pitfalls: [
      { title: "把计数矩阵先标准化成有正有负", detail: "标准化会制造负数，NMF 直接拒绝或被迫先截断。词频用原始计数或非负的 TF，不要用已中心化的向量。" },
      { title: "用一次运行的因子写结论", detail: "换一个随机种子，主题词会换。至少比较几次初始化里稳定共现的那些行。" },
    ],
    knobs: [
      { name: "n_components", hint: "部件个数。用重构误差和可命名性一起看，没有 BIC 那种默认准则。" },
      { name: "init 与 l1_ratio", hint: "nndsvda 通常比随机初始化稳。l1_ratio 把稀疏加进正则。" },
    ],
    python: [
      {
        filename: "nmf.py",
        caption: "非负的秩-3 矩阵加上小噪声。分解出的 H 应能近似还原三列的加性结构。",
        requires: "scikit-learn",
        code: code(`
          import numpy as np
          from sklearn.decomposition import NMF

          rng = np.random.default_rng(0)
          W_true = rng.random((60, 3))
          H_true = rng.random((3, 8))
          X = W_true @ H_true + 0.01 * rng.random((60, 8))
          model = NMF(n_components=3, init="nndsvda", random_state=0, max_iter=500)
          W = model.fit_transform(X)
          print("error", round(float(model.reconstruction_err_), 3), "W", W.shape, "H", model.components_.shape)
        `),
      },
    ],
    related: ["pca", "truncated-svd", "topic-lda"],
    sources: ["Lee 与 Seung, Learning the parts of objects by non-negative matrix factorization, Nature, 1999。"],
  },
  {
    id: "fastica",
    name: "独立成分分析",
    nameEn: "Independent Component Analysis",
    summary: "寻找统计独立的源信号，使混合后的观测能被拆开，而不只是不相关。",
    family: "降维",
    tasks: ["dimensionality"],
    libraries: ["scikit-learn"],
    aliases: ["ICA", "FastICA", "独立成分"],
    principle: [
      {
        title: "不相关还不等于独立",
        paragraphs: [
          "PCA 让成分不相关，也就是协方差为零。独立更强：联合分布等于边缘分布的乘积，高阶矩也不能提供信息。ICA 假设观测 x = A s，源 s 的各维互相独立，并且最多只有一个是高斯的。高斯源的线性混合仍是高斯，旋转无法唯一确定，所以纯高斯源不可辨识。",
          "鸡尾酒会问题是标准图像：多支话筒录到多人说话的线性混合，ICA 试图还原每个人的波形。尺度和顺序不能唯一确定，源可以整个翻号、可以换次序。比较结果时要允许这种不确定。",
        ],
        formula: {
          tex: String.raw`x=As,\qquad p(s)=\prod_j p_j(s_j)`,
          caption: "A 是未知混合矩阵。FastICA 用定点迭代最大化非高斯性。",
        },
      },
      {
        title: "先白化，再找非高斯方向",
        paragraphs: [
          "FastICA 先把数据中心化并白化，使协方差变成单位阵，剩下的自由度是旋转。然后用一个非线性函数（logcosh 或 exp）度量非高斯性，定点迭代找到使这种非高斯性最大的方向。非高斯性在独立成分模型里对应可分离性：由中心极限定理，混合比源更接近高斯。",
          "成分个数不能超过观测维数。若源多于传感器，这是欠定问题，普通 ICA 解决不了。噪声很大时，白化会被噪声方向带偏，应先用 PCA 去掉很小的特征值。",
        ],
      },
      {
        title: "什么时候不要用它代替 PCA",
        paragraphs: [
          "ICA 的目标是分离独立机制，不是最大方差，也不是最好的重构。压缩、共线回归、可视化方差结构，仍然用 PCA。脑电、音频分离、想去掉独立的伪迹时，ICA 才是对的工具。成分没有顺序，不能按「第一独立成分最重要」来讲。",
        ],
      },
    ],
    pros: ["能利用高阶统计，分离 PCA 分不开的独立源。", "FastICA 是定点算法，中等规模上很快。", "白化之后模型只剩旋转，参数含义清楚。"],
    cons: ["源的尺度、符号和顺序不可辨识。", "高斯源或源的个数超过观测维数时不可分离。", "对离群点敏感，一个尖峰会变成一个「成分」。"],
    pitfalls: [
      { title: "忘记中心化或在未白化时解释协方差", detail: "sklearn 的 FastICA 默认 whiten。关掉白化后，算法假设你已经自己白化，否则结果没有意义。" },
      { title: "把成分顺序当成重要性", detail: "没有解释方差可排。若要压缩，先 PCA；ICA 的输出是一组无序的源。" },
    ],
    knobs: [
      { name: "n_components", hint: "源的个数，不能超过特征维。不确定时先用 PCA 看有效维数。" },
      { name: "fun", hint: "非线性。logcosh 稳妥；超高斯很强时可以试 exp。" },
    ],
    python: [
      {
        filename: "fastica.py",
        caption: "两个独立的非高斯源经一个矩阵混合。ICA 只能还原到符号、尺度和顺序。这里看混合是否被拆开，不比较绝对数值。",
        requires: "scikit-learn",
        code: code(`
          import numpy as np
          from sklearn.decomposition import FastICA

          rng = np.random.default_rng(0)
          s1 = rng.laplace(size=400)
          s2 = rng.uniform(-1, 1, size=400)
          S = np.column_stack([s1, s2])
          A = np.array([[1.0, 0.6], [0.4, 1.2]])
          X = S @ A.T
          ica = FastICA(n_components=2, random_state=0, whiten="unit-variance")
          rec = ica.fit_transform(X)
          print(rec.shape, np.round(np.corrcoef(rec.T), 3))
        `),
      },
    ],
    related: ["pca", "factor-analysis", "kernel-pca"],
    sources: ["Hyvärinen 与 Oja, Independent component analysis: algorithms and applications, Neural Networks, 2000。"],
  },
  {
    id: "kernel-pca",
    name: "核主成分分析",
    nameEn: "Kernel PCA",
    summary: "在核诱导的特征空间里做 PCA，从而用非线性方向描述原本线性分不开的结构。",
    family: "降维",
    tasks: ["dimensionality"],
    libraries: ["scikit-learn"],
    aliases: ["KPCA", "核主成分", "kernel PCA"],
    principle: [
      {
        title: "核技巧搬到协方差上",
        paragraphs: [
          "普通 PCA 只找输入空间里的直线方向。核 PCA 先设想一个映射 φ，在 φ(x) 的空间里做 PCA，但从不写出 φ。协方差的特征向量可以表示成映射后样本的线性组合，于是一切都变成核矩阵 K_ij = k(x_i, x_j) 的特征向量。RBF 核因此能展开环形、月牙形这类非线性结构。",
          "中心化必须发生在特征空间里，不是只把原始 x 减均值。sklearn 会在核矩阵上做这个中心化。忘记它，第一「成分」会指向特征空间的均值。",
        ],
        formula: {
          tex: String.raw`K_{ij}=k(x_i,x_j),\qquad K\alpha=\lambda\alpha`,
          caption: "成分是样本的系数 α，不是原始坐标里的一个向量。",
        },
      },
      {
        title: "新样本与代价",
        paragraphs: [
          "训练得到的是对训练样本的系数。新点的坐标是它和每个训练点的核，再按这些系数组合。所以模型要留下训练样本，预测成本和样本数成正比，和核 SVM 一样。样本上万时核矩阵本身就是 O(n²) 内存。",
          "γ 决定 RBF 的局部性。太大则每个点自己一个成分，重构看起来完美、对新点无用；太小则退回接近线性。用下游任务或重构（inverse_transform 只对某些核有近似）来选，不要看训练核矩阵的特征值故事讲得顺不顺。",
        ],
      },
      {
        title: "它不是流形可视化的替代品",
        paragraphs: [
          "核 PCA 给出的是特征空间里的方差坐标，可以给下游模型当特征。t-SNE 和 UMAP 优化的是近邻可视化，没有这层协方差含义。环形数据上核 PCA 的前两维常常已经能展开，那是因为它恰好对准了这个核；换一个尺度就可能失败。",
        ],
      },
    ],
    pros: ["非线性，同时仍有「最大方差方向」的解释。", "新样本可以投影，不像 t-SNE 那样没有 transform。", "核的选择把领域结构写进模型。"],
    cons: ["要保存全部训练样本，内存是 O(n²)。", "RBF 的 γ 很敏感。", "成分不是原始特征的线性载荷，很难指着某一列解释。"],
    pitfalls: [
      { title: "不缩放就用 RBF", detail: "和核 SVM 相同：距离被大量纲的列主导，核矩阵是错的。" },
      { title: "在全部数据上 fit 再报监督成绩", detail: "核矩阵用到了测试点。只在训练集上 fit，再 transform 测试集。" },
    ],
    knobs: [
      { name: "kernel 与 gamma", hint: "线性核就是普通 PCA。RBF 的 gamma 用对数网格，配合下游验证。" },
      { name: "n_components", hint: "特征空间的维数可以比原始维数更高。需要多少看下游，不看原始维数的上限。" },
    ],
    python: [
      {
        filename: "kernel_pca.py",
        caption: "两个同心环在输入空间里线性不可分。RBF 核 PCA 的前两维用来查看展开，不是聚类标签。",
        requires: "scikit-learn",
        code: code(`
          import numpy as np
          from sklearn.decomposition import KernelPCA

          rng = np.random.default_rng(0)
          theta = rng.uniform(0, 2 * np.pi, size=120)
          r = np.concatenate([np.ones(60), np.full(60, 2.4)])
          X = np.column_stack([r * np.cos(theta), r * np.sin(theta)])
          X += rng.normal(scale=0.05, size=X.shape)
          Z = KernelPCA(n_components=2, kernel="rbf", gamma=2.0, random_state=0).fit_transform(X)
          print(Z.shape, np.round(Z.var(axis=0), 3))
        `),
      },
    ],
    related: ["pca", "fastica", "isomap"],
    sources: ["Schölkopf、Smola、Müller, Nonlinear component analysis as a kernel eigenvalue problem, Neural Computation, 1998。"],
  },
  {
    id: "factor-analysis",
    name: "因子分析",
    nameEn: "Factor Analysis",
    summary: "用少数潜因子加上各自独立的噪声项解释协方差，噪声方差每维可以不同。",
    family: "降维",
    tasks: ["dimensionality", "probabilistic"],
    libraries: ["scikit-learn"],
    aliases: ["FA", "因子分析"],
    principle: [
      {
        title: "协方差的生成模型",
        paragraphs: [
          "因子分析写 x = W z + μ + ε。z 是低维标准正态因子，ε 的各维独立、方差可以不同，记在对角矩阵 Ψ 里。于是协方差是 WWᵀ + Ψ。PCA 把所有剩余都看成各向同性的残差，或者干脆做的是代数分解；因子分析允许「这一维特别吵、那一维很干净」。",
          "W 的行是载荷：一个观测变量在各个因子上的权重。因子旋转（varimax 等）不改变拟合的协方差，只改变你怎么命名因子。旋转是解释选择，不是把似然提高了。",
        ],
        formula: {
          tex: String.raw`\mathrm{Cov}(x)=WW^\top+\Psi`,
          caption: "Ψ 对角。这是它和概率 PCA（噪声各维相同）的差别。",
        },
      },
      {
        title: "用边际似然而不是重构误差",
        paragraphs: [
          "因为模型是高斯的，边际似然有闭式，参数用 EM 或直接优化。因子个数可以用似然或 BIC 比较，这比 PCA 的「90% 方差」更贴近生成假设，也更依赖高斯是否差不多成立。",
          "载荷不是唯一的：W 右乘一个正交矩阵，WWᵀ 不变。所以不要把某一个坐标轴当成数据里唯一的潜在原因。报告旋转后的载荷时要说明旋转方法。",
        ],
      },
      {
        title: "和 PCA 怎么选",
        paragraphs: [
          "目的是压缩、正交化、给回归去掉共线，用 PCA，简单且不假设噪声形式。目的是解释「哪些观测共享一个潜变量、哪些只是自己的测量误差」，用因子分析。问卷、考试科目、多个传感器测同一个物理量，是后者的典型场景。离群点和明显的非高斯会让 Ψ 失真。",
        ],
      },
    ],
    pros: ["每维有自己的噪声方差，比概率 PCA 更灵活。", "似然可比，因子个数有统计依据。", "载荷直接对应观测变量，适合测量模型。"],
    cons: ["高斯假设。重尾数据上载荷不稳。", "因子旋转不唯一，命名可以有多种同样拟合的说法。", "比 PCA 慢，也更容易过参数化。"],
    pitfalls: [
      { title: "把载荷当成因果", detail: "模型解释的是协方差，不是谁导致谁。没有时间或干预，因子可以只是一个方便的摘要。" },
      { title: "变量尺度差很多却不处理", detail: "相关矩阵上的因子分析和协方差上的不是同一个模型。先决定单位是否可比。" },
    ],
    knobs: [
      { name: "n_components", hint: "因子数。用对数似然或 BIC 比较相邻的个数，再看载荷能否命名。" },
      { name: "rotation", hint: "sklearn 可选 varimax。旋转不改变拟合，只改变解释。" },
    ],
    python: [
      {
        filename: "factor_analysis.py",
        caption: "两个潜因子生成六维观测，后两维噪声更大。因子分析应把噪声方差估得更高。",
        requires: "scikit-learn",
        code: code(`
          import numpy as np
          from sklearn.decomposition import FactorAnalysis

          rng = np.random.default_rng(0)
          z = rng.normal(size=(300, 2))
          W = rng.normal(size=(2, 6))
          noise = rng.normal(size=(300, 6)) * np.array([0.2, 0.2, 0.2, 0.2, 1.2, 1.2])
          X = z @ W + noise
          fa = FactorAnalysis(n_components=2, random_state=0).fit(X)
          print("noise", np.round(fa.noise_variance_, 3))
          print("loglik", round(float(fa.score(X)), 3))
        `),
      },
    ],
    related: ["pca", "fastica", "em-algorithm"],
    sources: ["Bartholomew、Knott、Moustaki, Latent Variable Models and Factor Analysis。概率视角见 ESL 14.7。"],
  },
  {
    id: "mds",
    name: "多维缩放",
    nameEn: "Multidimensional Scaling",
    summary: "只给定样本两两之间的距离，寻找一组低维坐标，使坐标距离尽量再现这些距离。",
    family: "降维",
    tasks: ["dimensionality"],
    libraries: ["scikit-learn"],
    aliases: ["MDS", "多维标度", "古典标度"],
    principle: [
      {
        title: "输入是距离，不是坐标",
        paragraphs: [
          "有些数据本来就没有向量：城市之间的路程、序列的编辑距离、被试给出的不相似度。MDS 要找低维点 y_i，使 ‖y_i − y_j‖ 接近给定的 d_ij。古典 MDS（主成分标度）在距离是欧氏的时候，等价于对双中心化后的平方距离矩阵做特征分解，和 PCA 有精确关系。",
          "度量 MDS 用应力（stress）衡量差距，可以处理非欧氏距离，优化是迭代的。非度量 MDS 只试图保持距离的次序，不保持数值，适合序数型的主观评分。",
        ],
        formula: {
          tex: String.raw`\mathrm{stress}=\sum_{i<j}\big(d_{ij}-\|y_i-y_j\|\big)^2`,
          caption: "还有按 d_ij 归一化的应力。sklearn 的 metric MDS 最小化的是类似的平方误差。",
        },
      },
      {
        title: "优化与不确定度",
        paragraphs: [
          "应力对坐标非凸。多次随机初始化，留下应力最小的那次。坐标可以任意平移、旋转和反射，因为距离不变。比较两次运行之前先做普鲁克分析（Procrustes）对齐，否则看起来像完全不同的图。",
          "应力下降变慢，或低维里必须把远点折进来，说明维数不够或距离本身不是欧氏的。把维数从 2 加到 3 若应力几乎不变，二维图就够报告。",
        ],
      },
      {
        title: "不要把它当成聚类",
        paragraphs: [
          "MDS 的图是距离的一幅画。上面的空白和团块取决于应力怎么妥协，不能直接当成分数。若原始对象其实有特征向量，欧氏距离的古典 MDS 不会比 PCA 多告诉你什么。它的价值是原始输入只有距离的时候。",
        ],
      },
    ],
    pros: ["只需要距离矩阵，适用于非向量数据。", "古典情形有闭式解，和 PCA 的关系明确。", "非度量版本能处理只有次序的不相似度。"],
    cons: ["度量 MDS 的应力优化有局部最小。", "坐标的旋转和平移任意，不能直接比较两次的轴。", "O(n²) 距离，样本很大时不现实。"],
    pitfalls: [
      { title: "距离不满足三角不等式却用欧氏应力硬嵌", detail: "应力可以很小，但低维点之间会出现原距离里不存在的捷径。先看距离是不是欧氏。" },
      { title: "用不同初始化的图直接叠在一起解释", detail: "先对齐。否则旋转会变成虚假的「结构变了」。" },
    ],
    knobs: [
      { name: "n_components", hint: "嵌入维数。二维用于看，更高维看应力是否还明显下降。" },
      { name: "metric 与 n_init", hint: "度量与非度量不要混着解释。n_init 至少几次，取应力最低者。" },
    ],
    python: [
      {
        filename: "mds.py",
        caption: "由二维点计算距离，再丢掉坐标做 MDS。恢复的坐标和原点差一个旋转或反射，距离应接近。",
        requires: "scikit-learn",
        code: code(`
          import numpy as np
          from sklearn.manifold import MDS
          from sklearn.metrics import pairwise_distances

          rng = np.random.default_rng(0)
          X = rng.normal(size=(40, 2))
          D = pairwise_distances(X)
          Y = MDS(n_components=2, dissimilarity="precomputed", random_state=0, normalized_stress="auto").fit_transform(D)
          print(Y.shape, "stress input dim", D.shape)
        `),
      },
    ],
    related: ["pca", "isomap", "tsne"],
    sources: ["Torgerson, Multidimensional scaling: I. Theory and method, Psychometrika, 1952。现代应力见 Kruskal, 1964。"],
  },
  {
    id: "isomap",
    name: "等距映射",
    nameEn: "Isomap",
    summary: "用近邻图上的最短路径估计流形上的测地距离，再对这些距离做古典多维缩放。",
    family: "流形",
    tasks: ["dimensionality"],
    libraries: ["scikit-learn"],
    aliases: ["Isomap", "等距特征映射"],
    principle: [
      {
        title: "欧氏距离会抄近路",
        paragraphs: [
          "点若落在一张弯曲的面上，直线距离可以穿过面外的空处，把沿面走很远的两点看成邻居。Isomap 先连一个 k 近邻图，只允许沿着图走，两点的距离定义成最短路径的长度，用来近似测地线。然后把这批距离交给古典 MDS，得到低维坐标。",
          "瑞士卷是教科书例子：沿卷走很远的两端，在三维欧氏空间里可能很近。最短路径会绕着卷走，展开之后两端分开。",
        ],
      },
      {
        title: "图必须连对",
        paragraphs: [
          "k 太小，图不连通，最短路径在分量之间没有定义，算法只能在每个分量里做，或者sklearn 用一个很大的距离填上，嵌入会被这个填充主导。k 太大，近邻图出现抄近路的边，测地距离退回欧氏捷径。k 的选择就是在「连得上」和「不抄近路」之间。",
          "最短路径是 O(n² log n) 或更差，距离矩阵稠密。它适合几千个点的流形演示和中等数据，不适合作为默认的大规模预处理。",
        ],
      },
      {
        title: "它保持的是全局测地距离",
        paragraphs: [
          "和 LLE 不同，Isomap 想保持所有点对的沿面距离，不只是每个点的局部重构权重。流形若等距于一个欧氏区域（没有被揉皱），理论结果说样本够密时嵌入能恢复这个区域。有洞、噪声很大、或密度差很多时，最短路径会贴着空洞绕路，嵌入扭曲。",
        ],
      },
    ],
    pros: ["针对测地距离，能展开欧氏距离会抄近的流形。", "后半段是古典 MDS，坐标有距离解释。", "有 transform，新点可以接到近邻图上近似嵌入。"],
    cons: ["对近邻数敏感，图不连通时结果不稳定。", "最短路径的计算和存储都贵。", "噪声边会制造捷径，测地距离崩溃。"],
    pitfalls: [
      { title: "不看图是否连通", detail: "先数连通分量。多于一个分量时，不要解释那张二维图的全局布局。" },
      { title: "k 选得能抄近路", detail: "瑞士卷上 k 太大，两端会被一条直线边连上，展开失败。用较小的 k 并检查最短路径是否沿卷。" },
    ],
    knobs: [
      { name: "n_neighbors", hint: "构图的 k。从小增大，直到图刚好连通且捷径还没出现。" },
      { name: "n_components", hint: "流形的内在维数，不是原始坐标的维数。" },
    ],
    python: [
      {
        filename: "isomap.py",
        caption: "平面上的点经过弯曲后变成二维观测。Isomap 用测地距离；这里的观测已经是二维，示例只演示接口和近邻数。",
        requires: "scikit-learn",
        code: code(`
          import numpy as np
          from sklearn.manifold import Isomap

          rng = np.random.default_rng(0)
          t = rng.uniform(0, 4 * np.pi, size=150)
          X = np.column_stack([t, np.sin(t)]) + rng.normal(scale=0.05, size=(150, 2))
          Z = Isomap(n_neighbors=8, n_components=1).fit_transform(X)
          print(Z.shape, round(float(np.corrcoef(Z[:, 0], t)[0, 1]), 3))
        `),
      },
    ],
    related: ["mds", "lle", "tsne"],
    sources: ["Tenenbaum、de Silva、Langford, A global geometric framework for nonlinear dimensionality reduction, Science, 2000。"],
  },
  {
    id: "lle",
    name: "局部线性嵌入",
    nameEn: "Locally Linear Embedding",
    summary: "假设每个点能被邻居线性重构，并在低维里保持同一组重构权重。",
    family: "流形",
    tasks: ["dimensionality"],
    libraries: ["scikit-learn"],
    aliases: ["LLE", "局部线性嵌入"],
    principle: [
      {
        title: "局部线性，全局弯曲",
        paragraphs: [
          "在流形的一小块上，弯曲可以忽略，一个点近似是邻居的加权平均。LLE 先为每个点求权重 w_ij，使 x_i 与 Σ_j w_ij x_j 的平方误差最小，权重和为 1，且只对邻居非零。权重在平移、旋转、缩放下有不变性，因此描述的是局部形状，不是绝对坐标。",
          "然后固定这些权重，寻找低维坐标 y_i，使同样的重构误差最小。解来自一个稀疏矩阵的最小特征值对应的特征向量（丢掉全 1 的平凡解）。所以它没有随机初始化，但近邻关系变了，结果就变。",
        ],
        formula: {
          tex: String.raw`\min_W\sum_i\|x_i-\sum_j W_{ij}x_j\|^2,\quad \sum_j W_{ij}=1`,
          caption: "第二步把 x 换成 y，W 不再更新。",
        },
      },
      {
        title: "正则与近邻数",
        paragraphs: [
          "邻居数小于局部维数时，重构权重不唯一或数值爆炸。sklearn 会给局部协方差加一点正则。近邻数太大则破坏「局部线性」，权重开始描述远处的点。标准 LLE 对噪声敏感；修正的 MLLE、Hessian LLE、LTSA 是后续变体，sklearn 的 method 参数可以切换。",
          "和 Isomap 一样，图不连通时每个分量各自嵌入，分量之间的相对位置没有约束，不要解释成全局距离。",
        ],
      },
      {
        title: "它保持权重，不保持距离",
        paragraphs: [
          "低维坐标的绝对尺度是约定出来的（特征向量的归一化）。不能把 LLE 坐标上的欧氏距离读回原始测地距离。它适合展开局部平滑的流形，不适合作为可报告的距离模型。新样本的嵌入需要重新解或用近似的外推，sklearn 的 transform 基于训练时的权重结构，分布变化大时不可靠。",
        ],
      },
    ],
    pros: ["闭式的特征问题，没有 MDS 那种应力的随机重启。", "只使用局部信息，能处理某些全局非凸的流形。", "权重对局部的刚体变换不敏感。"],
    cons: ["近邻数和正则对结果影响大。", "不保持全局距离，坐标尺度没有绝对含义。", "噪声和密度不均时权重不稳定。"],
    pitfalls: [
      { title: "邻居数小于特征局部秩", detail: "权重会数值爆炸。提高 n_neighbors，或换 hessian、modified 这些更稳的变体。" },
      { title: "把坐标轴当主成分解释", detail: "特征向量的次序是重构误差的约束，不是方差大小。不要写成「第一局部成分解释了多少」。" },
    ],
    knobs: [
      { name: "n_neighbors", hint: "至少大于内在维数。太大就不再局部。" },
      { name: "method", hint: "standard、modified、hessian、ltsa。噪声大时 modified 往往更稳。" },
    ],
    python: [
      {
        filename: "lle.py",
        caption: "弯曲的一维曲线嵌在二维里。LLE 压到一维后，坐标应大致沿参数 t 单调（允许整体翻号）。",
        requires: "scikit-learn",
        code: code(`
          import numpy as np
          from sklearn.manifold import LocallyLinearEmbedding

          rng = np.random.default_rng(0)
          t = np.linspace(0, 4 * np.pi, 120)
          X = np.column_stack([t, np.sin(t)]) + rng.normal(scale=0.02, size=(120, 2))
          y = LocallyLinearEmbedding(n_neighbors=10, n_components=1, random_state=0).fit_transform(X)
          corr = np.corrcoef(y[:, 0], t)[0, 1]
          print(y.shape, round(float(corr), 3))
        `),
      },
    ],
    related: ["isomap", "spectral", "pca"],
    sources: ["Roweis 与 Saul, Nonlinear dimensionality reduction by locally linear embedding, Science, 2000。"],
  },
  {
    id: "truncated-svd",
    name: "截断奇异值分解",
    nameEn: "Truncated SVD",
    summary: "只保留最大的若干奇异值，对不一定中心化、常常稀疏的矩阵做低秩近似。",
    family: "降维",
    tasks: ["dimensionality"],
    libraries: ["scikit-learn"],
    aliases: ["TruncatedSVD", "LSA", "潜在语义分析", "截断 SVD"],
    principle: [
      {
        title: "最佳低秩近似",
        paragraphs: [
          "Eckart–Young 定理说：在弗罗贝尼乌斯范数或谱范数下，矩阵的最佳秩 k 近似就是截断后的奇异值分解，只留下最大的 k 个奇异值。PCA 是对中心化后的矩阵做这件事。截断 SVD 不先减均值，因此可以直接作用在稀疏的词语文档矩阵上，减均值会把稀疏性毁掉。",
          "潜在语义分析（LSA）就是把文档-词矩阵做截断 SVD。奇异向量给出「主题状」的方向，但可正可负，解释不如非负分解直观。它能把同义词拉近，是因为它们出现在相似的文档里，从而共享奇异向量。",
        ],
        formula: {
          tex: String.raw`X_k=U_k\Sigma_k V_k^\top`,
          caption: "只保留前 k 个奇异值。文档的低维坐标是 U_k Σ_k 或对 V 的投影，约定要说清楚。",
        },
      },
      {
        title: "随机算法与符号",
        paragraphs: [
          "精确 SVD 对大矩阵太贵。sklearn 的截断 SVD 用随机化或 ARPACK 只求前 k 个。结果的符号任意：一个奇异向量乘 −1、对应的另一侧也乘 −1，乘积不变。比较两次运行要允许翻号。",
          "不中心化意味着第一奇异向量常常接近全体文档的平均词频方向，不一定是你关心的对比。若矩阵本就稠密且各列单位可比，中心化后的 PCA 更合适。",
        ],
      },
      {
        title: "下游怎么用",
        paragraphs: [
          "信息检索里用低维余弦比较文档。监督任务里把它当降维，必须只在训练文档上 fit。k 太小会把有区分度的稀有词并进噪声；k 太大则接近原始稀疏向量，失去平滑。用检索的命中或下游验证来选 k，不要只看奇异值的肘部。",
        ],
      },
    ],
    pros: ["稀疏矩阵上不必中心化，适合词频和点击矩阵。", "有最佳低秩近似的定理。", "只算前 k 个奇异向量，比完整 SVD 便宜。"],
    cons: ["成分可正可负，主题不如 NMF 好命名。", "不中心化时第一方向常常是平均值。", "符号不确定，载荷的正负没有绝对意义。"],
    pitfalls: [
      { title: "对已经中心化的稠密数据还用它代替 PCA", detail: "两者在中心化矩阵上才对齐。稀疏计数不要先中心化再送进 TruncatedSVD，稀疏性没了，内存也爆。" },
      { title: "把左右奇异向量的尺度混用", detail: "文档坐标若含 Σ、查询坐标不含，余弦比较是错的。两边用同一种约定。" },
    ],
    knobs: [
      { name: "n_components", hint: "保留的奇异值个数。文本里几十到几百都常见，用下游任务选。" },
      { name: "algorithm", hint: "randomized 适合大规模；arpack 在 k 较小且要更精确时可用。" },
    ],
    python: [
      {
        filename: "truncated_svd.py",
        caption: "非负计数矩阵，不中心化。解释方差比例是 sklearn 在未中心化矩阵上的定义，不要和 PCA 的数字直接对比。",
        requires: "scikit-learn",
        code: code(`
          import numpy as np
          from sklearn.decomposition import TruncatedSVD

          rng = np.random.default_rng(0)
          X = rng.poisson(0.4, size=(200, 30)).astype(float)
          svd = TruncatedSVD(n_components=5, random_state=0)
          Z = svd.fit_transform(X)
          print(Z.shape, np.round(svd.explained_variance_ratio_, 3))
        `),
      },
    ],
    related: ["pca", "nmf", "matrix-factorization"],
    sources: ["Deerwester 等, Indexing by latent semantic analysis, JASIS, 1990。Eckart 与 Young, 1936，给出低秩近似。"],
  },
];
