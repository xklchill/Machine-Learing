import type { Method } from "../types";
import { code } from "../text";

export const probabilisticExtraMethods: Method[] = [
  {
    id: "lof",
    name: "局部离群因子",
    nameEn: "Local Outlier Factor",
    summary: "比较一个点的局部密度和它邻居的局部密度，密度明显更低的点才算异常。",
    family: "异常检测",
    tasks: ["anomaly"],
    libraries: ["scikit-learn"],
    aliases: ["LOF", "局部异常因子"],
    principle: [
      {
        title: "全局距离会漏掉局部异常",
        paragraphs: [
          "离全体均值很远的点，用马氏距离或隔离森林都能抓住。另一种异常是：自己所在的区域很疏，但旁边有一团很密的正常点。它离全局中心不一定远。LOF 用 k 距离定义局部可达密度，再把一个点的密度和它邻居的密度之比取出来。比值明显大于 1，表示邻居比它更密，它是局部异常。",
          "k 决定「局部」有多大。k 小则密度估计吵，正常点的 LOF 也会抖动；k 大则局部变成半全局，小簇内部的结构被抹平。sklearn 的 negative_outlier_factor_ 越小越异常，符号和论文里「大于 1 为异常」的 LOF 相反，使用前先看文档。",
        ],
      },
      {
        title: "novelty 与离群点检测",
        paragraphs: [
          "默认 fit_predict 把训练集里的离群点标出来，测试点不能再用同一套邻居定义随便 predict。若要在干净的正常数据上拟合、再判断新点，设置 novelty=True，这时算法只用训练集的邻居结构给新点打分。两种模式混用会得到没有定义的结果。",
          "特征必须缩放。LOF 完全依赖距离，高维时还要先降维，否则所有点的 k 距离趋于一样，比值失去对比。",
        ],
      },
      {
        title: "和隔离森林怎么选",
        paragraphs: [
          "LOF 擅长密度不均匀的数据：密簇旁边的疏点。隔离森林擅长全局离群、不需要设定距离尺度，大数据上更快。两者可以同时给分，但阈值要各自在验证集上定，分数不能直接相加，尺度不同。",
        ],
      },
    ],
    pros: ["能发现相对局部邻居偏稀的点，不要求全局离群。", "k 的含义是邻居数，比核带宽好想一点。", "不假设椭圆或高斯。"],
    cons: ["距离在高维失效。", "k 和缩放决定一切。", "大数据上近邻查询不便宜。"],
    pitfalls: [
      { title: "搞反 sklearn 的分数方向", detail: "negative_outlier_factor_ 越负越异常。不要把较大的数当成更异常。" },
      { title: "在含异常的训练集上 novelty=True", detail: "邻居结构被异常污染后，新的同类异常看起来像正常。novelty 模式要求训练集尽量干净。" },
    ],
    knobs: [
      { name: "n_neighbors", hint: "局部的大小。试 10 到 40，看异常排序是否稳定。" },
      { name: "contamination", hint: "只用于 fit_predict 的阈值，不改变密度本身。" },
    ],
    python: [
      {
        filename: "lof.py",
        caption: "一大团正常点和几个贴近它边缘的疏点。用 novelty=False 在这批数据里找离群。分数越小越异常。",
        requires: "scikit-learn",
        code: code(`
          import numpy as np
          from sklearn.neighbors import LocalOutlierFactor

          rng = np.random.default_rng(0)
          normal = rng.normal(scale=0.4, size=(200, 2))
          local = np.array([[1.2, 1.2], [1.3, 0.9], [0.9, 1.4]])
          X = np.vstack([normal, local])
          lof = LocalOutlierFactor(n_neighbors=20, contamination=0.02)
          pred = lof.fit_predict(X)
          print("flagged", int(np.sum(pred == -1)))
          print("score of last three", np.round(lof.negative_outlier_factor_[-3:], 3))
        `),
      },
    ],
    related: ["isolation-forest", "kde", "dbscan"],
    sources: ["Breunig、Kriegel、Ng、Sander, LOF: identifying density-based local outliers, SIGMOD, 2000。"],
  },
  {
    id: "elliptic-envelope",
    name: "椭圆包络",
    nameEn: "Elliptic Envelope",
    summary: "用稳健估计的均值和协方差画一个马氏距离椭圆，椭圆外的点视为异常。",
    family: "异常检测",
    tasks: ["anomaly"],
    libraries: ["scikit-learn"],
    aliases: ["EllipticEnvelope", "马氏距离", "最小协方差行列式"],
    principle: [
      {
        title: "马氏距离考虑相关和尺度",
        paragraphs: [
          "欧氏距离把各维当成同样重要且互不相关。若两个特征高度相关，沿着相关方向走很远仍是正常的，垂直方向走一点点就异常。马氏距离用协方差的逆来度量：d² = (x − μ)ᵀ Σ⁻¹ (x − μ)。高斯假设下，这个距离的分布已知，可以设阈值。",
          "用全部数据的样本协方差来做这件事会被异常点本身污染：均值被拉过去，协方差被撑大，异常点看起来没那么远。最小协方差行列式（MCD）在多数点里寻找协方差行列式最小的一个子集，用这个子集估计 μ 和 Σ，从而对污染稳健。椭圆包络就是稳健的马氏距离。",
        ],
        formula: {
          tex: String.raw`d^2(x)=(x-\mu)^\top\Sigma^{-1}(x-\mu)`,
          caption: "μ 和 Σ 来自 MCD，而不是全部样本的矩。",
        },
      },
      {
        title: "椭圆假设是硬的",
        paragraphs: [
          "等高线是椭圆。月牙、环、多团数据不适合：一个椭圆要么包不住，要么把中间的空洞也当成正常。多团数据应先用混合模型，或对每一团单独做椭圆。维数接近样本数时协方差不可逆，必须降维或加强正则。",
          "contamination 是假定的污染比例，MCD 用它决定子集大小，不只是最后的阈值。设得比真实污染小，异常会进入协方差；设得太大，正常点被丢掉，椭圆过小。",
        ],
      },
      {
        title: "和 One-Class SVM 的选择",
        paragraphs: [
          "数据看起来单团、近似椭圆、维数不高，椭圆包络快且可解释。边界弯曲、只有正常样本、不相信椭圆，用 One-Class SVM 或密度估计。不要因为马氏距离是经典统计量，就在明显多峰的数据上用它。",
        ],
      },
    ],
    pros: ["考虑相关，比欧氏距离合理。", "MCD 对一定比例的污染稳健。", "椭圆可解释，阈值对应距离。"],
    cons: ["只适合单团椭圆。", "维数高时协方差不稳。", "contamination 参与估计本身，不是无关的阈值。"],
    pitfalls: [
      { title: "多团数据用一个椭圆", detail: "两团会被一个又大又斜的椭圆包住，中间的点反而更像内点。先看散点或先聚类。" },
      { title: "污染比例未知却把 contamination 设成 0.01", detail: "子集会纳入异常，距离被压扁。用一组比例看哪些点始终在外面。" },
    ],
    knobs: [
      { name: "contamination", hint: "假定的异常比例，影响 MCD 子集大小。不确定时做敏感性检查。" },
      { name: "support_fraction", hint: "估计协方差时保留的点数比例。越小越稳健，方差越大。" },
    ],
    python: [
      {
        filename: "elliptic_envelope.py",
        caption: "相关的二维高斯加上远处的点。预测 -1 为椭圆外。",
        requires: "scikit-learn",
        code: code(`
          import numpy as np
          from sklearn.covariance import EllipticEnvelope

          rng = np.random.default_rng(0)
          cov = np.array([[1.0, 0.8], [0.8, 1.0]])
          X = rng.multivariate_normal([0, 0], cov, size=200)
          out = rng.uniform(-6, 6, size=(12, 2))
          data = np.vstack([X, out])
          pred = EllipticEnvelope(contamination=0.05, random_state=0).fit_predict(data)
          print("flagged", int(np.sum(pred == -1)))
        `),
      },
    ],
    related: ["kde", "one-class-svm", "gmm"],
    sources: ["Rousseeuw 与 Van Driessen, A fast algorithm for the minimum covariance determinant estimator, Technometrics, 1999。"],
  },
  {
    id: "kde",
    name: "核密度估计",
    nameEn: "Kernel Density Estimation",
    summary: "在每个样本上放一个核，把它们平均成一条光滑的密度，带宽决定光滑程度。",
    family: "密度估计",
    tasks: ["anomaly", "probabilistic"],
    libraries: ["scikit-learn"],
    aliases: ["KDE", "核密度", "Parzen"],
    principle: [
      {
        title: "直方图的光滑版本",
        paragraphs: [
          "直方图的密度取决于箱子边界。核密度估计把每个样本贡献一个以自己为中心的核，通常是高斯，再除以样本数和带宽。带宽 h 小，密度跟着每个点走，方差大；h 大，密度过于平滑，偏差大，该有的峰被抹掉。这是偏差-方差，不是一个可以靠训练损失调掉的参数，因为把 h 收到零，训练似然会无限好。",
          "交叉验证可以最大化留出点的对数密度，用来选 h。高维时，即使用最优带宽，收敛也很慢，需要的样本随维数指数增长。KDE 是低维工具：一维、二维，或先降维之后的空间。",
        ],
        formula: {
          tex: String.raw`\hat p(x)=\frac{1}{nh}\sum_{i=1}^{n}K\Big(\frac{x-x_i}{h}\Big)`,
          caption: "一维写法。多维时 h 可以是各维共用的标量，或一个带宽矩阵。",
        },
      },
      {
        title: "用低密度做异常",
        paragraphs: [
          "密度低的地方是异常的一种定义，和「离均值远」不同：多峰分布的两个峰之间密度低，但欧氏距离未必极端。阈值用正常验证集的密度分位数。训练若混入大量异常，核会在异常处也堆出密度。",
          "sklearn 的 score_samples 返回对数密度。比较不同带宽下的对数密度数值没有意义，带宽改变了归一化。先选定带宽，再定阈值。",
        ],
      },
      {
        title: "和混合模型、直方图",
        paragraphs: [
          "高斯混合用少数成分，参数少，高维比 KDE 现实，但峰的形状被高斯限制。KDE 的成分数等于样本数，形状灵活，外推时密度很快掉到接近零，这通常是诚实的：远处没有数据。直方图便宜但边界随意。一维探索先画 KDE，再决定要不要参数模型。",
        ],
      },
    ],
    pros: ["几乎不假设峰的个数和形状。", "一维、二维上是最好的探索工具之一。", "对数密度可以直接当异常分数。"],
    cons: ["高维样本需求不可接受。", "带宽不能靠训练似然选择。", "预测要看全部训练点，成本 O(n)。"],
    pitfalls: [
      { title: "各维不缩放就用一个标量带宽", detail: "某一列的数值范围会决定核看起来有多宽。先标准化，或给每维单独的带宽。" },
      { title: "用训练对数似然挑选最小带宽", detail: "带宽趋近零时每个训练点的密度趋近无穷。必须用留出样本。" },
    ],
    knobs: [
      { name: "bandwidth", hint: "核宽。用留出对数密度选。可视化时也可以故意画宽窄两档。" },
      { name: "kernel", hint: "高斯最常用。选择对结果的影响通常小于带宽。" },
    ],
    python: [
      {
        filename: "kde.py",
        caption: "一维双峰。带宽 0.3。score_samples 是对数密度，越低越不像训练分布。",
        requires: "scikit-learn",
        code: code(`
          import numpy as np
          from sklearn.neighbors import KernelDensity

          rng = np.random.default_rng(0)
          x = np.concatenate([rng.normal(-2, 0.4, 150), rng.normal(2, 0.4, 150)])
          kde = KernelDensity(kernel="gaussian", bandwidth=0.3).fit(x.reshape(-1, 1))
          grid = np.linspace(-5, 5, 9).reshape(-1, 1)
          print(np.round(kde.score_samples(grid), 2))
        `),
      },
    ],
    related: ["gmm", "lof", "mean-shift"],
    sources: ["Parzen, On estimation of a probability density function, Annals of Mathematical Statistics, 1962。"],
  },
  {
    id: "topic-lda",
    name: "潜在狄利克雷分配",
    nameEn: "Latent Dirichlet Allocation",
    summary: "把每篇文档看成若干主题的混合，每个主题是词表上的一个分布。这不是线性判别分析。",
    family: "主题模型",
    tasks: ["nlp", "probabilistic"],
    libraries: ["scikit-learn"],
    aliases: ["主题模型", "LDA", "Latent Dirichlet Allocation"],
    principle: [
      {
        title: "两层离散混合",
        paragraphs: [
          "一篇文档先从狄利克雷分布抽出主题比例 θ。每个词先按 θ 抽一个主题，再按这个主题的词分布抽词。主题是共享的，文档只是混合比例不同。狄利克雷先验让比例稀疏：一篇文档通常只用少数主题，一个主题通常只突出少数词。",
          "缩写 LDA 也指数理统计里的线性判别分析。两者不要互相 import。主题模型在 sklearn 里是 LatentDirichletAllocation，输入必须是非负计数，不要用已中心化或含负数的 TF-IDF 硬塞，虽然有人这样做且有时能看，但生成假设已经破了。",
        ],
        formula: {
          tex: String.raw`\theta_d\sim\mathrm{Dir}(\alpha),\quad z_{dn}\sim\mathrm{Cat}(\theta_d),\quad w_{dn}\sim\mathrm{Cat}(\beta_{z_{dn}})`,
          caption: "β_k 是第 k 个主题的词分布。推理常用变分或吉布斯采样，不是最大似然闭式。",
        },
      },
      {
        title: "推理是近似的",
        paragraphs: [
          "后验没有闭式。变分推断给出一个可优化的下界，吉布斯采样对每个词的主题做条件抽样。两种近似的主题词不会完全一样。主题个数 K 是人定的。困惑度可以比较 K，但困惑度低的模型主题不一定好读。人工看每个主题的高频词，仍然是必要的检查。",
          "短文本里词太少，文档级的 θ 估不准。可以换成假设整条短文本只有一个主题，或把同一用户的文本拼起来。停用词和极高频词会占领所有主题，要先去掉。",
        ],
      },
      {
        title: "主题不是类别",
        paragraphs: [
          "主题是可重叠的软标签。把 argmax 主题当成文档类别，会丢掉混合，也没有和人工类别对齐的保证。若下游是分类，主题比例可以当特征，但是要在训练文档上 fit，再 transform 测试文档。",
        ],
      },
    ],
    pros: ["混合主题比「一篇文档一个类」贴近很多语料。", "词分布可以直接给人读。", "生成模型，有困惑度可比较。"],
    cons: ["K 和先验影响可读性，困惑度不是唯一标准。", "短文本上文档比例不稳定。", "近似推理，重复运行主题会换次序、换内容。"],
    pitfalls: [
      { title: "用 TF-IDF 负数或已标准化矩阵", detail: "多项式主题模型要非负计数。预处理若产生负数，算法的假设不再成立。" },
      { title: "按主题编号比较两次运行", detail: "主题是可交换的。比较前要按词分布做匹配，不能说「主题 3 变了」。" },
    ],
    knobs: [
      { name: "n_components", hint: "主题数。结合困惑度和高频词是否可命名。" },
      { name: "doc_topic_prior 与 topic_word_prior", hint: "越小越稀疏。稀疏过头时主题变成单个高频词。" },
    ],
    python: [
      {
        filename: "topic_lda.py",
        caption: "四篇极短的计数文档，两个主题。真实语料要先做 CountVectorizer，并去掉停用词。这不是 LinearDiscriminantAnalysis。",
        requires: "scikit-learn",
        code: code(`
          import numpy as np
          from sklearn.decomposition import LatentDirichletAllocation

          X = np.array([
              [4, 4, 0, 0],
              [3, 5, 0, 1],
              [0, 0, 4, 4],
              [1, 0, 5, 3],
          ], dtype=float)
          lda = LatentDirichletAllocation(n_components=2, random_state=0, max_iter=30)
          theta = lda.fit_transform(X)
          print(np.round(theta, 3))
          print(np.round(lda.components_ / lda.components_.sum(axis=1, keepdims=True), 3))
        `),
      },
    ],
    related: ["nmf", "discriminant-analysis", "naive-bayes"],
    sources: ["Blei、Ng、Jordan, Latent Dirichlet allocation, JMLR, 2003。"],
  },
  {
    id: "rbm",
    name: "受限玻尔兹曼机",
    nameEn: "Restricted Boltzmann Machine",
    summary: "一层可见单元和一层隐单元，层间全连、层内无连，用能量定义联合分布。",
    family: "能量模型",
    tasks: ["representation", "probabilistic", "generative"],
    libraries: ["scikit-learn"],
    aliases: ["RBM", "受限玻尔兹曼机", "DBN", "深度信念网络"],
    principle: [
      {
        title: "能量越低概率越高",
        paragraphs: [
          "玻尔兹曼机用能量 E 定义 P(v, h) 正比于 exp(−E)。受限指可见层与隐层之间有连接，层内没有。于是给定一边，另一边的单元条件独立，条件分布是独立的 sigmoid 或高斯。这种条件独立让对比散度可以逐单元采样，训练才变得可行。",
          "伯努利 RBM 的可见单元是 0/1，适合二值特征或把计数二值化。能量是可见单元、隐单元的偏置加上两边的交互项。隐单元的期望可以当作特征，交给逻辑回归。这是 2006 年前后表示学习的一条主线。",
        ],
        formula: {
          tex: String.raw`E(v,h)=-a^\top v-b^\top h-v^\top Wh`,
          caption: "伯努利-伯努利 RBM。概率是 exp(−E) 除以配分函数，配分函数算不全，所以用采样近似梯度。",
        },
      },
      {
        title: "对比散度不是精确最大似然",
        paragraphs: [
          "似然梯度含有模型分布下的期望，需要在能量模型里跑很久的马尔可夫链。对比散度（CD-k）只跑 k 步，通常 k = 1，从数据出发。它有偏，但是便宜，实践中能学到有用的特征。不要把 CD 的损失下降当成似然在上升。",
          "深度信念网络是把若干 RBM 堆起来：下一层 RBM 的可见单元是上一层隐单元的激活，逐层贪心预训练，最后可以接一个判别目标做微调。今天端到端的网络通常更简单也更强。RBM 仍是理解能量模型和逐层预训练的标准例子。",
        ],
      },
      {
        title: "现在还值得学的部分",
        paragraphs: [
          "若目标是二值向量的生成式密度，正流和扩散模型更常用。若目标是理解配分函数、对比散度和条件独立带来的可采样性，RBM 比直接读那些模型更清楚。sklearn 的 BernoulliRBM 适合小规模二值数据，学习率过大很容易发散。",
        ],
      },
    ],
    pros: ["条件独立使一层的采样可以并行。", "隐单元可当作无监督特征。", "堆叠成深度信念网络是历史上一类有效的预训练。"],
    cons: ["配分函数不可算，似然不能直接比较。", "对比散度有偏，训练不稳定。", "表达力和训练便利性不如后来的生成模型。"],
    pitfalls: [
      { title: "学习率沿用逻辑回归的大小", detail: "RBM 的对比散度对学习率敏感，0.01 到 0.1 的量级都要试，过大则权重爆炸。" },
      { title: "把重构误差当成似然", detail: "重构可以很好而模型仍把概率质量放错地方。重构只说明自编码式的往返，不是配分函数下的密度。" },
    ],
    knobs: [
      { name: "n_components", hint: "隐单元个数。多于数据里的模式时，对比散度容易拟合噪声。" },
      { name: "learning_rate 与 n_iter", hint: "小学习率、多迭代。监控重构，但不要只靠它选模型。" },
    ],
    python: [
      {
        filename: "rbm.py",
        caption: "二值矩阵上的伯努利 RBM。transform 给出隐单元的激活概率，可接分类器。深度信念网络是多层这样的模型再微调。",
        requires: "scikit-learn",
        code: code(`
          import numpy as np
          from sklearn.neural_network import BernoulliRBM

          rng = np.random.default_rng(0)
          X = (rng.random((200, 16)) > 0.7).astype(float)
          X[:, :4] = (rng.random((200, 4)) > 0.3).astype(float)
          rbm = BernoulliRBM(n_components=8, learning_rate=0.05, n_iter=30, random_state=0)
          H = rbm.fit_transform(X)
          print(H.shape, round(float(H.mean()), 3))
        `),
      },
    ],
    related: ["energy-based", "autoencoder", "mlp"],
    sources: ["Hinton, A practical guide to training restricted Boltzmann machines, 2010。深度信念网络：Hinton、Osindero、Teh, 2006。"],
  },
  {
    id: "bayesian-network",
    name: "贝叶斯网络",
    nameEn: "Bayesian Network",
    summary: "用有向无环图写出条件独立，联合分布分解成每个节点给定父节点的局部概率。",
    family: "概率图模型",
    tasks: ["probabilistic"],
    libraries: ["NumPy"],
    aliases: ["贝叶斯网", "信念网络", "Bayesian network"],
    principle: [
      {
        title: "图就是分解",
        paragraphs: [
          "每个节点是一个随机变量，有向边表示直接依赖。图必须无环。联合分布写成每个节点在父节点条件下的概率的乘积。没有画出的边，就是你断言的条件独立。这个分解既省参数，也告诉你推理时哪些变量可以消掉。",
          "同一条无向路径上的结构不同，独立关系不同。链式和分叉在中间节点被观测后两端独立；对撞结构（两个原因指向同一个结果）在结果未被观测时原因独立，一旦观测到结果，原因变得相关。这就是解释消除。把箭头方向凭感觉画上去，会把独立关系写反。",
        ],
        formula: {
          tex: String.raw`P(x_1,\ldots,x_n)=\prod_i P(x_i\mid \mathrm{Pa}(x_i))`,
          caption: "Pa 表示图上的父节点。没有父节点的节点只乘先验。",
        },
      },
      {
        title: "推理是在分解上求和",
        paragraphs: [
          "已知证据，要某个节点的后验，就把联合里其余变量加掉。变量少时可以枚举，下面的例子就是枚举。变量多时枚举指数爆炸，要用变量消除、信念传播或采样。图里有环（无向意义下）时，信念传播只是近似。",
          "参数可以从专家指定，也可以从完全观测的数据里数条件频率。有隐变量时用 EM。结构本身也可以搜索，但分数高的图不是唯一的，许多图表示同一组独立关系。不要把搜索到的箭头讲成唯一的因果方向，除非另有干预或时间顺序。",
        ],
      },
      {
        title: "和因果图的关系",
        paragraphs: [
          "贝叶斯网络是概率分解。同一张图若被解释成因果图，do 干预才有定义：干预一个节点是砍掉它的入边再设值。只凭观测数据拟合的贝叶斯网络，没有自动获得这个解释。因果问题见因果推断那一页。概率问答（给定症状，疾病的后验）则正是贝叶斯网络的本职。",
        ],
      },
    ],
    pros: ["条件独立写在图上，参数按父节点局部估计。", "小图上的后验可以精确枚举，便于核对。", "解释消除等结构有可检验的概率含义。"],
    cons: ["枚举随变量数指数增长。", "结构学习不唯一，箭头不等于因果。", "离散节点的条件表随父节点个数指数变大。"],
    pitfalls: [
      { title: "观测到结果后仍认为原因互相独立", detail: "对撞结构在结果被观测后产生相关。漏掉这一点会算错解释。" },
      { title: "用观测拟合的箭头做干预预测", detail: "P(y | x) 和 P(y | do(x)) 不同。没有因果假设就不要改系统。" },
    ],
    knobs: [
      { name: "图结构", hint: "先写必须有的边和必须没有的边。不要从全连接开始删。" },
      { name: "条件表的平滑", hint: "父节点组合在数据里没出现过时，概率表会出现零。加伪计数。" },
    ],
    python: [
      {
        filename: "bayes_net.py",
        caption: "雨影响洒水器和草地湿，洒水器也影响草地湿。枚举 P(下雨 | 草地湿)。小图才可以这样穷举。",
        requires: "NumPy",
        code: code(`
          import numpy as np

          p_rain = np.array([0.8, 0.2])
          p_sprinkler = np.array([[0.4, 0.6], [0.01, 0.99]])
          p_wet = np.array([
              [[0.99, 0.01], [0.2, 0.8]],
              [[0.8, 0.2], [0.0, 1.0]],
          ])
          joint = np.zeros((2, 2, 2))
          for r in (0, 1):
              for s in (0, 1):
                  for w in (0, 1):
                      joint[r, s, w] = p_rain[r] * p_sprinkler[r, s] * p_wet[r, s, w]
          wet = joint[:, :, 1].sum()
          post_rain = joint[1, :, 1].sum() / wet
          print("P(rain=1 | wet=1)", round(float(post_rain), 3))
        `),
      },
    ],
    related: ["naive-bayes", "hmm", "causal-inference"],
    sources: ["Pearl, Probabilistic Reasoning in Intelligent Systems, 1988。Koller 与 Friedman, Probabilistic Graphical Models, 2009。"],
  },
  {
    id: "em-algorithm",
    name: "期望最大化",
    nameEn: "Expectation-Maximization",
    summary: "有隐变量时，用当前参数下的后验填上隐变量，再最大化完整数据似然，交替进行。",
    family: "推断",
    tasks: ["probabilistic"],
    libraries: ["NumPy"],
    aliases: ["EM", "期望最大化"],
    principle: [
      {
        title: "缺了隐变量就没有闭式",
        paragraphs: [
          "高斯混合的成分编号、HMM 的状态、缺失的标签，都让观测的边际似然变成「对隐变量求和之后再取对数」。对数外面有求和，导数不好解。EM 不直接啃这个边际，而构造一个下界：用任意分布 q 表示隐变量，边际对数似然等于这个下界加上 q 与真实后验的 KL。KL 非负，所以下界始终不超过似然。",
          "E 步把 q 设成当前参数下的真实后验，下界碰到似然。M 步在 q 固定时最大化下界，也就是用后验当权重，最大化完整数据的期望对数似然。于是观测似然单调不下降。单调不等于找到全局最优，下界的山头有很多座。",
        ],
        formula: {
          tex: String.raw`\log p(x\mid\theta)\ge \mathbb{E}_q[\log p(x,z\mid\theta)]-\mathbb{E}_q[\log q(z)]`,
          caption: "右边是证据下界。E 步选择 q，M 步更新 θ。",
        },
      },
      {
        title: "它出现在哪些模型里",
        paragraphs: [
          "高斯混合的责任度就是 E 步，加权的均值和协方差是 M 步。HMM 的前向-后向是 E 步，转移和发射的重估计是 M 步，合称 Baum-Welch。缺失数据的指数族、某些混合回归，也是同一模式。VAE 可以看成用神经网络近似的、每步都不把 q 设到真实后验的摊还版本，所以它优化的是下界而不是把下界顶满。",
          "下面用一维、两成分的高斯混合把两步写开，不调用 sklearn。目的是看到责任度和更新式，而不是得到一个生产用的聚类器。协方差要设下限，否则一个成分缩到一个点上，似然可以无限大。",
        ],
      },
      {
        title: "停住了不代表对了",
        paragraphs: [
          "似然上升变慢只说明参数不再怎么动。不同初始化要比较最终似然，留下高的那次，并仍可能不是全局最优。标签切换（两个成分对调）不改变似然，比较参数时要先对齐。用 EM 做缺失数据时，缺失机制若不是随机缺失，只对观测做 EM 会有偏。",
        ],
      },
    ],
    pros: ["观测似然单调不下降，调试时有明确的曲线。", "把许多含隐变量的模型收成同一套两步。", "指数族里 M 步常常有闭式。"],
    cons: ["只有局部最优。", "奇异点：成分方差可以缩到零。", "E 步若不能精确计算，算法就不再是经典 EM。"],
    pitfalls: [
      { title: "不设方差下限", detail: "一个成分只解释一个点时，高斯似然无界。给方差加地板，或用先验。" },
      { title: "一次初始化的参数就拿去解释", detail: "至少重启多次，按似然挑选，并记住成分编号可以互换。" },
    ],
    knobs: [
      { name: "初始化", hint: "均值的起点决定会掉进哪个局部最优。可以用随机子集或 k-means。" },
      { name: "方差地板", hint: "防止成分退化。地板相对数据尺度来定，不要用一个绝对的 1e-6 套所有单位。" },
    ],
    python: [
      {
        filename: "em_1d.py",
        caption: "一维两高斯的 EM。责任度是 E 步，加权均值和方差是 M 步。方差加上小地板。",
        requires: "NumPy",
        code: code(`
          import numpy as np

          rng = np.random.default_rng(0)
          x = np.concatenate([rng.normal(-2, 0.5, 80), rng.normal(2, 0.6, 80)])
          mu = np.array([-1.0, 1.0])
          var = np.array([1.0, 1.0])
          pi = np.array([0.5, 0.5])
          for _ in range(30):
              log_comp = -0.5 * np.log(2 * np.pi * var) - 0.5 * (x[:, None] - mu) ** 2 / var
              log_comp += np.log(pi)
              log_norm = np.logaddexp(log_comp[:, 0], log_comp[:, 1])
              resp = np.exp(log_comp - log_norm[:, None])
              nk = resp.sum(axis=0) + 1e-8
              pi = nk / nk.sum()
              mu = (resp * x[:, None]).sum(axis=0) / nk
              var = (resp * (x[:, None] - mu) ** 2).sum(axis=0) / nk + 1e-3
          print("mu", np.round(mu, 3), "var", np.round(var, 3), "pi", np.round(pi, 3))
        `),
      },
    ],
    related: ["gmm", "hmm", "vae"],
    sources: ["Dempster、Laird、Rubin, Maximum likelihood from incomplete data via the EM algorithm, JRSS-B, 1977。"],
  },
  {
    id: "kalman",
    name: "卡尔曼滤波",
    nameEn: "Kalman Filter",
    summary: "线性高斯状态空间里，用预测和观测按方差加权，递归更新状态的均值和协方差。",
    family: "状态空间",
    tasks: ["timeseries", "probabilistic"],
    libraries: ["NumPy"],
    aliases: ["Kalman", "卡尔曼", "粒子滤波"],
    principle: [
      {
        title: "预测一步，再用观测修正",
        paragraphs: [
          "状态 x_t 自己看不见，按线性高斯转移：x_t = A x_{t-1} + 噪声，噪声协方差 Q。观测 z_t = H x_t + 噪声，协方差 R。卡尔曼滤波在每一步保持状态的高斯信念，均值和协方差就够了。预测用转移把均值和协方差推到下一时刻，协方差加上 Q。更新把预测和观测按精度加权：观测越准（R 越小），卡尔曼增益越把结果拉向观测。",
          "这是精确的贝叶斯推断，不是近似，但只在线性和高斯下精确。非线性运动要用扩展卡尔曼（把 f 线性化）或无迹卡尔曼（用采样点传播方差）。噪声非高斯、状态是多峰时，这两种也会失败。",
        ],
        formula: {
          tex: String.raw`K_t=P^-H^\top(HP^-H^\top+R)^{-1},\quad \hat x=x^-+K_t(z-Hx^-)`,
          caption: "P⁻ 是预测协方差。增益 K 在预测不确定、观测可信时变大。",
        },
      },
      {
        title: "粒子滤波是非高斯的替代",
        paragraphs: [
          "粒子滤波用一群带权重的样本表示状态分布。预测时按转移给每个粒子加噪声，更新时按观测似然改权重，权重退化后要重采样。它能表示多峰，代价是粒子数要随维数增加，否则很快退化到少数粒子。线性高斯问题用粒子滤波是浪费，卡尔曼已经精确。",
          "平滑和滤波不同。滤波只用到当前及过去的观测，可以在线跑。平滑再用未来观测回头修正过去的状态，适合离线轨迹，不适合实时控制。",
        ],
      },
      {
        title: "Q 和 R 是模型",
        paragraphs: [
          "过程噪声 Q 太小，滤波器过度相信运动模型，观测拉不动它，滞后。Q 太大，状态跟着观测的每一个抖动走。R 是传感器噪声。这两个矩阵经常需要用一段标定数据估计，而不是按感觉填单位阵。状态若漏了速度或偏差，再调 Q、R 也补不回错误的 A 和 H。",
        ],
      },
    ],
    pros: ["线性高斯下精确且只需常数内存。", "增益有明确含义：信预测还是信观测。", "扩展到非线性有标准的近似路线。"],
    cons: ["离开线性和高斯就不再精确。", "Q、R 设错会滞后或乱跳。", "粒子滤波能处理的状态维数有限。"],
    pitfalls: [
      { title: "用未来观测做在线滤波", detail: "平滑用了未来。部署时只能用当前及过去，否则延迟指标是假的。" },
      { title: "初始协方差设成零", detail: "滤波器会永远忽略观测，因为自己已经「完全确定」。初始不确定时 P 要大。" },
    ],
    knobs: [
      { name: "Q", hint: "过程噪声。模型不准或机动多，就加大。" },
      { name: "R", hint: "观测噪声。传感器越吵越大。两者的比值决定增益。" },
    ],
    python: [
      {
        filename: "kalman_rw.py",
        caption: "标量随机游走，观测带噪声。这是 A = 1、H = 1 的卡尔曼滤波。粒子滤波用于这个例子是不必要的。",
        requires: "NumPy",
        code: code(`
          import numpy as np

          rng = np.random.default_rng(0)
          true = np.cumsum(rng.normal(scale=0.2, size=50))
          z = true + rng.normal(scale=0.5, size=50)
          x, P, Q, R = 0.0, 1.0, 0.04, 0.25
          est = []
          for obs in z:
              P = P + Q
              K = P / (P + R)
              x = x + K * (obs - x)
              P = (1 - K) * P
              est.append(x)
          est = np.array(est)
          print("RMSE", round(float(np.mean((est - true) ** 2) ** 0.5), 3))
        `),
      },
    ],
    related: ["hmm", "gaussian-process", "deep-forecast"],
    sources: ["Kalman, A new approach to linear filtering and prediction problems, 1960。粒子滤波的入门见 Doucet、Godsill、Andrieu, 2000。"],
  },
  {
    id: "label-propagation",
    name: "标签传播",
    nameEn: "Label Propagation",
    summary: "在相似图上把少数已标节点的标签扩散到未标节点，使相邻节点的标签尽量一致。",
    family: "半监督",
    tasks: ["classification", "representation"],
    libraries: ["scikit-learn"],
    aliases: ["标签传播", "Label Spreading", "标签扩散"],
    principle: [
      {
        title: "相似的点应有相似的标签",
        paragraphs: [
          "大量样本没有标签，少数有。若特征空间里靠近的点倾向于同类，就可以建一个相似图，让标签沿边传播。标签传播把已标点的标签夹住（或软夹住），未标点的标签是邻居标签的加权平均，迭代到不动点。解等价于图上的调和函数。",
          "标签扩散（label spreading）在这个目标上加一项对初始标签的拟合，已标点的标签也可以略微改动，从而对标错的种子更稳。sklearn 里是两个类。相似图用 RBF 或 k 近邻。图错了，传播只会把错误扩散得更远。",
        ],
      },
      {
        title: "类的密度和桥",
        paragraphs: [
          "若两类之间有一条密集的桥，标签会沿桥泄过去，边界处的点被标错。若某一类完全没有种子，它会被别的类的标签淹没，算法不会发明一个新类。所以种子要覆盖你关心的每一类，并且不要只采在类的边缘。",
          "特征缩放和核宽度决定谁和谁相邻。不缩放时，传播只沿数值最大的那一维发生。",
        ],
      },
      {
        title: "它不是图神经网络的替代品",
        paragraphs: [
          "标签传播不学习特征变换，只在给定的相似图上扩散。图很大、特征需要从原始数据里学，用 GCN 或 GraphSAGE，并注意切分。数据是普通表格、无标签很多、相似图还算可靠时，标签传播是应先跑的半监督基线，成本远低于神经网络。",
        ],
      },
    ],
    pros: ["只需要少量标签和一张相似图。", "闭式或快速迭代，容易当基线。", "标签扩散对个别标错的种子更稳。"],
    cons: ["不能发现没有种子的新类。", "类间有桥时标签会漏。", "不学习表示，图的质量就是上限。"],
    pitfalls: [
      { title: "未标注点用 0 而不是 -1", detail: "sklearn 规定未标注是 -1。用 0 会把它们当成某一类的种子。" },
      { title: "种子全部来自容易标注的头部类", detail: "尾部类没有种子，传播会把它们分进头部。抽样时按类覆盖。" },
    ],
    knobs: [
      { name: "kernel 与 gamma", hint: "RBF 的宽度。太大则图接近全连接，标签变成全局比例。" },
      { name: "n_neighbors", hint: "k 近邻图的度数。比单一 gamma 往往更好设。" },
    ],
    python: [
      {
        filename: "label_propagation.py",
        caption: "半监督约定：无标签是 -1。这里只保留每类 5 个标签，其余交给传播。",
        requires: "scikit-learn",
        code: code(`
          import numpy as np
          from sklearn.datasets import make_classification
          from sklearn.semi_supervised import LabelPropagation

          X, y = make_classification(n_samples=200, n_features=4, n_informative=3, n_redundant=0, random_state=0)
          y = y.astype(int)
          rng = np.random.default_rng(0)
          unlabeled = np.ones(len(y), dtype=bool)
          for c in (0, 1):
              idx = np.flatnonzero(y == c)
              keep = rng.choice(idx, size=5, replace=False)
              unlabeled[keep] = False
          y_semi = y.copy()
          y_semi[unlabeled] = -1
          pred = LabelPropagation(kernel="knn", n_neighbors=7).fit(X, y_semi).transduction_
          acc = (pred[unlabeled] == y[unlabeled]).mean()
          print("unlabeled acc", round(float(acc), 3))
        `),
      },
    ],
    related: ["self-training", "gcn", "knn"],
    sources: ["Zhu 与 Ghahramani, Learning from labeled and unlabeled data with label propagation, 2002。"],
  },
  {
    id: "self-training",
    name: "自训练",
    nameEn: "Self-Training",
    summary: "用已标数据训一个模型，把高置信的未标样本当成伪标签加回去，再训练。",
    family: "半监督",
    tasks: ["classification", "representation"],
    libraries: ["scikit-learn"],
    aliases: ["自训练", "伪标签", "pseudo-label", "Self-Training"],
    principle: [
      {
        title: "置信度高的预测被当成真标签",
        paragraphs: [
          "自训练从一个只在已标数据上拟合的模型出发。对未标样本预测，超过阈值的样本连同预测类别加入训练集，重新拟合，可以重复几轮。伪标签没有新的信息来源，它只是把模型自己的决定写回数据。阈值高，加入的点少但较干净；阈值低，噪声标签很快污染下一轮。",
          "它和标签传播不同：不建图，任何能输出概率的分类器都能用。这也是风险：若模型在某个区域系统性偏错，高置信恰好是过度自信，伪标签会把偏见放大。校准很差的模型不适合直接拿最大概率当置信度。",
        ],
      },
      {
        title: "和伪标签训练的关系",
        paragraphs: [
          "深度学习里的伪标签通常在每个小批量里对未标样本加一项交叉熵，权重较小，阈值和课程可以随训练变化。原理与自训练相同。FixMatch 一类方法再加上强增强：弱增强产生伪标签，强增强上才计算损失，从而要求模型对增强稳定。没有这个约束时，网络可以记住伪标签里的错。",
          "sklearn 的 SelfTrainingClassifier 把这个循环包在任何一个实现了 predict_proba 的估计器外面。它不会魔法般地变准。若已标数据本身不足以学到边界，伪标签只是在重复一个错的边界。",
        ],
      },
      {
        title: "停止和评估",
        paragraphs: [
          "评估必须用从未参与伪标签的真实标签。用加入伪标签后的训练集准确率没有意义，模型在自己写的标签上当然更「准」。若验证集上某一轮之后变差，就停在上一轮。类别不平衡时，高阈值可能让少数类永远没有伪标签，模型越来越偏向多数类。",
        ],
      },
    ],
    pros: ["不需要相似图，能套在现成分类器上。", "实现就是一个循环，容易检查每轮加入了什么。", "标签极少时可以作为半监督的第一尝试。"],
    cons: ["错误的高置信预测会被放大。", "没有图或增强约束时，信息增益有限。", "少数类可能永远跨不过阈值。"],
    pitfalls: [
      { title: "用训练集分数选择阈值", detail: "阈值和停止轮次都要看留出的真实标签。看伪标签训练集只会鼓励更低的阈值。" },
      { title: "概率未校准就设 0.9 阈值", detail: "有的模型最高概率只有 0.6，阈值 0.9 等于不用未标数据；有的模型处处 0.99，阈值等于全收。" },
    ],
    knobs: [
      { name: "threshold", hint: "加入伪标签的概率门槛。从高到低试，用真实验证集停。" },
      { name: "max_iter", hint: "轮数。每一轮都可能把错误写得更深，不必跑很多轮。" },
    ],
    python: [
      {
        filename: "self_training.py",
        caption: "每类 8 个标签，其余标成 -1。基分类器是逻辑回归。打印的是未标注位置上与真实标签的吻合，真实标签没有进入训练。",
        requires: "scikit-learn",
        code: code(`
          import numpy as np
          from sklearn.datasets import make_classification
          from sklearn.linear_model import LogisticRegression
          from sklearn.semi_supervised import SelfTrainingClassifier

          X, y = make_classification(n_samples=300, n_features=6, n_informative=3, n_redundant=0, class_sep=1.2, random_state=0)
          y = y.astype(int)
          rng = np.random.default_rng(0)
          mask = np.ones(len(y), dtype=bool)
          for c in (0, 1):
              keep = rng.choice(np.flatnonzero(y == c), size=8, replace=False)
              mask[keep] = False
          y_semi = y.copy()
          y_semi[mask] = -1
          clf = SelfTrainingClassifier(LogisticRegression(max_iter=400), threshold=0.75, max_iter=5)
          clf.fit(X, y_semi)
          pred = clf.predict(X)
          print("unlabeled acc", round(float((pred[mask] == y[mask]).mean()), 3))
        `),
      },
    ],
    related: ["label-propagation", "logistic-regression", "active-learning"],
    sources: ["Scudder, Probability of error of some adaptive pattern-recognition machines, IEEE Trans. IT, 1965，是早期自训练。伪标签：Lee, Pseudo-label, 2013。"],
  },
  {
    id: "active-learning",
    name: "主动学习",
    nameEn: "Active Learning",
    summary: "模型挑选最没把握的样本交给人标注，而不是随机标注，从而用更少的标签达到同样的效果。",
    family: "半监督",
    tasks: ["classification"],
    libraries: ["scikit-learn"],
    aliases: ["主动学习", "不确定性采样", "uncertainty sampling"],
    principle: [
      {
        title: "标注预算花在边界上",
        paragraphs: [
          "随机抽样本标注，很多点模型本来就会，标签是浪费。主动学习每次拟合当前模型，按某种获取函数给未标样本打分，只把分数最高的一批交给人。不确定性采样用预测熵，或二分类里概率最接近 0.5 的点。这些点通常靠近当前边界。",
          "只问边界会有偏差：模型若已经错了，它会一直在错误边界附近问，忽略远处的另一团。按密度加权、按委员会分歧（query-by-committee）、或期望模型改变，是用来对抗这个偏差的获取函数。没有一种在所有数据上都最好。",
        ],
      },
      {
        title: "循环必须含得住评估",
        paragraphs: [
          "模拟主动学习时，池子里的标签其实已知，只是先藏起来，被问到才揭示。这可以比较策略和随机采样的学习曲线。真实部署时，问出去的标签才是新信息，评估要用一条不参与选择的固定测试集。用被问过的点评估，会偏向模型已经看过的区域。",
          "批次不能只取分数最高的前 k 个，它们往往是邻居，信息重复。需要多样性：聚类后每簇问一个，或用次模函数。问的速度若高于重训练的速度，获取函数是过时模型的不确定性。",
        ],
      },
      {
        title: "它不创造标签所没有的信息",
        paragraphs: [
          "主动学习省的是标注次数，不是问题难度。若特征里没有信号，问再聪明也只是更高效地确认「学不会」。冷启动时模型是随机的，不确定性没有意义，前几批仍应随机或按多样性覆盖。",
        ],
      },
    ],
    pros: ["同样标签预算下，学习曲线常常优于随机。", "不确定性采样只需一个概率模型。", "可以和人工审核流程对齐：人只看模型问的样本。"],
    cons: ["错误边界会被反复追问。", "批次内缺少多样性时，问到的是重复样本。", "获取函数依赖校准，过度自信的模型问错地方。"],
    pitfalls: [
      { title: "用被问过的样本当测试集", detail: "这些点分布在边界上，准确率不能代表全体。测试集要事先划出、永不进入问询池。" },
      { title: "第一轮就按不确定性问", detail: "初始模型没有见过数据时，概率没有排序意义。先随机标注一小批。" },
    ],
    knobs: [
      { name: "获取函数", hint: "熵、最小边际，或委员会投票熵。二分类里接近 0.5 最简单。" },
      { name: "每轮个数", hint: "一次问太多，模型来不及更新；一次问一个，墙钟时间浪费在重训练上。" },
    ],
    python: [
      {
        filename: "active_learning.py",
        caption: "池子里的标签只在被问到时揭示。每轮加入当前概率最接近 0.5 的 5 个点。打印标签数和池外没有单列测试，这里只演示问询循环。",
        requires: "scikit-learn",
        code: code(`
          import numpy as np
          from sklearn.datasets import make_classification
          from sklearn.linear_model import LogisticRegression

          X, y = make_classification(n_samples=300, n_features=6, n_informative=3, n_redundant=0, random_state=0)
          rng = np.random.default_rng(0)
          labeled = set(rng.choice(len(y), size=10, replace=False).tolist())
          for _ in range(6):
              idx = np.array(sorted(labeled))
              clf = LogisticRegression(max_iter=400).fit(X[idx], y[idx])
              pool = np.array([i for i in range(len(y)) if i not in labeled])
              proba = clf.predict_proba(X[pool])[:, 1]
              ask = pool[np.argsort(np.abs(proba - 0.5))[:5]]
              labeled.update(ask.tolist())
          print("labels used", len(labeled))
        `),
      },
    ],
    related: ["self-training", "logistic-regression", "label-propagation"],
    sources: ["Settles, Active learning literature survey, 2009。不确定性采样的早期工作见 Lewis 与 Gale, 1994。"],
  },
  {
    id: "triplet-loss",
    name: "三元组与度量学习",
    nameEn: "Triplet Loss",
    summary: "让同一类的表示靠近、不同类的表示隔开一个间隔，学的是距离而不只是分类边界。",
    family: "表示学习",
    tasks: ["representation", "classification"],
    libraries: ["PyTorch"],
    aliases: ["triplet", "三元组损失", "度量学习", "metric learning"],
    principle: [
      {
        title: "比较的是距离",
        paragraphs: [
          "分类损失只要求正确类的 logit 最大，不要求同类样本在向量空间里聚成一团。检索、人脸验证、少样本识别需要的是距离：同一身份的两张图应比不同身份更近。三元组损失取锚点 a、正样本 p、负样本 n，要求锚到正样本的距离比锚到负样本至少近一个间隔 m。",
          "若负样本本来就很远，损失是零，网络没有梯度。训练要用半难或难的负样本：比正样本远，但还没远出一个间隔。随机三元组里大部分是容易负样本，损失看起来很低，表示却没有学到细差别。",
        ],
        formula: {
          tex: String.raw`\max\big(0,\ \|f(a)-f(p)\|^2-\|f(a)-f(n)\|^2+m\big)`,
          caption: "f 通常再做 L2 归一化，距离才不会靠把所有向量放大来取巧。",
        },
      },
      {
        title: "批内构造三元组",
        paragraphs: [
          "不必预先列出所有三元组。一个批里若每个类有多张图，可以在批内枚举锚和正样本，负样本取批内其他类。批量太小、每类只有一张时，没有正样本。人脸和商品检索的采样要按类组批，而不是完全随机。",
          "度量学习还有对比损失（只看一对）和分类式的代理损失（每个类一个可学习原型）。三元组直接优化检索用的相对距离，代理损失训练更稳、更贵在原型。评估用召回或验证对的真阳率，不要用训练三元组的损失。",
        ],
      },
      {
        title: "和分类头的分工",
        paragraphs: [
          "可以同时加一个分类损失帮助收敛，但部署检索时丢掉分类头，只用嵌入和近邻搜索。嵌入的维度、是否做 L2 归一化，必须和建索引时完全一致。换一种归一化或换距离，之前调好的阈值全部失效，召回数字也不能和旧索引比较。",
        ],
      },
    ],
    pros: ["目标直接是相对距离，适合检索和验证。", "间隔 m 控制类间要分开多少。", "批内采样不必物化全部三元组。"],
    cons: ["容易负样本没有梯度，采样决定成败。", "批的构造比普通分类复杂。", "损失低不等于召回高，要单独评估近邻。"],
    pitfalls: [
      { title: "批内每类只有一个样本", detail: "没有正样本，三元组不存在。按类采样，每类至少两张。" },
      { title: "不做归一化就调间隔", detail: "网络可以把所有向量按比例放大，使平方距离的差任意大。先 L2 归一化，m 才有意义。" },
    ],
    knobs: [
      { name: "margin", hint: "归一化嵌入上常用 0.1 到 0.5。过大则大部分三元组永远违反，优化变硬。" },
      { name: "负样本策略", hint: "半难负样本通常比最难负样本稳，最难的可能是标签噪声。" },
    ],
    python: [
      {
        filename: "triplet_loss.py",
        caption: "PyTorch 的 TripletMarginLoss 默认用欧氏距离。这里的向量已归一化，批内按类成对。",
        requires: "PyTorch",
        code: code(`
          import torch
          import torch.nn.functional as F

          torch.manual_seed(0)
          embed = torch.nn.Linear(8, 4, bias=False)
          opt = torch.optim.Adam(embed.parameters(), lr=1e-2)
          loss_fn = torch.nn.TripletMarginLoss(margin=0.2, p=2)
          x = torch.randn(12, 8)
          for _ in range(40):
              z = F.normalize(embed(x), dim=1)
              loss = loss_fn(z[0:4], z[4:8], z[8:12])
              opt.zero_grad()
              loss.backward()
              opt.step()
          print(round(float(loss.detach()), 3))
        `),
      },
    ],
    related: ["simclr", "knn", "mlp"],
    sources: ["Schroff、Kalenichenko、Philbin, FaceNet: a unified embedding for face recognition and clustering, CVPR, 2015。"],
  },
];
