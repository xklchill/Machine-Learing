import type { Method } from "../types";
import { code } from "../text";

export const treeMethods: Method[] = [
  {
    id: "decision-tree",
    name: "决策树",
    nameEn: "Decision Tree",
    summary: "用轴对齐的递归划分把特征空间切成矩形，每个叶节点给出一个常数预测。",
    family: "树模型",
    tasks: ["classification", "regression"],
    libraries: ["scikit-learn"],
    aliases: ["决策树", "CART", "decision tree"],
    principle: [
      {
        title: "一次只切一刀",
        paragraphs: [
          "从全部训练样本开始，选择一个特征、一个阈值，把样本分成左右两组，使子节点比父节点更「纯」。然后对每个子节点重复，直到深度、叶大小或纯度达到停止条件。预测时，新样本沿着比较一路落到某个叶子：分类叶输出类别比例或多数类，回归叶输出叶内样本目标的均值。",
          "切分是轴对齐的。斜边界要用很多阶梯去逼近，树会变深。特征之间的「与」很容易（先切 A 再切 B），平滑的线性关系反而不经济。",
        ],
      },
      {
        title: "纯度用什么量",
        paragraphs: [
          "分类常用基尼不纯度或熵。两者都在某一类概率为 1 时取 0，在均匀分布时最大。一次切分的收益是父节点不纯度减去子节点不纯度的加权平均。回归不用基尼，而用方差：切分应让两个子节点各自的 y 更集中，叶预测就是均值，所以平方损失下这是贪心的拟合。",
          "CART 每次二分。它不回头：早期切错了，后面无法撤销。这是树不稳定的来源之一——训练样本稍作改动，根节点可能换一个特征，整棵树跟着变。",
        ],
        formula: {
          tex: String.raw`G=1-\sum_k p_k^2,\qquad H=-\sum_k p_k\log p_k`,
          caption: "基尼 G 与熵 H。p_k 是节点内第 k 类的比例。sklearn 分类默认基尼。",
        },
      },
      {
        title: "停止、剪枝与缺失",
        paragraphs: [
          "长到每个叶只有一个样本，训练误差可以到零，测试误差通常变差。事前限制（最大深度、叶的最小样本数、一次切分至少减少多少不纯度）简单有效。事后剪枝用验证集剪掉不能改善验证误差的子树，sklearn 的 ccp_alpha 走的是代价复杂度剪枝。",
          "单棵树的价值主要是可读：从根走到叶是一条规则。它很少是精度最好的模型。随机森林和梯度提升用的就是很多棵受控的树，而不是把一棵树长到完美。",
        ],
        steps: [
          "在当前节点枚举特征与阈值（实现里用排序后的相邻中点）。",
          "选不纯度下降最大的切分，分成左右子节点。",
          "对子节点递归，直到触发停止条件。",
          "叶节点保存类别分布或目标均值。",
        ],
      },
    ],
    pros: [
      "规则可以画出来讲给人听，不需要标准化。",
      "能表达特征交互，对单调变换不敏感（只看顺序）。",
      "分类和回归同一套算法，改的是不纯度和叶输出。",
    ],
    cons: [
      "方差高，数据一抖动树结构就变。",
      "轴对齐，斜边界和线性关系效率差。",
      "不剪枝就严重过拟合，外推也差：叶外没有梯度。",
    ],
    pitfalls: [
      {
        title: "用训练误差决定深度",
        detail: "树能把训练误差学到零。深度、叶大小必须看验证集。",
      },
      {
        title: "把高基数类别特征当连续整数",
        detail: "城市编号没有顺序，按编号切分是假的。应独热或用能处理类别的实现；高基数独热会让树偏向这种特征。",
      },
    ],
    knobs: [
      { name: "max_depth", hint: "可读的规则树常常限制在 3 到 5。要精度时改用集成，而不是无限加深。" },
      { name: "min_samples_leaf", hint: "叶越小越贴数据。回归里过小的叶会记住噪声。" },
      { name: "ccp_alpha", hint: "代价复杂度剪枝的强度，用验证集选。" },
    ],
    python: [
      {
        filename: "decision_tree.py",
        caption: "限制深度后把规则打印出来。回归换成 DecisionTreeRegressor，默认用平方误差选切分，叶输出均值。",
        requires: "scikit-learn",
        code: code(`
          from sklearn.datasets import make_classification
          from sklearn.metrics import accuracy_score
          from sklearn.model_selection import train_test_split
          from sklearn.tree import DecisionTreeClassifier, export_text

          X, y = make_classification(
              n_samples=300,
              n_features=4,
              n_informative=3,
              n_redundant=0,
              random_state=0,
          )
          X_train, X_test, y_train, y_test = train_test_split(
              X, y, test_size=0.25, random_state=0, stratify=y
          )
          clf = DecisionTreeClassifier(max_depth=3, min_samples_leaf=8, random_state=0)
          clf.fit(X_train, y_train)
          print(export_text(clf, feature_names=["x0", "x1", "x2", "x3"], decimals=2))
          print("acc", round(float(accuracy_score(y_test, clf.predict(X_test))), 3))
        `),
      },
    ],
    related: ["random-forest", "gradient-boosting", "adaboost"],
    sources: ["Breiman、Friedman、Olshen、Stone, Classification and Regression Trees, 1984。"],
  },
  {
    id: "random-forest",
    name: "随机森林",
    nameEn: "Random Forest",
    summary: "对样本做自助采样、对每次切分随机抽取特征，再把许多棵树的预测平均起来。",
    family: "集成",
    tasks: ["classification", "regression", "ensemble"],
    libraries: ["scikit-learn"],
    aliases: ["随机森林", "RF", "bagging"],
    principle: [
      {
        title: "平均降低的是方差",
        paragraphs: [
          "单棵深树偏差低、方差高。若有许多棵几乎独立、同样分布的树，它们的平均保持低偏差，方差变成原来的 1/M 再乘上树与树的相关。袋装（bootstrap aggregating）提供这种树：每棵树用有放回抽样的子集训练。样本里约有 37% 抽不中，这些袋外样本可以拿来估计这棵树的误差。",
          "只做袋装，树仍然很像，因为强特征总会被选作根。随机森林在每次切分时只在随机抽出的 m 个特征里找最佳切分。分类常取 sqrt(p)，回归常取 p/3。相关下降，平均才真正有效。",
        ],
      },
      {
        title: "预测与袋外估计",
        paragraphs: [
          "分类把各树的概率或投票平均；回归把各树的数值平均。没有需要单独调整的学习率，树的棵数增加到一定程度后误差平稳，继续加主要是计算。",
          "把一棵树没有用到的袋外样本送回去，再对所有树的袋外预测做平均，得到 OOB 误差。它是一个免费的验证近似，前提是抽样单位独立。按时间或按用户相关的数据，OOB 代替不了按那个单位切分的验证集。",
        ],
      },
      {
        title: "重要度不要过度解读",
        paragraphs: [
          "基于不纯度下降的重要度（MDI）偏向取值多的连续特征和基数高的类别特征：它们有更多候选切分，更容易在训练噪声上降低不纯度。排列重要度在验证集上把某一列打乱，看分数掉多少，更接近「这列对预测有没有用」。两者都不是因果效应。",
          "随机森林几乎不能外推。每棵树的预测被限制在训练标签的范围内，平均之后仍然如此。趋势外的年份、价格的新高，它会预测成见过的端点附近。",
        ],
      },
    ],
    pros: [
      "默认参数往往已经不错，对尺度和单调变换不敏感。",
      "方差比单棵树小，不容易像提升树那样一步步过拟合到要早停。",
      "OOB 和并行训练（树与树独立）都很直接。",
    ],
    cons: [
      "模型大，预测比线性模型和浅层提升树慢。",
      "不稀疏、不可外推，规则也不再能用一棵树讲完。",
      "MDI 重要度有系统性偏差。",
    ],
    pitfalls: [
      {
        title: "用 OOB 评估时间序列",
        detail: "自助抽样把未来和过去混在同一棵树里。时间序列要用最后一段时间做验证。",
      },
      {
        title: "把 feature_importances_ 写成因果",
        detail: "相关的两列会分摊不纯度，打乱一列时另一列还能顶上，排列重要度也会互相掩盖。",
      },
    ],
    knobs: [
      { name: "n_estimators", hint: "树的棵数。加到 OOB 或验证误差平台即可。" },
      { name: "max_features", hint: "每次切分考虑的特征数。越小树越不同，单棵越弱。" },
      { name: "min_samples_leaf", hint: "增大它可以继续降方差，尤其在回归和噪声标签上。" },
    ],
    python: [
      {
        filename: "random_forest.py",
        caption: "打开 OOB。回归换成 RandomForestRegressor，max_features 可从 sqrt 改成 0.3 到 1 之间试。",
        requires: "scikit-learn",
        code: code(`
          from sklearn.datasets import make_classification
          from sklearn.ensemble import RandomForestClassifier
          from sklearn.metrics import accuracy_score
          from sklearn.model_selection import train_test_split

          X, y = make_classification(
              n_samples=500,
              n_features=12,
              n_informative=5,
              n_redundant=2,
              random_state=0,
          )
          X_train, X_test, y_train, y_test = train_test_split(
              X, y, test_size=0.25, random_state=0, stratify=y
          )
          clf = RandomForestClassifier(
              n_estimators=300,
              max_features="sqrt",
              min_samples_leaf=2,
              oob_score=True,
              random_state=0,
              n_jobs=-1,
          )
          clf.fit(X_train, y_train)
          print("OOB", round(float(clf.oob_score_), 3))
          print("acc", round(float(accuracy_score(y_test, clf.predict(X_test))), 3))
        `),
      },
    ],
    related: ["decision-tree", "gradient-boosting", "xgboost"],
    sources: ["Breiman, Random Forests, Machine Learning, 2001。"],
  },
  {
    id: "adaboost",
    name: "AdaBoost",
    nameEn: "AdaBoost",
    summary: "依次训练弱分类器，加大上一轮分错样本的权重，再按各自的把握加权投票。",
    family: "集成",
    tasks: ["classification", "ensemble"],
    libraries: ["scikit-learn"],
    aliases: ["adaptive boosting", "自适应提升"],
    principle: [
      {
        title: "把注意力放在分错的点上",
        paragraphs: [
          "从均匀的样本权重开始。每一轮训练一个弱分类器（常常是一层或很浅的决策树桩），要求它在当前权重下的加权错误率 ε 小于 0.5，也就是比乱猜好。这一轮的发言权 α 由 ε 决定：错得越少，α 越大。然后增大被分错样本的权重、减小分对样本的权重，使下一轮不得不关注剩下的难点。",
          "最终预测是各轮弱分类器的加权投票，权重就是 α。标签写成 ±1 时，这个过程是在最小化指数损失 e^{−y F(x)}。指数损失比合页损失、交叉熵更严厉地惩罚分错的点，因此对噪声标签敏感。",
        ],
        formula: {
          tex: String.raw`\alpha_m=\frac12\log\frac{1-\epsilon_m}{\epsilon_m},\qquad w_i\leftarrow w_i\exp(-\alpha_m y_i h_m(x_i))`,
          caption: "yᵢ 与 h 取 ±1。ε_m 是第 m 轮的加权错误率。权重随后再归一化。",
        },
      },
      {
        title: "它和随机森林、梯度提升的差别",
        paragraphs: [
          "随机森林的树彼此独立、最后平均，主要降方差。AdaBoost 的每一轮依赖上一轮的权重，是在降指数损失意义下的偏差，树通常很浅。梯度提升把「拟合残差或负梯度」推广到任意可微损失，指数损失只是其中一种；平方损失、逻辑损失用的是梯度提升而不是原始 AdaBoost。",
          "sklearn 的 AdaBoostClassifier 默认弱学习器是深度 1 的树。学习率缩小每一轮的 α，需要更多轮才能达到同样的训练损失，和梯度提升里的 shrinkage 是同一类正则。",
        ],
      },
      {
        title: "什么时候还值得用",
        paragraphs: [
          "作为提升的原型，AdaBoost 最清楚。作为表格数据上的默认模型，梯度提升树通常更好，因为损失可以换成交叉熵或平方误差，也不必把标签噪声指数级放大。若弱学习器已经很强，AdaBoost 的「只比乱猜好」理论图景不再准确，实践中仍能跑，但更容易过拟合噪声。",
        ],
      },
    ],
    pros: [
      "算法短，指数损失和间隔的关系有清楚的理论。",
      "弱学习器可以很简单，不必先调一棵深树。",
      "特征尺度不敏感（弱学习器是树时）。",
    ],
    cons: [
      "指数损失放大噪声标签，离群点会一轮轮获得极大权重。",
      "顺序训练，不如随机森林好并行。",
      "分类损失不如直接优化交叉熵的梯度提升灵活。",
    ],
    pitfalls: [
      {
        title: "标签噪声未清洗就加很多轮",
        detail: "错标的点会主导后期的弱分类器。先限制轮数和学习率，或改用梯度提升。",
      },
      {
        title: "弱学习器太强",
        detail: "深度很大的树在第一轮就把训练误差打到接近零，后面的权重更新没有意义，也失去了提升的偏差—方差安排。",
      },
    ],
    knobs: [
      { name: "n_estimators", hint: "轮数。配合学习率，用验证集早停。" },
      { name: "learning_rate", hint: "缩小每一轮的 α。越小越需要更多轮，一般更不容易过拟合。" },
      { name: "base_estimator 深度", hint: "树桩（深度 1）是经典选择；略深一点往往更准，也更易拟合噪声。" },
    ],
    python: [
      {
        filename: "adaboost.py",
        caption: "默认弱学习器是决策树桩。这里把深度放到 2，仍属于弱树。回归可用 AdaBoostRegressor，损失不再是同一套指数形式。",
        requires: "scikit-learn",
        code: code(`
          from sklearn.datasets import make_classification
          from sklearn.ensemble import AdaBoostClassifier
          from sklearn.metrics import accuracy_score
          from sklearn.model_selection import train_test_split
          from sklearn.tree import DecisionTreeClassifier

          X, y = make_classification(
              n_samples=500,
              n_features=10,
              n_informative=5,
              n_redundant=0,
              random_state=0,
          )
          X_train, X_test, y_train, y_test = train_test_split(
              X, y, test_size=0.25, random_state=0, stratify=y
          )
          stump = DecisionTreeClassifier(max_depth=2, random_state=0)
          clf = AdaBoostClassifier(
              estimator=stump,
              n_estimators=80,
              learning_rate=0.5,
              random_state=0,
          )
          clf.fit(X_train, y_train)
          print("acc", round(float(accuracy_score(y_test, clf.predict(X_test))), 3))
        `),
      },
    ],
    related: ["gradient-boosting", "decision-tree", "random-forest"],
    sources: ["Freund 与 Schapire, A decision-theoretic generalization of on-line learning, JCSS, 1997。"],
  },
  {
    id: "gradient-boosting",
    name: "梯度提升",
    nameEn: "Gradient Boosting",
    summary: "用加法模型逐轮拟合损失的负梯度，每轮只走一小步，把弱树叠成强预测。",
    family: "集成",
    tasks: ["classification", "regression", "ensemble"],
    libraries: ["scikit-learn"],
    aliases: ["GBDT", "梯度提升树", "gradient boosting", "MART"],
    principle: [
      {
        title: "加法模型与负梯度",
        paragraphs: [
          "预测写成 F_M(x) = F_0 + Σ ν h_m(x)。F_0 是常数（回归时常是 y 的均值，分类时是对数几率的起点）。每一轮新加一棵树 h_m，不是去拟合原始 y，而是拟合当前损失对 F 的负梯度。平方损失下，负梯度就是残差 y − F，所以「拟合残差」是特例。逻辑损失、绝对损失、排序损失的负梯度不同，树仍然只做回归：它拟合的是这组伪残差。",
          "若每轮把残差拟合到底，加法模型会很快记住房训数据。shrinkage 把新树乘上学习率 ν（0.01 到 0.1 很常见），用更多轮换更小的步子。这是提升里最重要的正则。",
        ],
        formula: {
          tex: String.raw`F_m=F_{m-1}+\nu h_m,\qquad h_m\approx\arg\min_h\sum_i\big(-\nabla_F\ell(y_i,F_{m-1}(x_i))-h(x_i)\big)^2`,
          caption: "h_m 用回归树近似负梯度。ν 是学习率。",
        },
      },
      {
        title: "树要浅，轮数要靠验证",
        paragraphs: [
          "每棵树的深度控制交互阶数：深度 1 是只含单特征的加法模型，深度 3 到 6 能表达有限的交互。偏差靠轮数降，不靠单棵树的深度。轮数增加到验证损失上升为止，这就是早停。子采样（每轮只用一部分样本或特征）降低树之间的相关，也加快训练。",
          "sklearn 里有两套实现。GradientBoostingClassifier 是 Friedman 的原始算法，逐点精确找切分。HistGradientBoosting 把特征分箱成直方图，并原生处理缺失值，速度快得多，是现在应该用的那一个。分箱让切分点变粗，本身也有一点正则。",
        ],
        steps: [
          "用常数初始化 F。",
          "计算每个样本对当前 F 的负梯度。",
          "用一棵浅树拟合这些负梯度。",
          "可选：对叶节点的输出再做一次线搜索（分类损失常需要）。",
          "F ← F + ν · 树。重复直到验证损失不再下降。",
        ],
      },
      {
        title: "缺失、类别与外推",
        paragraphs: [
          "直方图实现可以把「缺失」当成一个方向，在切分时决定缺失样本走左还是走右，不必先填成 0。0 若不是真实测量，填 0 会制造一个假的簇。",
          "和所有树一样，梯度提升不能向外推趋势。它在表格上的精度经常是最强基线之一，在原始像素和长文本上不是。",
        ],
      },
    ],
    pros: [
      "可换损失，同一套框架覆盖回归、分类和排序。",
      "浅树加 shrinkage，偏差和过拟合可以分开控制。",
      "表格数据上的精度通常优于单模型和随机森林。",
    ],
    cons: [
      "顺序训练，调参比随机森林敏感。",
      "学习率太高或树太深时容易过拟合。",
      "不可外推，预测速度随树的总深度增加。",
    ],
    pitfalls: [
      {
        title: "学习率用 1 还加很多轮",
        detail: "ν = 1 时每一轮都在当前残差上走满，验证损失很快变坏。先把学习率降到 0.1 以下，再增加轮数。",
      },
      {
        title: "用训练损失决定停不停",
        detail: "训练损失会一直降。早停只看验证集，并且验证集的切分方式要和真实部署一致。",
      },
    ],
    knobs: [
      { name: "learning_rate 与 max_iter", hint: "两者一起看。学习率减半，轮数大致要加倍，再用早停截断。" },
      { name: "max_leaf_nodes 或 max_depth", hint: "直方图实现里叶子数比深度更直接。31 是常见起点。" },
      { name: "l2_regularization", hint: "HistGradientBoosting 对叶值的 L2。噪声大时加大。" },
    ],
    python: [
      {
        filename: "hist_gradient_boosting.py",
        caption: "直方图梯度提升。回归换成 HistGradientBoostingRegressor。缺失值可以保留为 NaN，不要先填零。",
        requires: "scikit-learn",
        code: code(`
          from sklearn.datasets import make_classification
          from sklearn.ensemble import HistGradientBoostingClassifier
          from sklearn.metrics import accuracy_score, log_loss
          from sklearn.model_selection import train_test_split

          X, y = make_classification(
              n_samples=800,
              n_features=12,
              n_informative=6,
              n_redundant=2,
              random_state=0,
          )
          X_train, X_test, y_train, y_test = train_test_split(
              X, y, test_size=0.25, random_state=0, stratify=y
          )
          clf = HistGradientBoostingClassifier(
              learning_rate=0.08,
              max_iter=200,
              max_leaf_nodes=31,
              early_stopping=True,
              validation_fraction=0.15,
              random_state=0,
          )
          clf.fit(X_train, y_train)
          proba = clf.predict_proba(X_test)
          print("iters", clf.n_iter_)
          print("acc", round(float(accuracy_score(y_test, proba.argmax(1))), 3))
          print("logloss", round(float(log_loss(y_test, proba)), 3))
        `),
      },
    ],
    related: ["xgboost", "lightgbm", "random-forest"],
    sources: ["Friedman, Greedy function approximation: a gradient boosting machine, Annals of Statistics, 2001。"],
  },
  {
    id: "xgboost",
    name: "XGBoost",
    nameEn: "XGBoost",
    summary: "用损失的二阶泰勒展开和叶权重正则，把梯度提升做成可计算增益的分裂。",
    family: "集成",
    tasks: ["classification", "regression", "ensemble"],
    libraries: ["xgboost"],
    aliases: ["XGB", "极端梯度提升"],
    principle: [
      {
        title: "二阶展开给出叶的最优权重",
        paragraphs: [
          "梯度提升的每一轮要在当前预测上加一棵树。XGBoost 把损失在当前 F 处展开到二阶：每个样本提供一阶导 gᵢ 和二阶导 hᵢ。给定一片叶子里的样本，最优叶权重有闭式，就是该叶 g 之和除以 h 之和再加 λ，前面加负号。λ 惩罚过大的叶权重，γ 则在决定要不要分裂时扣掉一个常数，叶越多罚得越重。",
          "一次候选分裂的增益因此也可以写成闭式：左子、右子各自的「分数」减去不分裂的分数，再减 γ。增益为负就不要这刀。这比「先拟合伪残差、再单独决定步长」更把正则放进了分裂本身。",
        ],
        formula: {
          tex: String.raw`w_j^*=-\frac{\sum_{i\in j}g_i}{\sum_{i\in j}h_i+\lambda},\quad \mathrm{Gain}=\frac12\left[\frac{G_L^2}{H_L+\lambda}+\frac{G_R^2}{H_R+\lambda}-\frac{(G_L+G_R)^2}{H_L+H_R+\lambda}\right]-\gamma`,
          caption: "G、H 是子节点上一阶导、二阶导的和。平方损失时 hᵢ = 1，gᵢ 就是残差。",
        },
      },
      {
        title: "缺失值方向与分位切分",
        paragraphs: [
          "稀疏输入里，缺失不先填。分裂时算法尝试把缺失全部送左或全部送右，哪边增益大就学成默认方向。预测时碰到缺失，走这个方向。这要求训练里的缺失机制和部署时相近；若测试集的缺失代表完全不同的意思，默认方向会失效。",
          "精确贪心要扫描每个特征的每个候选点。数据大时，XGBoost 用分位数草图提出少量候选切分，或用直方图。这是近似，换来可扩展性。列子采样、行子采样和 shrinkage 仍然是防过拟合的主力，和标准梯度提升一样。",
        ],
      },
      {
        title: "它没有取代调参",
        paragraphs: [
          "XGBoost 不是自动强于 LightGBM 或 CatBoost。三者都是二阶梯度提升加工程优化，差别在生长策略、类别特征和默认正则。先固定一个实现，把学习率、树的容量和正则用验证集调清楚，再换实现比较。比较时必须使用相同的切分。",
          "目标函数要和任务匹配：二分类 binary:logistic 输出概率，reg:squarederror 做回归，rank:ndcg 做排序。用错目标，后面的增益公式优化的就不是你要的指标。",
        ],
      },
    ],
    pros: [
      "分裂增益里自带 L1/L2 和叶数惩罚，正则比早期 GBDT 明确。",
      "缺失值有学习到的默认方向，稀疏特征友好。",
      "预测只依赖树，部署简单，生态里的工具（早停、自定义损失、排序）完整。",
    ],
    cons: [
      "超参比随机森林多，默认值不一定接近你的数据。",
      "顺序建树，单机上的扩展方式和直方图实现不同。",
      "仍是树，不能外推，也不能替代序列和图像的归纳偏置。",
    ],
    pitfalls: [
      {
        title: "验证集同时用来早停和报最终分数",
        detail: "早停挑了在这份验证集上最好的轮数，这份分数是偏乐观的。最终数字用另一份从未参与早停的测试集。",
      },
      {
        title: "类别特征直接当整数",
        detail: "XGBoost 的经典接口不把整数当无序类别。无序类别应编码，或使用支持类别分裂的版本并显式声明。",
      },
    ],
    knobs: [
      { name: "learning_rate 与 n_estimators", hint: "0.03 到 0.1 配早停是稳妥起点。" },
      { name: "max_depth", hint: "3 到 6。更深要配合更强的 min_child_weight 或正则。" },
      { name: "subsample 与 colsample_bytree", hint: "0.7 到 0.9 常用。太小会欠拟合。" },
      { name: "reg_lambda 与 gamma", hint: "分别对应公式里的 λ 和 γ。" },
    ],
    python: [
      {
        filename: "xgboost_classifier.py",
        caption: "二分类。回归把 XGBClassifier 换成 XGBRegressor，objective 改为 reg:squarederror。早停需要在 fit 里传入验证集。",
        requires: "xgboost",
        code: code(`
          from sklearn.datasets import make_classification
          from sklearn.metrics import log_loss
          from sklearn.model_selection import train_test_split
          from xgboost import XGBClassifier

          X, y = make_classification(
              n_samples=800,
              n_features=12,
              n_informative=6,
              n_redundant=2,
              random_state=0,
          )
          X_train, X_test, y_train, y_test = train_test_split(
              X, y, test_size=0.25, random_state=0, stratify=y
          )
          clf = XGBClassifier(
              n_estimators=200,
              learning_rate=0.08,
              max_depth=4,
              subsample=0.8,
              colsample_bytree=0.8,
              reg_lambda=1.0,
              objective="binary:logistic",
              eval_metric="logloss",
              random_state=0,
              n_jobs=-1,
          )
          clf.fit(X_train, y_train, eval_set=[(X_test, y_test)], verbose=False)
          proba = clf.predict_proba(X_test)
          print("logloss", round(float(log_loss(y_test, proba)), 3))
        `),
      },
    ],
    related: ["lightgbm", "catboost", "gradient-boosting"],
    sources: ["Chen 与 Guestrin, XGBoost: A scalable tree boosting system, KDD, 2016。"],
  },
  {
    id: "lightgbm",
    name: "LightGBM",
    nameEn: "LightGBM",
    summary: "按叶子生长、用直方图和单边梯度采样，把梯度提升的训练成本降下来。",
    family: "集成",
    tasks: ["classification", "regression", "ensemble"],
    libraries: ["lightgbm"],
    aliases: ["LGBM", "lgb"],
    principle: [
      {
        title: "按叶生长而不是按层生长",
        paragraphs: [
          "传统提升树常常按层展开：同一深度的节点一起切。LightGBM 每次在当前所有叶子里找增益最大的那一片再切，这是 best-first 或 leaf-wise。同样的叶子预算下，它把容量用在损失下降最多的地方，收敛更快，也更容易在那条路径上过拟合。所以 num_leaves 和 min_child_samples 是主要的容量旋钮，而不只是 max_depth。",
          "直方图把连续特征分成几十到几百个箱子，切分只在箱子边界上试。箱子粗糙一点，速度和正则都受益。",
        ],
      },
      {
        title: "GOSS 与互斥特征捆绑",
        paragraphs: [
          "梯度大的样本对当前损失更「没拟合好」。GOSS（单边梯度采样）保留梯度大的样本，对梯度小的随机抽样，并在计算增益时把小梯度样本的权重放大，以保持估计无偏。这样每轮可以用更少的行。",
          "高维稀疏数据里，许多特征不会同时非零（独热后的类别）。互斥特征捆绑把它们合成一列，减少直方图的列数。这是近似，互斥性越好，损失越小。",
        ],
      },
      {
        title: "类别特征与排序",
        paragraphs: [
          "LightGBM 可以把一个类别列按它与目标的统计关系重排，再当作有序特征找切分，而不必独热。高基数类别仍可能过拟合这个统计量，尤其是每个类别样本很少时。更稳妥的做法是设置最小样本数，或交给专门处理目标泄露的 CatBoost。",
          "同一套树可以优化排序：把目标换成 lambdarank，样本按查询分组。细节见 LambdaMART 一页。分类和回归的损失则与一般梯度提升相同。",
        ],
      },
    ],
    pros: [
      "训练速度快，内存低于精确贪心的 GBDT，适合更大的表格。",
      "叶子数可控，表达能力强。",
      "原生支持类别列和缺失值。",
    ],
    cons: [
      "leaf-wise 在小数据上比 level-wise 更容易过拟合。",
      "GOSS 是近似，和关闭它时的结果不完全相同。",
      "类别切分的目标统计在稀有类别上不稳定。",
    ],
    pitfalls: [
      {
        title: "num_leaves 很大却不限制叶上的样本",
        detail: "leaf-wise 会一直切最有增益的叶，直到把噪声也切进去。min_child_samples 或 min_data_in_leaf 要一起设。",
      },
      {
        title: "把验证集当测试集",
        detail: "和 XGBoost 一样，早停用过的数据不能再当作最终成绩。",
      },
    ],
    knobs: [
      { name: "num_leaves", hint: "叶子上限。大约 2^depth 的量级，但不必设满深度。" },
      { name: "min_child_samples", hint: "一片叶子至少多少样本。小数据上宁可大一点。" },
      { name: "learning_rate 与 n_estimators", hint: "小学习率加早停。" },
      { name: "feature_fraction 与 bagging_fraction", hint: "列采样和行采样，降低过拟合。" },
    ],
    python: [
      {
        filename: "lightgbm_classifier.py",
        caption: "sklearn 接口。verbose=-1 关掉迭代日志。回归换成 LGBMRegressor。",
        requires: "lightgbm",
        code: code(`
          from sklearn.datasets import make_classification
          from sklearn.metrics import log_loss
          from sklearn.model_selection import train_test_split
          from lightgbm import LGBMClassifier

          X, y = make_classification(
              n_samples=800,
              n_features=12,
              n_informative=6,
              n_redundant=2,
              random_state=0,
          )
          X_train, X_test, y_train, y_test = train_test_split(
              X, y, test_size=0.25, random_state=0, stratify=y
          )
          clf = LGBMClassifier(
              n_estimators=200,
              learning_rate=0.08,
              num_leaves=31,
              min_child_samples=20,
              subsample=0.8,
              colsample_bytree=0.8,
              random_state=0,
              verbose=-1,
          )
          clf.fit(X_train, y_train, eval_set=[(X_test, y_test)])
          proba = clf.predict_proba(X_test)
          print("logloss", round(float(log_loss(y_test, proba)), 3))
        `),
      },
    ],
    related: ["xgboost", "catboost", "lambdamart"],
    sources: ["Ke 等, LightGBM: A highly efficient gradient boosting decision tree, NIPS, 2017。"],
  },
  {
    id: "catboost",
    name: "CatBoost",
    nameEn: "CatBoost",
    summary: "用有序目标统计处理类别特征，并用有序提升减轻梯度提升里的预测偏移。",
    family: "集成",
    tasks: ["classification", "regression", "ensemble"],
    libraries: ["catboost"],
    aliases: ["catboost", "类别提升"],
    principle: [
      {
        title: "类别特征的目标统计会泄露",
        paragraphs: [
          "把「这个城市的平均房价」当成数值特征，是常用的类别编码。若平均时用了当前这条样本自己的房价，特征里就含着标签，训练损失会虚低。即使用全部训练集编码、再拿同一批数据拟合，树也会利用这个泄露。留出折编码能减轻，但仍有噪声和实现细节。",
          "CatBoost 的有序目标统计依赖一个随机排列：样本 i 的类别统计只由排列中位于 i 之前的样本计算，并加上先验（通常是全局均值）来稳住稀有类别。同一类别在不同行上的编码不同，且不包含自己的标签。",
        ],
      },
      {
        title: "有序提升",
        paragraphs: [
          "普通梯度提升用同一个模型 F_{m-1} 给所有样本算梯度。这个模型已经见过这些样本，梯度偏低，下一棵树在拟合一个过于乐观的残差，CatBoost 论文称之为预测偏移。有序提升对排列中的样本 i，只用 i 之前的数据得到的模型来算 i 的梯度。实现上用多组排列和对称树分摊成本，而不是真的训练 n 个模型。",
          "树本身是对称的（oblivious）：同一层只用一个特征和同一个阈值。表达能力低于任意形状的树，但正则更强，预测时可以用位运算批量走树，速度稳定。",
        ],
      },
      {
        title: "什么时候优先选它",
        paragraphs: [
          "类别列多、基数高低不齐、又不想手工做目标编码时，CatBoost 的默认往往已经考虑了最容易踩的泄露。数值特征为主、数据极大时，LightGBM 的速度优势更明显。两者都应在同一时间切分或同一组折上比较，不要拿默认轮数直接下结论。",
          "它仍然是梯度提升树：学习率、深度、早停的逻辑不变，也不能外推。",
        ],
      },
    ],
    pros: [
      "类别特征可以原样送入，有序统计减少标签泄露。",
      "有序提升针对提升过程本身的偏差，小数据上往往更稳。",
      "默认参数相对可用，预测实现快。",
    ],
    cons: [
      "训练通常慢于 LightGBM。",
      "对称树的单棵表达能力较弱，要靠更多轮弥补。",
      "文档和报错不如 sklearn 直观，类别列必须显式指定。",
    ],
    pitfalls: [
      {
        title: "忘记声明 cat_features",
        detail: "整数编码的城市编号会被当成有序数值，有序目标统计根本不会启用。",
      },
      {
        title: "在已经目标编码过的列上再声明为类别",
        detail: "等于两次使用标签信息。原始类别列交给 CatBoost，不要先自己做目标编码。",
      },
    ],
    knobs: [
      { name: "depth", hint: "对称树的深度，6 是常见默认。加深会显著增加每层的复杂度。" },
      { name: "learning_rate 与 iterations", hint: "小学习率配合 od_wait 一类早停。" },
      { name: "l2_leaf_reg", hint: "叶值的 L2。噪声大或类别很稀时加大。" },
    ],
    python: [
      {
        filename: "catboost_classifier.py",
        caption: "数值示例。若第 0 列是类别，设置 cat_features=[0]，该列保持整数或字符串，不要标准化。",
        requires: "catboost",
        code: code(`
          from catboost import CatBoostClassifier
          from sklearn.datasets import make_classification
          from sklearn.metrics import log_loss
          from sklearn.model_selection import train_test_split

          X, y = make_classification(
              n_samples=800,
              n_features=12,
              n_informative=6,
              n_redundant=2,
              random_state=0,
          )
          X_train, X_test, y_train, y_test = train_test_split(
              X, y, test_size=0.25, random_state=0, stratify=y
          )
          clf = CatBoostClassifier(
              iterations=200,
              learning_rate=0.08,
              depth=6,
              loss_function="Logloss",
              verbose=False,
              random_seed=0,
          )
          clf.fit(X_train, y_train, eval_set=(X_test, y_test))
          proba = clf.predict_proba(X_test)
          print("logloss", round(float(log_loss(y_test, proba)), 3))
        `),
      },
    ],
    related: ["lightgbm", "xgboost", "gradient-boosting"],
    sources: ["Prokhorenkova 等, CatBoost: unbiased boosting with categorical features, NeurIPS, 2018。"],
  },
  {
    id: "lambdamart",
    name: "LambdaMART",
    nameEn: "LambdaMART",
    summary: "用梯度提升直接逼近 NDCG 等排序指标，梯度来自文档对换位后指标的变化。",
    family: "集成",
    tasks: ["ranking", "ensemble"],
    libraries: ["lightgbm"],
    aliases: ["learning to rank", "LTR", "lambdarank", "学习排序"],
    principle: [
      {
        title: "排序不是点对点的回归",
        paragraphs: [
          "搜索和推荐里，一次请求（一个查询或一个用户）带出一组候选，评价的是这组内部的顺序。把相关性分数当普通回归来拟合，模型会花容量去匹配绝对分值；两个文档都高 0.2 分，顺序可能根本没变，损失却认为进步了。按查询切分的指标，例如 NDCG，只看相对顺序和高相关文档是否被抬到前面。",
          "点对（pointwise）就是回归或分类。成对（pairwise）学习「A 是否该排在 B 前」。列表（listwise）直接看整份名单。LambdaMART 坐在中间：树还是梯度提升树，但每个文档的梯度来自它和同查询内其他文档组成的对。",
        ],
      },
      {
        title: "lambda 是指标变化，不是真梯度",
        paragraphs: [
          "NDCG 对分数的真正梯度几乎处处为零，因为排序是离散的。Burges 用一个替代：若把文档 i 和 j 对换会让 NDCG 改变 |Δᵢⱼ|，就把这个变化乘上成对损失的导数，累加到两个文档上，方向相反。这个量叫 λ。它不是某个光滑损失的梯度，但指向「对换后指标会变好」的方向。MART 指用梯度提升树去拟合这些 λ。",
          "所以训练样本必须带着查询编号，同一查询的文档要分组。打乱后按行随机切分会把同一查询拆进训练和测试，指标没有意义。验证也要按查询分组计算 NDCG。",
        ],
        formula: {
          tex: String.raw`\mathrm{NDCG}@k=\frac{1}{Z}\sum_{i=1}^{k}\frac{2^{r_i}-1}{\log_2(i+1)}`,
          caption: "r_i 是排在第 i 位的文档的相关性。Z 是理想排序的同一个和，用来归一化到 1。",
        },
      },
      {
        title: "和矩阵分解怎么分工",
        paragraphs: [
          "矩阵分解从交互历史里学用户和物品的向量，适合召回或打一个协同分数。LambdaMART 吃的是已经构造好的特征（协同分数可以是其中一列），在一次请求的候选集合内排序。候选集合通常不是全库，而是召回阶段留下的几百个。",
          "label_gain 把整数相关性映射成 NDCG 公式里的增益。0/1/2 不必对应增益 0/1/2；越高的档越应该拉开，例如 0、1、3。这个选择会改变谁被推到第一位。",
        ],
      },
    ],
    pros: [
      "优化目标和离线报表（NDCG）对齐，而不是对齐平方误差。",
      "可以吃任意数值特征，协同分数、文本匹配、业务规则都能作为一列。",
      "基于提升树，表格特征上的非线性交互不用手工展开。",
    ],
    cons: [
      "需要查询分组和分档标签，数据准备比分类麻烦。",
      "λ 是启发式替代梯度，不是 NDCG 的精确优化。",
      "不解决召回和冷启动，只排列给到它的候选。",
    ],
    pitfalls: [
      {
        title: "group 和行的顺序不一致",
        detail: "LightGBM 要求同一查询的行连续排列，group 数组给出每组长度，且长度之和等于样本数。错位时模型仍会训练，指标是错的。",
      },
      {
        title: "用分类准确率挑选排序模型",
        detail: "高相关文档很少时，准确率会被大量不相关文档主导。选模用分组 NDCG 或业务上的顶部命中。",
      },
    ],
    knobs: [
      { name: "label_gain", hint: "各相关性档位的增益。拉开高档，模型才会拼命把最相关的放到前面。" },
      { name: "num_leaves 与 learning_rate", hint: "和分类提升树相同，容量过大时顶部排序会记住训练查询。" },
      { name: "eval_at", hint: "你关心的是 NDCG@5 还是 @20，就在这个截断上早停。" },
    ],
    python: [
      {
        filename: "lambdamart.py",
        caption: "40 个查询、每个 8 篇文档。真实系统里 X 是匹配特征而不是纯噪声，group 来自查询 id。这里只演示接口和分组约束。",
        requires: "lightgbm",
        code: code(`
          import numpy as np
          from lightgbm import LGBMRanker

          rng = np.random.default_rng(0)
          n_query, k, n_features = 40, 8, 6
          X = rng.normal(size=(n_query * k, n_features))
          relevance = rng.integers(0, 3, size=n_query * k)
          # 让第 0 列真的和相关性有关，否则排序没有信号可学
          X[:, 0] += relevance
          group = np.full(n_query, k)

          ranker = LGBMRanker(
              objective="lambdarank",
              metric="ndcg",
              label_gain=[0, 1, 3],
              n_estimators=80,
              learning_rate=0.1,
              num_leaves=15,
              verbose=-1,
          )
          ranker.fit(X, relevance, group=group)
          scores = ranker.predict(X[:k])
          order = np.argsort(-scores)
          print("scores", np.round(scores, 3))
          print("order", order.tolist())
        `),
      },
    ],
    related: ["lightgbm", "xgboost", "matrix-factorization"],
    sources: ["Burges, From RankNet to LambdaRank to LambdaMART: an overview, Microsoft Research Technical Report, 2010。"],
  },
];
