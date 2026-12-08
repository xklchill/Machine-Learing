import type { Method } from "../types";
import { code } from "../text";

export const supervisedMethods: Method[] = [
  {
    id: "linear-regression",
    name: "线性回归",
    nameEn: "Linear Regression",
    summary: "用特征的线性组合预测连续值，在平方损失下用最小二乘估计系数。",
    family: "线性模型",
    tasks: ["regression"],
    libraries: ["scikit-learn"],
    aliases: ["最小二乘", "OLS", "linear regression"],
    principle: [
      {
        title: "模型在说什么",
        paragraphs: [
          "每个样本是向量 x，预测是各特征的加权和再加截距。权重不随样本改变，所以模型只能表示直线、平面或它们的高维类比。特征可以先做变换再进模型：多项式项、对数、样条，进了模型之后仍然是这些新特征上的线性函数。",
          "若把观测写成 y = wᵀx + b + ε，并且假设噪声独立、同方差、服从高斯，则最大似然估计正好是最小二乘。高斯假设不成立时，最小二乘仍是线性无偏估计里方差最小的那一个（高斯–马尔可夫），但不再自动是最大似然，预测区间也会失真。",
        ],
        formula: {
          tex: String.raw`\hat{w}=\arg\min_w \|Xw-y\|_2^2`,
          caption: "设计矩阵 X 常把常数列吸收进去，截距就成为 w 的一个分量。",
        },
      },
      {
        title: "正规方程与梯度下降",
        paragraphs: [
          "把平方损失对 w 求导并令其为零，得到正规方程。它是一次线性求解，适合特征数不太大、XᵀX 条件数尚可的情况。特征多于样本、或列与列几乎共线时，XᵀX 不可逆或极不稳定，系数会大得没有意义。这时不要硬解，应改用岭回归，或用梯度下降并加上正则。",
          "预测时，第 j 个系数的意思是：其他特征保持不变，该特征增加一个单位，预测值改变多少。单位取决于你有没有标准化。把特征缩放过再读系数，读的是「一个标准差」的影响，不是原始单位。",
        ],
        formula: {
          tex: String.raw`\hat{w}=(X^\top X)^{-1}X^\top y`,
          caption: "正规方程。实现里用 QR 或 SVD 求解，不会真的去求逆矩阵。",
        },
      },
      {
        title: "拟合之后看什么",
        paragraphs: [
          "R² 是「比预测均值好多少」，不是模型为真的证明。残差应大致对称地散在零附近，不该随预测值或某个特征呈喇叭形或弯曲。残差里还能看到弯曲，说明线性假设不够，该加变换或换非线性模型。",
          "线性回归会向训练数据范围之外沿直线延伸。训练里面积都在 40 到 120 平方米，就不要相信它对 400 平方米给出的价格。共线时单个系数方差很大，预测仍可能稳定——要解释系数就换岭回归。",
        ],
      },
    ],
    pros: [
      "系数可以直接对照单位解释，推断和诊断工具完整。",
      "训练和预测都快，是回归任务应先跑通的基线。",
      "在模型正确且噪声高斯时，估计效率高，预测有解析的区间。",
    ],
    cons: [
      "只能表达线性关系，除非你手工构造非线性特征。",
      "对离群点敏感，平方损失会把拟合拉向极端值。",
      "特征共线时系数不稳定，甚至符号翻转。",
    ],
    pitfalls: [
      {
        title: "把相关当成能改的效应",
        detail: "系数是在其他列入模的条件下的偏效应。漏掉混淆变量，或放进了结果的中介，解释都会变。预测可以不管因果，写进报告的「每增加一年教育则收入增加 w」必须另证。",
      },
      {
        title: "泄漏与错误的切分",
        detail: "用全部数据的均值和方差做标准化再切分，验证集会参与预处理。按行随机切分也不能用在时间序列或同一用户的多条记录上。",
      },
    ],
    knobs: [
      { name: "特征变换", hint: "对数、多项式、交互项决定了「线性」落在什么空间里。" },
      { name: "是否标准化", hint: "普通最小二乘不要求标准化也能预测；要比较系数大小时必须标准化。" },
      { name: "损失", hint: "离群点多时把平方损失换成 Huber 或分位数损失，这就是稳健回归，不再是这页的估计。" },
    ],
    python: [
      {
        filename: "linear_regression.py",
        caption: "合成三个线性相关的特征。系数应接近 1.5、-2.0、0.3。这里没有共线，普通最小二乘就够。",
        requires: "scikit-learn",
        code: code(`
          import numpy as np
          from sklearn.linear_model import LinearRegression
          from sklearn.model_selection import train_test_split
          from sklearn.metrics import mean_squared_error, r2_score

          rng = np.random.default_rng(0)
          X = rng.normal(size=(200, 3))
          y = 1.5 * X[:, 0] - 2.0 * X[:, 1] + 0.3 * X[:, 2] + rng.normal(scale=0.4, size=200)

          X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=0)
          model = LinearRegression()
          model.fit(X_train, y_train)
          pred = model.predict(X_test)

          print("coef", np.round(model.coef_, 3), "intercept", round(float(model.intercept_), 3))
          print("RMSE", round(float(mean_squared_error(y_test, pred) ** 0.5), 3))
          print("R2", round(float(r2_score(y_test, pred)), 3))
        `),
      },
    ],
    related: ["ridge", "lasso", "gaussian-process"],
    sources: [
      "高斯–马尔可夫定理与最小二乘的几何见 Hastie、Tibshirani、Friedman《The Elements of Statistical Learning》第 3 章。",
    ],
  },
  {
    id: "logistic-regression",
    name: "逻辑回归",
    nameEn: "Logistic Regression",
    summary: "用 S 型函数把线性得分变成概率，再用交叉熵学习分类边界。",
    family: "线性模型",
    tasks: ["classification"],
    libraries: ["scikit-learn"],
    aliases: ["对数几率回归", "logistic regression", "sigmoid"],
    principle: [
      {
        title: "为什么不用线性回归做分类",
        paragraphs: [
          "类别是 0/1 时，线性回归的输出会落到 [0, 1] 外面，也不能解释成概率。逻辑回归改的是均值的链接：线性部分 z = wᵀx + b 表示对数几率 log(p/(1-p))，再通过 sigmoid 变回概率。决策边界仍是 z = 0 的超平面，所以它是线性分类器；弯曲的是概率，不是边界。",
          "多分类把 sigmoid 换成 softmax，每一类有一组系数，损失仍是交叉熵。各类不是独立训练出来的，因为 softmax 的分母把各类绑在一起。",
        ],
        formula: {
          tex: String.raw`p(y=1\mid x)=\sigma(w^\top x+b),\quad \sigma(z)=\frac{1}{1+e^{-z}}`,
          caption: "对数几率 wᵀx + b 增加 1，几率 p/(1-p) 乘上 e。",
        },
      },
      {
        title: "交叉熵没有正规方程",
        paragraphs: [
          "伯努利分布的负对数似然就是二分类交叉熵。它对 w 没有闭式解，但是凸的：用 L-BFGS、牛顿法或梯度下降都能到全局最优（再加 L2 时严格凸）。梯度是 Xᵀ(p − y)，和线性回归形式一样，只是残差换成了概率残差。",
          "0.5 只是两类代价相同时的阈值。正类很少、漏掉的代价又高时，应在验证集上按业务代价选阈值，而不是改标签的定义。模型输出的概率要另做校准（Platt 缩放或保序回归）才能当成频率来用；未校准的逻辑回归通常比未校准的 SVM、随机森林好，但不是自动校准好。",
        ],
        formula: {
          tex: String.raw`\mathcal{L}=-\sum_i\left[y_i\log p_i+(1-y_i)\log(1-p_i)\right]`,
          caption: "样本独立时的负对数似然。sklearn 默认再加 L2 惩罚。",
        },
      },
      {
        title: "正则是默认配置的一部分",
        paragraphs: [
          "完全不惩罚的逻辑回归在特征可分时系数会走向无穷，概率贴上 0 和 1，数值也不稳定。scikit-learn 默认加 L2，参数 C 是正则强度的倒数：C 越小，系数越缩向 0。这和岭回归的 λ 相反，不要记混。",
          "特征必须标准化，否则正则会不公平地惩罚数值大的列。标准化器要放进 Pipeline，只在训练折上拟合。",
        ],
      },
    ],
    pros: [
      "输出有概率解释，对数几率的系数可以讲成「其他特征不变时，几率乘上多少」。",
      "凸优化，训练稳定，是分类的第一基线。",
      "L2 版本在高维稀疏文本上仍然好用。",
    ],
    cons: [
      "决策边界是超平面，原始特征空间里的弯曲边界需要靠特征或核。",
      "特征强共线时，系数解释和逻辑回归一样不稳，尽管预测还行。",
      "默认的 L2 会缩小系数；和教科书上无正则的推导不是同一个估计。",
    ],
    pitfalls: [
      {
        title: "把准确率当唯一目标",
        detail: "正类只占 1% 时，全猜负类就有 99% 准确率。应看对数损失、PR 曲线或你真正在意的召回。",
      },
      {
        title: "忘记 C 的方向",
        detail: "C 越大正则越弱。网格搜索若只试了 0.01 和 0.1，可能一直停在过强的正则上。",
      },
      {
        title: "概率未校准时做期望决策",
        detail: "下游若把 p 乘上金额，先在验证集上检查可靠性曲线。偏差是系统性的，不是多采样能消掉的方差。",
      },
    ],
    knobs: [
      { name: "C", hint: "L2 强度的倒数。先在对数网格上用验证集选。" },
      { name: "阈值", hint: "分类决策的截断点，按代价选，不必是 0.5。" },
      { name: "class_weight", hint: "类别极不平衡时给少数类更大的损失权重，阈值仍要重选。" },
    ],
    python: [
      {
        filename: "logistic_regression.py",
        caption: "标准化放在 Pipeline 里，避免用测试集的均值。看准确率的同时看对数损失，后者才惩罚烂概率。",
        requires: "scikit-learn",
        code: code(`
          import numpy as np
          from sklearn.datasets import make_classification
          from sklearn.linear_model import LogisticRegression
          from sklearn.metrics import accuracy_score, log_loss
          from sklearn.model_selection import train_test_split
          from sklearn.pipeline import make_pipeline
          from sklearn.preprocessing import StandardScaler

          X, y = make_classification(
              n_samples=400,
              n_features=8,
              n_informative=4,
              n_redundant=0,
              class_sep=2.0,
              random_state=0,
          )
          X_train, X_test, y_train, y_test = train_test_split(
              X, y, test_size=0.25, random_state=0, stratify=y
          )
          clf = make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=500))
          clf.fit(X_train, y_train)
          proba = clf.predict_proba(X_test)
          print("acc", round(float(accuracy_score(y_test, proba.argmax(axis=1))), 3))
          print("logloss", round(float(log_loss(y_test, proba)), 3))
          print("coef", np.round(clf.named_steps["logisticregression"].coef_, 3))
        `),
      },
    ],
    related: ["svm", "naive-bayes", "mlp"],
    sources: ["D. R. Cox, The regression analysis of binary sequences, 1958。交叉熵与正则见 ESL 第 4 章。"],
  },
  {
    id: "ridge",
    name: "岭回归",
    nameEn: "Ridge Regression",
    summary: "在最小二乘上加 L2 惩罚，让共线特征的系数缩小且可解。",
    family: "线性模型",
    tasks: ["regression"],
    libraries: ["scikit-learn"],
    aliases: ["ridge", "L2 正则", "Tikhonov"],
    principle: [
      {
        title: "共线时最小二乘的方差",
        paragraphs: [
          "两个特征几乎是同一件事时，最小二乘可以把一个系数放到很大、另一个放到很小的负数，拟合几乎不变。系数的方差被 XᵀX 的小特征值放大。岭回归在平方损失上加 λ‖w‖²，等价于要求系数不能太大，从而换一点偏差、换来小得多的方差。",
          "贝叶斯视角：若系数的先验是零均值、方差 τ² 的独立高斯，噪声方差是 σ²，则后验众数就是岭估计，λ = σ² / τ²。先验越窄，λ 越大。",
        ],
        formula: {
          tex: String.raw`\hat{w}=\arg\min_w \|Xw-y\|_2^2+\lambda\|w\|_2^2=(X^\top X+\lambda I)^{-1}X^\top y`,
          caption: "闭式解。截距不要放进被惩罚的 w：先中心化 y 和 X，截距等于 y 的均值。",
        },
      },
      {
        title: "它不会选出特征",
        paragraphs: [
          "L2 把系数朝零缩小，但一般不会变成精确的零。相关的一组特征会一起留下，系数分摊解释力。若目标是稀疏，用 Lasso 或弹性网络。",
          "λ 不能用训练误差选：λ = 0 时训练误差最小。用交叉验证或广义交叉验证。sklearn 的 RidgeCV 走的是高效的 GCV 路径。特征必须先标准化，否则数值范围大的列会被罚得更重。",
        ],
      },
      {
        title: "和预测、解释的关系",
        paragraphs: [
          "岭回归改善的是预测和系数的稳定，不是因果识别。偏差是故意引入的：真实系数若确实很大，λ 会把它拉小。报告系数时要说明标准化和 λ。",
          "存在一个沿特征主成分的解释：岭回归按 1 / (sⱼ² + λ) 缩小第 j 个主成分上的系数，小方差方向缩得更厉害。这正是它压制共线的方式。",
        ],
      },
    ],
    pros: [
      "XᵀX + λI 总是可逆（λ > 0），共线数据上也能训练。",
      "有闭式解，交叉验证可以做得很快。",
      "相关特征会共享系数，预测比 Lasso 在这种情况下更稳。",
    ],
    cons: [
      "不做变量选择，模型不会变稀疏。",
      "λ 带来偏差，系数比无偏的最小二乘更接近零。",
      "仍然是线性模型，非线性要靠特征。",
    ],
    pitfalls: [
      {
        title: "忘记标准化",
        detail: "以「元」为单位的收入和以「岁」为单位的年龄放在同一个 L2 里，惩罚的是数字大小而不是重要性。",
      },
      {
        title: "惩罚了截距",
        detail: "截距被拉向零会让所有预测整体偏移。sklearn 的 Ridge 默认 fit_intercept=True，不惩罚截距。",
      },
    ],
    knobs: [
      { name: "alpha", hint: "sklearn 里的名字，就是公式中的 λ。在对数网格上用 RidgeCV 或验证集选择。" },
      { name: "标准化", hint: "用 StandardScaler，并且只在训练集上拟合。" },
    ],
    python: [
      {
        filename: "ridge.py",
        caption: "两列几乎相同，最小二乘的系数会很吵；岭回归把它们缩小到相近的正数。alpha 用 GCV 从候选里选。",
        requires: "scikit-learn",
        code: code(`
          import numpy as np
          from sklearn.linear_model import LinearRegression, RidgeCV
          from sklearn.metrics import mean_squared_error
          from sklearn.model_selection import train_test_split
          from sklearn.pipeline import make_pipeline
          from sklearn.preprocessing import StandardScaler

          rng = np.random.default_rng(0)
          x1 = rng.normal(size=300)
          x2 = x1 + rng.normal(scale=0.02, size=300)
          x3 = rng.normal(size=300)
          X = np.column_stack([x1, x2, x3])
          y = 1.2 * x1 + 0.4 * x3 + rng.normal(scale=0.5, size=300)

          X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=0)
          ols = make_pipeline(StandardScaler(), LinearRegression()).fit(X_train, y_train)
          ridge = make_pipeline(
              StandardScaler(),
              RidgeCV(alphas=np.logspace(-3, 3, 25)),
          ).fit(X_train, y_train)

          print("OLS", np.round(ols.named_steps["linearregression"].coef_, 3))
          print("Ridge", np.round(ridge.named_steps["ridgecv"].coef_, 3), "alpha", ridge.named_steps["ridgecv"].alpha_)
          print("RMSE", round(float(mean_squared_error(y_test, ridge.predict(X_test)) ** 0.5), 3))
        `),
      },
    ],
    related: ["lasso", "elastic-net", "linear-regression"],
    sources: ["Hoerl 与 Kennard, Ridge regression, 1970。贝叶斯等价见 ESL 3.4 节。"],
  },
  {
    id: "lasso",
    name: "Lasso",
    nameEn: "Lasso",
    summary: "用 L1 惩罚把一部分系数正好收到零，从而在回归里做变量选择。",
    family: "线性模型",
    tasks: ["regression"],
    libraries: ["scikit-learn"],
    aliases: ["套索", "L1 正则", "lasso"],
    principle: [
      {
        title: "菱形约束为什么产生零",
        paragraphs: [
          "Lasso 最小化平方损失加 λ‖w‖₁，等价于在一个菱形（高维是交叉多面体）里找损失最小的点。平方损失的等高线是椭圆，椭圆扩大时往往先碰到菱形的角，角上某些坐标是 0。L2 的约束是圆，切点一般在坐标都不为零的地方。这是几何原因，不是优化器碰巧算出来的。",
          "对应的贝叶斯先验是独立的拉普拉斯分布：比高斯更尖、尾巴更重，所以后验众数可以落在零上。",
        ],
        formula: {
          tex: String.raw`\hat{w}=\arg\min_w \frac{1}{2n}\|Xw-y\|_2^2+\lambda\|w\|_1`,
          caption: "L1 在 0 处不可导，没有像岭回归那样的单一闭式解。",
        },
      },
      {
        title: "怎么算",
        paragraphs: [
          "设计矩阵正交时，Lasso 就是对最小二乘系数做软阈值：绝对值小于 λ 的变成 0，其余朝零缩 λ。特征相关时没有这个闭式，常用坐标下降：每次只动一个系数，其余固定，这时又回到一维软阈值。",
          "λ 从大到小，系数一个个离开零，路径是分段线性的。交叉验证选的是预测最好的 λ，不是「真实非零集合」概率最高的 λ。选择一致性需要更强的条件（不可表示条件），相关特征很强时 Lasso 会从一组里随便留一个。",
        ],
        formula: {
          tex: String.raw`\hat{w}_j=\mathrm{sign}(\tilde{w}_j)\,(|\tilde{w}_j|-\lambda)_+`,
          caption: "仅在列正交时成立。tilde w 是不惩罚的最小二乘系数。",
        },
      },
      {
        title: "使用时的顺序",
        paragraphs: [
          "先标准化。然后用 LassoCV 在对数网格上选 λ（sklearn 叫 alpha）。最后看非零系数对应的原始特征是否讲得通。预测若不稳定，往往是相关特征在不同折里被换成了另一个，这时改弹性网络。",
          "Lasso 的系数是有偏的。有人先用 Lasso 选变量，再在选中的列上做一次无惩罚最小二乘（松弛），以减小收缩偏差。这是两步法，第二步的推断不能假装成事先指定了这些变量。",
        ],
      },
    ],
    pros: [
      "自动产生稀疏解，模型可以用「哪些特征非零」来解释。",
      "高维（特征多于样本）时仍能训练，只要真实相关的特征不多。",
      "坐标下降对稀疏设计矩阵很快。",
    ],
    cons: [
      "一组强相关特征里往往只留一个，留哪个不稳定。",
      "系数向零收缩，选中变量的效应会被低估。",
      "λ 用预测误差选时，选出的变量集合偏多，不是无偏的模型选择。",
    ],
    pitfalls: [
      {
        title: "不标准化就比较谁被选中",
        detail: "数值大的列即使信号弱，也可能先不被置零，或者相反，取决于你怎么放缩。比较稀疏模式之前，列的尺度要统一。",
      },
      {
        title: "把非零当成显著",
        detail: "交叉验证留下的非零系数没有自动的 p 值。要推断得用选择性推断或把选择和确认分到不同数据集。",
      },
    ],
    knobs: [
      { name: "alpha", hint: "L1 强度。LassoCV 会在一条从强到弱的路径上选。" },
      { name: "max_iter", hint: "相关特征多时坐标下降收敛变慢，不收敛的警告不要忽略。" },
    ],
    python: [
      {
        filename: "lasso.py",
        caption: "10 列里只有 3 列进了真实函数。标准化之后 LassoCV 应把其余列收到 0 附近。",
        requires: "scikit-learn",
        code: code(`
          import numpy as np
          from sklearn.linear_model import LassoCV
          from sklearn.model_selection import train_test_split
          from sklearn.pipeline import make_pipeline
          from sklearn.preprocessing import StandardScaler

          rng = np.random.default_rng(0)
          X = rng.normal(size=(250, 10))
          y = 2.0 * X[:, 0] - 1.5 * X[:, 1] + 0.8 * X[:, 2] + rng.normal(scale=0.5, size=250)
          X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=0)

          model = make_pipeline(
              StandardScaler(),
              LassoCV(cv=5, random_state=0, max_iter=8000),
          )
          model.fit(X_train, y_train)
          coef = model.named_steps["lassocv"].coef_
          print("alpha", round(float(model.named_steps["lassocv"].alpha_), 4))
          print("coef", np.round(coef, 3))
          print("nonzero", np.flatnonzero(np.abs(coef) > 1e-8).tolist())
          print("R2", round(float(model.score(X_test, y_test)), 3))
        `),
      },
    ],
    related: ["elastic-net", "ridge", "linear-regression"],
    sources: ["Tibshirani, Regression shrinkage and selection via the lasso, JRSS-B, 1996。"],
  },
  {
    id: "elastic-net",
    name: "弹性网络",
    nameEn: "Elastic Net",
    summary: "同时用 L1 和 L2，既允许系数为零，又让相关特征成组地进模型。",
    family: "线性模型",
    tasks: ["regression"],
    libraries: ["scikit-learn"],
    aliases: ["elastic net", "弹性网"],
    principle: [
      {
        title: "Lasso 在相关特征上的缺陷",
        paragraphs: [
          "基因、滞后项、独热编码后的一组哑变量，常常整组相关。Lasso 从里面挑一个，挑中谁随样本抖动。岭回归会整组保留，但一个都不为零。弹性网络把两个惩罚加在一起：L1 负责角上的稀疏，L2 让椭圆约束把相关系数拉向彼此。",
          "Zou 与 Hastie 证明，在强相关的一组变量上，弹性网络具有分组效应：要么一起进来，系数相近，要么一起出去。这是它比「先岭再 Lasso」更干净的地方。",
        ],
        formula: {
          tex: String.raw`\frac{1}{2n}\|y-Xw\|_2^2+\alpha\rho\|w\|_1+\alpha\frac{1-\rho}{2}\|w\|_2^2`,
          caption: "sklearn 的参数化：alpha 是总强度，l1_ratio 就是这里的 ρ。ρ = 1 退回 Lasso，ρ = 0 退回岭回归。",
        },
      },
      {
        title: "两个超参都要验证",
        paragraphs: [
          "只调 α 不调 ρ，等于事先认定了稀疏和收缩的比例。ElasticNetCV 可以在一组 l1_ratio 上各跑一条 α 路径，用交叉验证同时选。计算量大约是 LassoCV 的若干倍，仍是凸问题，结果稳定。",
          "和 Lasso、岭回归一样，列必须标准化，截距不惩罚。解释非零系数时，记住它们仍被 L2 缩小过。",
        ],
      },
      {
        title: "什么时候不值得加这一项",
        paragraphs: [
          "特征本来就几乎正交时，Lasso 足够，多出来的 ρ 只是空转。特征高度相关、而且你希望整组出现在解释里（例如同一传感器的多个读数），弹性网络才明显好于 Lasso。若完全不需要稀疏，直接用岭回归，少一个超参。",
        ],
      },
    ],
    pros: [
      "在相关特征上比 Lasso 稳定，又比岭回归稀疏。",
      "仍然是凸问题，路径算法成熟。",
      "p 远大于 n 时可用，这是早期弹性网络论文要解决的情形。",
    ],
    cons: [
      "要选两个超参，交叉验证更贵。",
      "分组效应依赖相关足够强，中等相关时仍可能只留一部分。",
      "系数有偏，不能直接当无收缩的效应大小。",
    ],
    pitfalls: [
      {
        title: "把 sklearn 的 alpha 当成公式里的 λ",
        detail: "不同教材把 L1/L2 的权重写法不同。以你调用的软件文档为准：这里 α 同时缩放两项，ρ 才是 L1 的比例。",
      },
      {
        title: "在未标准化的独热列上调 ρ",
        detail: "类别个数多的独热组方差更小或更大，会改变谁被留下。先想清楚类别特征的编码和缩放。",
      },
    ],
    knobs: [
      { name: "l1_ratio", hint: "ρ。0.5 是常见起点；越接近 1 越像 Lasso。" },
      { name: "alpha", hint: "总惩罚强度，由 ElasticNetCV 在路径上选择。" },
    ],
    python: [
      {
        filename: "elastic_net.py",
        caption: "前两列强相关且都参与了真实函数。弹性网络应让两列同时非零，而不是稳定地丢掉其中一列。",
        requires: "scikit-learn",
        code: code(`
          import numpy as np
          from sklearn.linear_model import ElasticNetCV
          from sklearn.model_selection import train_test_split
          from sklearn.pipeline import make_pipeline
          from sklearn.preprocessing import StandardScaler

          rng = np.random.default_rng(0)
          x1 = rng.normal(size=240)
          x2 = x1 + rng.normal(scale=0.05, size=240)
          rest = rng.normal(size=(240, 8))
          X = np.column_stack([x1, x2, rest])
          y = 1.0 * x1 + 1.0 * x2 + rng.normal(scale=0.4, size=240)
          X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=0)

          model = make_pipeline(
              StandardScaler(),
              ElasticNetCV(
                  l1_ratio=[0.2, 0.5, 0.8],
                  cv=5,
                  random_state=0,
                  max_iter=8000,
              ),
          )
          model.fit(X_train, y_train)
          step = model.named_steps["elasticnetcv"]
          print("alpha", round(float(step.alpha_), 4), "l1_ratio", step.l1_ratio_)
          print("coef", np.round(step.coef_, 3))
          print("R2", round(float(model.score(X_test, y_test)), 3))
        `),
      },
    ],
    related: ["lasso", "ridge", "linear-regression"],
    sources: ["Zou 与 Hastie, Regularization and variable selection via the elastic net, JRSS-B, 2005。"],
  },
  {
    id: "gaussian-process",
    name: "高斯过程回归",
    nameEn: "Gaussian Process Regression",
    summary: "把函数的平滑性写成核先验，在高斯噪声下给出预测均值和方差的闭式后验。",
    family: "贝叶斯非参数",
    tasks: ["regression", "probabilistic"],
    libraries: ["scikit-learn"],
    aliases: ["GP", "高斯过程", "kriging"],
    principle: [
      {
        title: "先验放在函数上",
        paragraphs: [
          "高斯过程不是先画一组基函数再估权重。它直接规定：任意有限个点上的函数值服从联合高斯，均值函数通常取 0，协方差由核 k(x, x′) 给出。RBF 核只依赖距离，长度尺度 ℓ 越长，函数越平滑；两点离得远，先验就认为它们几乎无关。",
          "观测 y = f(x) + ε，ε 是方差 σ² 的高斯白噪声。因为先验和噪声都是高斯，后验仍是高斯，均值和方差有闭式。远离数据的地方，预测方差回到先验，这是它和「只给一个点预测」的模型的差别。",
        ],
        formula: {
          tex: String.raw`\mu_*=k_*^\top(K+\sigma^2 I)^{-1}y,\quad \mathrm{Var}_*=k(x_*,x_*)-k_*^\top(K+\sigma^2 I)^{-1}k_*`,
          caption: "K 是训练点之间的核矩阵，k_* 是测试点与各训练点的核向量。",
        },
      },
      {
        title: "核超参靠边际似然",
        paragraphs: [
          "长度尺度、输出尺度和噪声方差不是交叉验证唯一的选法。高斯过程可以写出边际似然 p(y | 超参)：把函数积分掉之后，观测本身是零均值高斯，协方差是 K + σ²I。最大化这个标量，就是在「解释数据」和「核不要太灵活」之间平衡。它非凸，优化会停在局部最优，所以 sklearn 提供多次随机重启。",
          "核就是模型。周期核适合季节，线性核加上 RBF 可以同时有趋势和平滑偏离。核选错了，后验区间只是在错模型里精确。",
        ],
      },
      {
        title: "代价与使用边界",
        paragraphs: [
          "训练要分解 n × n 的协方差，时间和内存是 O(n³)、O(n²)。几百到几千个点很合适，十万个点就需要稀疏高斯过程或归纳点近似，那是另一类算法。",
          "输入要标准化。长度尺度以输入的单位计，某一列范围是几千，ℓ 的优化会很差。输出也可以标准化，预测后再变回去；sklearn 的 normalize_y 做的是这个。多输出、非高斯噪声、分类（用 probit 或 logit 似然）都没有这个闭式，要拉普拉斯近似或变分推断。",
        ],
      },
    ],
    pros: [
      "小数据上同时给出预测和随位置变化的不确定性。",
      "核可以写入周期性、平滑性等结构，不必手调一组基函数的个数。",
      "高斯噪声下后验精确，没有训练不稳定的问题。",
    ],
    cons: [
      "O(n³) 限制了数据量。",
      "边际似然的超参优化非凸，重启不同会得到不同核。",
      "高维输入时欧氏距离变平，RBF 核很快失效，除非大部分维度无关并且长度尺度能学出来。",
    ],
    pitfalls: [
      {
        title: "把预测标准差当成频率保证",
        detail: "区间的覆盖依赖核和噪声模型。在外推区它变宽是对的；在模型错了的区域，它可能很窄却系统性偏离。",
      },
      {
        title: "不缩放输入就优化长度尺度",
        detail: "各维单位不同，一个全局 ℓ 没有意义。至少做标准化；各维重要性不同时用各向异性的 ARD 核。",
      },
    ],
    knobs: [
      { name: "核与长度尺度", hint: "RBF 的 ℓ 控制多快变得不相关。上下界要设合理，否则优化贴边。" },
      { name: "WhiteKernel", hint: "观测噪声 σ²。没有它，模型会试图穿过每一个点。" },
      { name: "n_restarts_optimizer", hint: "边际似然有多个峰，重启几次再取最大的。" },
    ],
    python: [
      {
        filename: "gaussian_process.py",
        caption: "一维正弦加噪声。return_std=True 给出后验标准差。点数只有 40，正是高斯过程合适的规模。",
        requires: "scikit-learn",
        code: code(`
          import numpy as np
          from sklearn.gaussian_process import GaussianProcessRegressor
          from sklearn.gaussian_process.kernels import RBF, WhiteKernel, ConstantKernel
          from sklearn.metrics import mean_squared_error

          rng = np.random.default_rng(0)
          X = np.sort(rng.uniform(-3, 3, size=40))[:, None]
          y = np.sin(X[:, 0]) + rng.normal(scale=0.15, size=40)
          X_test = np.linspace(-3.5, 3.5, 80)[:, None]

          kernel = ConstantKernel(1.0, (1e-2, 1e2)) * RBF(
              length_scale=1.0, length_scale_bounds=(1e-2, 1e2)
          ) + WhiteKernel(noise_level=0.05, noise_level_bounds=(1e-4, 1.0))
          gp = GaussianProcessRegressor(kernel=kernel, n_restarts_optimizer=2, normalize_y=True, random_state=0)
          gp.fit(X, y)
          mu, std = gp.predict(X_test, return_std=True)
          print(gp.kernel_)
          print("test RMSE", round(float(mean_squared_error(np.sin(X_test[:, 0]), mu) ** 0.5), 3))
          print("mean std", round(float(std.mean()), 3))
        `),
      },
    ],
    related: ["ridge", "linear-regression", "deep-forecast"],
    sources: ["Rasmussen 与 Williams, Gaussian Processes for Machine Learning, MIT Press, 2006。"],
  },
  {
    id: "naive-bayes",
    name: "朴素贝叶斯",
    nameEn: "Naive Bayes",
    summary: "在特征对类别条件独立的假设下，用贝叶斯公式把生成概率变成分类器。",
    family: "概率分类",
    tasks: ["classification", "probabilistic"],
    libraries: ["scikit-learn"],
    aliases: ["朴素贝叶斯", "naive bayes", "GaussianNB"],
    principle: [
      {
        title: "生成式分类",
        paragraphs: [
          "逻辑回归直接建模 p(y | x)。朴素贝叶斯建模 p(x | y) 和 p(y)，再用贝叶斯公式反过来。分母对各类相同，所以只需比较分子。对数域里就是先验的对数加上每个特征条件似然的对数，避免连乘下溢。",
          "「朴素」指的是：给定类别，特征彼此独立。文本里这个假设显然不真，词和词一起出现。它仍然能分类，是因为我们只需要 argmax 的方向大致对，不需要联合分布校准。独立假设等于少估了很多参数，方差小，数据少时往往比更灵活的模型稳。",
        ],
        formula: {
          tex: String.raw`\hat{y}=\arg\max_y \log P(y)+\sum_j\log P(x_j\mid y)`,
          caption: "比较的是未归一化的对数后验。要概率时再减去对数归一化常数。",
        },
      },
      {
        title: "条件分布选哪一种",
        paragraphs: [
          "连续特征常用高斯：每一类、每一维有自己的均值和方差。这就是 GaussianNB。计数（词频）用多项式分布，配合拉普拉斯平滑：给每个计数加一个正数，避免某个词在某类里没出现过导致整条概率变零。0/1 特征（词是否出现）用伯努利，文档长短的处理方式与多项式不同，不要混用。",
          "高斯版本对方差为零的特征会崩溃。sklearn 用 var_smoothing 给方差加一个相对最大方差的地板。这是数值措施，不是你又多了一个有业务含义的参数，但太大会把类条件分布抹平。",
        ],
      },
      {
        title: "概率好不好、边界在哪里",
        paragraphs: [
          "独立假设会让后验过度自信：很多特征各提供一点同类证据，对数里加起来就贴上 0 或 1。排序和分类还可以，把概率乘上金额之前要校准。",
          "高斯朴素贝叶斯的决策边界是二次的（各类方差不同）或线性的（共享方差）。它不是「只能做线性」。它做不好的是特征之间的真实交互：两个特征单独都没信息、合在一起才有信息时，独立假设把这个信号拆没了。",
        ],
      },
    ],
    pros: [
      "训练是数计数或估均值方差，一次扫描，极易作为基线。",
      "高维稀疏离散数据（文本）上方差小，往往很强。",
      "对数概率可分解到每个特征，便于看是哪一维把类别推高的。",
    ],
    cons: [
      "条件独立不成立时概率过度自信。",
      "表达不了必须靠特征组合才出现的概念。",
      "高斯假设下，偏态、多峰的特征会把密度估错。",
    ],
    pitfalls: [
      {
        title: "连续特征不看分布就用高斯",
        detail: "长尾特征先做变换或分箱。一个离群点会把该类的方差抬得很大，似然变得没有区分度。",
      },
      {
        title: "多项式模型忘记平滑",
        detail: "测试集里出现训练中某类从未见过的词，不平滑的概率就是零，整个文档被判死。拉普拉斯平滑是默认应打开的。",
      },
      {
        title: "用高斯版本处理词频",
        detail: "计数不是高斯。文本用 MultinomialNB 或 BernoulliNB，并先决定用原始计数、TF-IDF 还是布尔出现。TF-IDF 进多项式在理论上别扭，但是常见的强基线。",
      },
    ],
    knobs: [
      { name: "似然形式", hint: "高斯、多项式、伯努利，由特征类型决定，不是调参网格上的装饰。" },
      { name: "平滑", hint: "MultinomialNB 的 alpha。1.0 是拉普拉斯平滑。" },
      { name: "var_smoothing", hint: "高斯版本的方差地板，数据方差极小时才需要动。" },
    ],
    python: [
      {
        filename: "naive_bayes.py",
        caption: "连续特征用 GaussianNB。若换成词频矩阵，把分类器换成 MultinomialNB(alpha=1.0)，不要标准化成负数。",
        requires: "scikit-learn",
        code: code(`
          from sklearn.datasets import make_classification
          from sklearn.metrics import accuracy_score, log_loss
          from sklearn.model_selection import train_test_split
          from sklearn.naive_bayes import GaussianNB

          X, y = make_classification(
              n_samples=400,
              n_features=6,
              n_informative=3,
              n_redundant=0,
              random_state=0,
          )
          X_train, X_test, y_train, y_test = train_test_split(
              X, y, test_size=0.25, random_state=0, stratify=y
          )
          clf = GaussianNB(var_smoothing=1e-9)
          clf.fit(X_train, y_train)
          proba = clf.predict_proba(X_test)
          print("acc", round(float(accuracy_score(y_test, proba.argmax(1))), 3))
          print("logloss", round(float(log_loss(y_test, proba)), 3))
          print("class prior", clf.class_prior_.round(3))
        `),
      },
    ],
    related: ["logistic-regression", "gmm", "hmm"],
    sources: ["文本上的经典应用见 McCallum 与 Nigam, A comparison of event models for naive Bayes text classification, 1998。"],
  },
  {
    id: "svm",
    name: "支持向量机",
    nameEn: "Support Vector Machine",
    summary: "最大化类别间隔，并用核在隐式的高维空间里做线性分离。",
    family: "核方法",
    tasks: ["classification", "regression"],
    libraries: ["scikit-learn"],
    aliases: ["SVM", "SVC", "支持向量", "SVR"],
    principle: [
      {
        title: "间隔与软间隔",
        paragraphs: [
          "线性可分时，很多超平面都能把两类分开。SVM 选离两侧最近点最远的那一个。最近点称为支持向量，超平面只由它们决定，其余已经分对且离得远的点不进入解。几何上，间隔宽度是 2 / ‖w‖，所以最大化间隔就是最小化 ‖w‖。",
          "数据叠在一起时允许一些点跨过间隔，甚至分错。每个点有松弛 ξᵢ，约束变成 yᵢ(wᵀxᵢ + b) ≥ 1 − ξᵢ。C 乘在松弛的总和上：C 大则更不愿意分错，间隔可以很窄；C 小则间隔优先。损失函数是合页损失 max(0, 1 − yz)，分对且在间隔外的点损失为零，这和逻辑回归「所有点都贡献一点损失」不同。",
        ],
        formula: {
          tex: String.raw`\min_{w,b,\xi}\ \frac{1}{2}\|w\|^2+C\sum_i\xi_i\quad\text{s.t. } y_i(w^\top x_i+b)\ge 1-\xi_i,\ \xi_i\ge 0`,
          caption: "yᵢ ∈ {−1, +1}。实际求解多用它的对偶，变量数等于样本数。",
        },
      },
      {
        title: "核技巧",
        paragraphs: [
          "对偶问题里，样本只通过内积 xᵢᵀxⱼ 出现。把内积换成核 k(x, x′)，等于在某个特征映射 φ 的空间里做线性 SVM，却不用写出 φ。RBF 核 k = exp(−γ‖x − x′‖²) 对应无穷维，γ 控制一个样本能影响多远：γ 大则决策边界贴着训练点走，容易过拟合。",
          "sklearn 的 gamma=\"scale\" 是 1 / (特征数 · 方差)。特征不标准化时，这个默认值和距离的单位绑在一起，没有意义。先标准化，再谈 C 和 γ。",
        ],
      },
      {
        title: "概率、回归与规模",
        paragraphs: [
          "SVM 的输出是到超平面的有符号距离，不是概率。sklearn 在 probability=True 时用 Platt 缩放另训一个 sigmoid，这要额外的交叉验证，慢，而且不是 SVM 本身的部分。需要概率时，逻辑回归往往更直接。",
          "回归版本是 SVR：误差落在 ε 管道内不算损失，超出的部分线性惩罚。把 SVC 换成 SVR 即可，C、核与标准化的注意事项相同。样本过万时，核矩阵是 O(n²) 内存，应改用 LinearSVC、SGDClassifier 的合页损失，或直接用梯度提升树。",
        ],
      },
    ],
    pros: [
      "最大间隔在特征维度高、样本中等时泛化有理论保证（间隔越大，对测试误差的界越紧）。",
      "核可以表达弯曲边界，而不增加显式特征。",
      "解只依赖支持向量，预测时可以只保留这部分点。",
    ],
    cons: [
      "不直接产生概率。",
      "核 SVM 的训练内存随样本数平方增长。",
      "C 和 γ 都敏感，不标准化时默认参数不可靠。",
    ],
    pitfalls: [
      {
        title: "不缩放就用 RBF",
        detail: "某一列范围是 0 到 1000，距离被它主导，其他列等于没进核。StandardScaler 是这个模型的一部分。",
      },
      {
        title: "用核 SVM 硬上大规模表格",
        detail: "几万行以上先换线性核或树模型。核 SVM 的强项是中小规模、边界非线性、特征已经比较干净。",
      },
      {
        title: "把 decision_function 当概率",
        detail: "它的数值大小取决于 ‖w‖ 和核，不能和 0.5 的阈值混着解释。分类阈值在这个分数上另选。",
      },
    ],
    knobs: [
      { name: "C", hint: "错分惩罚。大则拟合紧，小则间隔宽。" },
      { name: "kernel 与 gamma", hint: "线性核没有 γ。RBF 的 γ 大则局部、易过拟合。" },
      { name: "epsilon（SVR）", hint: "管道宽度。越大，越多的点被当成「已经够准」。" },
    ],
    python: [
      {
        filename: "svc.py",
        caption: "RBF 核的分类。decision_function 是间隔分数。回归把 SVC 换成 SVR，损失改为 ε-不敏感。",
        requires: "scikit-learn",
        code: code(`
          from sklearn.datasets import make_classification
          from sklearn.metrics import accuracy_score
          from sklearn.model_selection import train_test_split
          from sklearn.pipeline import make_pipeline
          from sklearn.preprocessing import StandardScaler
          from sklearn.svm import SVC

          X, y = make_classification(
              n_samples=300,
              n_features=8,
              n_informative=4,
              n_redundant=0,
              class_sep=1.0,
              random_state=0,
          )
          X_train, X_test, y_train, y_test = train_test_split(
              X, y, test_size=0.25, random_state=0, stratify=y
          )
          clf = make_pipeline(StandardScaler(), SVC(kernel="rbf", C=1.0, gamma="scale"))
          clf.fit(X_train, y_train)
          pred = clf.predict(X_test)
          scores = clf.decision_function(X_test)
          print("acc", round(float(accuracy_score(y_test, pred)), 3))
          print("score range", round(float(scores.min()), 2), round(float(scores.max()), 2))
          print("support vectors", clf.named_steps["svc"].n_support_)
        `),
      },
    ],
    related: ["logistic-regression", "knn", "one-class-svm"],
    sources: ["Cortes 与 Vapnik, Support-vector networks, Machine Learning, 1995。"],
  },
  {
    id: "knn",
    name: "k 近邻",
    nameEn: "k-Nearest Neighbors",
    summary: "不学习显式参数，预测时在训练集里找最近的 k 个点，用它们投票或平均。",
    family: "近邻方法",
    tasks: ["classification", "regression"],
    libraries: ["scikit-learn"],
    aliases: ["KNN", "kNN", "最近邻"],
    principle: [
      {
        title: "延迟学习",
        paragraphs: [
          "训练阶段只把数据存下来（以及为了快查询而建的索引，如 kd 树或 ball 树）。预测一个新点时，按选定的距离找出 k 个最近的训练点。分类取它们标签的多数；回归取目标的平均。weights=\"distance\" 时，近的点权重大，等于按距离的倒数加权。",
          "k = 1 时，训练误差可以是零，决策边界贴着每个点，方差极大。k 增大，边界变平滑，偏差上升。k 应是奇数只是两类投票时避免平局的经验，不是理论要求；平局时 sklearn 的结果还依赖标签编码和距离相同点的顺序，不要在边界样本上追求完全稳定。",
        ],
      },
      {
        title: "距离就是模型",
        paragraphs: [
          "欧氏距离假设各维已经可比。没有标准化时，数值范围最大的特征决定「近」。类别特征要先编码；编码方式（独热、有序）会制造距离的假结构。高维里所有点的距离趋向接近，最近和最远差不多，这就是维数灾难。先降维或改用更合适的距离，否则 k 近邻会退化成全局平均。",
          "回归版本把投票换成平均，外推能力是零：预测永远落在训练目标的凸包里（加权平均）。训练标签的最大值之外，它给不出更大的数。",
        ],
      },
      {
        title: "复杂度和它适合的位置",
        paragraphs: [
          "预测成本随训练样本增加，除非近似最近邻。它适合样本不太多、特征少且有意义的距离、决策边界很弯但局部平滑的问题。它也是解释局部预测的工具：把那 k 个邻居拿出来给人看。",
          "它不是聚类。k-means 的 k 是组数，k 近邻的 k 是邻居数，只是字母相同。",
        ],
      },
    ],
    pros: [
      "没有训练优化，实现直接，边界可以很复杂。",
      "预测可以用邻居本身解释。",
      "分类和回归是同一个算法，改的是聚合方式。",
    ],
    cons: [
      "预测慢，内存要装下全部训练集。",
      "对无关特征和尺度极度敏感。",
      "不能外推，高维距离失效。",
    ],
    pitfalls: [
      {
        title: "忘记标准化",
        detail: "这是 k 近邻最常见的失败。Pipeline 里放 StandardScaler，再用验证集选 k。",
      },
      {
        title: "用交叉验证时的数据泄漏看起来像调参",
        detail: "k 必须在训练折里选。先用全部数据选 k 再报交叉验证分数，会偏乐观。",
      },
      {
        title: "特征里混进了标识符",
        detail: "用户 id、行号被当成数值距离后，邻居是「编号接近的人」，模型在背诵训练集。",
      },
    ],
    knobs: [
      { name: "n_neighbors", hint: "用验证误差选。从小到大，误差通常先降后升。" },
      { name: "weights", hint: "uniform 或 distance。距离加权减轻必须把 k 选得很准的压力。" },
      { name: "metric", hint: "默认闵可夫斯基 p=2 即欧氏。计数或稀疏向量有时用余弦，先归一化。" },
    ],
    python: [
      {
        filename: "knn.py",
        caption: "分类示例。回归使用 KNeighborsRegressor，接口相同，输出改为邻居目标的（加权）平均。",
        requires: "scikit-learn",
        code: code(`
          from sklearn.datasets import make_classification
          from sklearn.metrics import accuracy_score
          from sklearn.model_selection import train_test_split
          from sklearn.neighbors import KNeighborsClassifier
          from sklearn.pipeline import make_pipeline
          from sklearn.preprocessing import StandardScaler

          X, y = make_classification(
              n_samples=400,
              n_features=6,
              n_informative=4,
              n_redundant=0,
              class_sep=1.1,
              random_state=0,
          )
          X_train, X_test, y_train, y_test = train_test_split(
              X, y, test_size=0.25, random_state=0, stratify=y
          )
          clf = make_pipeline(
              StandardScaler(),
              KNeighborsClassifier(n_neighbors=7, weights="distance"),
          )
          clf.fit(X_train, y_train)
          pred = clf.predict(X_test)
          print("acc", round(float(accuracy_score(y_test, pred)), 3))
        `),
      },
    ],
    related: ["svm", "decision-tree", "kmeans"],
    sources: ["Cover 与 Hart, Nearest neighbor pattern classification, IEEE Trans. IT, 1967。"],
  },
];
