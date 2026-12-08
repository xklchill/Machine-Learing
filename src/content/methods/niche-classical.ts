import type { Method } from "../types";
import { code } from "../text";

export const classicalExtraMethods: Method[] = [
  {
    id: "discriminant-analysis",
    name: "线性与二次判别分析",
    nameEn: "LDA and QDA",
    summary: "假设各类是高斯，用贝叶斯公式得到线性或二次的决策边界。这里的 LDA 不是主题模型。",
    family: "判别分析",
    tasks: ["classification", "dimensionality", "probabilistic"],
    libraries: ["scikit-learn"],
    aliases: ["LDA", "QDA", "线性判别", "二次判别", "Fisher"],
    principle: [
      {
        title: "先写类条件高斯",
        paragraphs: [
          "线性判别分析假设每类是高斯，而且各类共享同一个协方差。后验概率的对数里，二次项被消掉，决策边界是超平面，得分是特征的线性函数。Fisher 的做法从另一个角度写同一件事：找投影方向，使类间方差相对类内方差最大。分类用的 LDA 和把数据投到最多「类数减一」维的降维是同一组方向。",
          "二次判别分析允许每类有自己的协方差。二次项留在对数后验里，边界是二次曲面。类的形状差很多时这是必要的，参数也从一份协方差变成每类一份，小样本上容易奇异。",
        ],
        formula: {
          tex: String.raw`\delta_k(x)=x^\top\Sigma^{-1}\mu_k-\frac12\mu_k^\top\Sigma^{-1}\mu_k+\log\pi_k`,
          caption: "共享协方差 Σ 时的线性判别函数。QDA 把 Σ 换成 Σ_k，边界不再是平面。",
        },
      },
      {
        title: "和主题模型 LDA 只是同名",
        paragraphs: [
          "潜在狄利克雷分配也缩写为 LDA，模型完全不同：它是文档的主题混合。本页是判别分析。检索和写代码时用全名，sklearn 里分别是 LinearDiscriminantAnalysis 和 LatentDirichletAllocation。",
          "降维用途的判别分析是有监督的：方向由类别拉开。PCA 不看标签。用判别方向当可视化时，类看起来被分开是目标的一部分，不能当成无监督结构的证据。",
        ],
      },
      {
        title: "协方差估不准时怎么办",
        paragraphs: [
          "特征多于样本，或某类样本很少，样本协方差不可逆。sklearn 的 solver 可以用奇异值分解绕过显式求逆，也可以把协方差向单位阵收缩（shrinkage）。收缩的 LDA 常常比「硬做 QDA」稳。若正态明显不成立，判别分析的概率不要当真，边界仍可能有用，但是逻辑回归或二次特征加逻辑回归更直接。",
        ],
      },
    ],
    pros: ["高斯假设下边界有闭式，概率来自贝叶斯公式。", "共享协方差时参数少，类间方向还可用于降维。", "收缩协方差在高维小样本上比未正则的 QDA 稳。"],
    cons: ["正态和（LDA 的）共享协方差是硬假设。", "QDA 每类一份协方差，类样本少时方差大。", "和主题模型同名，容易装错模型。"],
    pitfalls: [
      { title: "类比例用训练频率，测试分布却不同", detail: "先验 π_k 会移动边界。部署时的基率变了，要改先验或改阈值，而不是只看训练准确率。" },
      { title: "用判别投影评估「类分得开」", detail: "投影就是为了拉开类。要看测试误差，不要看投影图上的空隙。" },
    ],
    knobs: [
      { name: "LDA 还是 QDA", hint: "类的散布看起来差不多就用 LDA。差很多再用 QDA，并确认每类样本够估协方差。" },
      { name: "shrinkage", hint: "LDA 把协方差向单位阵收缩。特征多时从 'auto' 或一条网格开始。" },
    ],
    python: [
      {
        filename: "lda_qda.py",
        caption: "同一份数据上比较共享协方差的 LDA 和各类协方差的 QDA。特征已大致同尺度。",
        requires: "scikit-learn",
        code: code(`
          from sklearn.datasets import make_classification
          from sklearn.discriminant_analysis import LinearDiscriminantAnalysis, QuadraticDiscriminantAnalysis
          from sklearn.metrics import accuracy_score
          from sklearn.model_selection import train_test_split

          X, y = make_classification(n_samples=400, n_features=6, n_informative=3, n_redundant=0, random_state=0)
          X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=0, stratify=y)
          lda = LinearDiscriminantAnalysis().fit(X_train, y_train)
          qda = QuadraticDiscriminantAnalysis().fit(X_train, y_train)
          print("LDA", round(float(accuracy_score(y_test, lda.predict(X_test))), 3))
          print("QDA", round(float(accuracy_score(y_test, qda.predict(X_test))), 3))
        `),
      },
    ],
    related: ["logistic-regression", "naive-bayes", "pca"],
    sources: ["Fisher, The use of multiple measurements in taxonomic problems, 1936。高斯判别见 ESL 第 4 章。"],
  },
  {
    id: "extra-trees",
    name: "极端随机树",
    nameEn: "Extremely Randomized Trees",
    summary: "和随机森林一样做树的集成，但切分阈值也随机抽取，用来进一步降低方差。",
    family: "集成",
    tasks: ["classification", "regression", "ensemble"],
    libraries: ["scikit-learn"],
    aliases: ["Extra Trees", "极端随机树"],
    principle: [
      {
        title: "随机的不只是特征子集",
        paragraphs: [
          "随机森林在抽中的特征里寻找最优阈值。极端随机树更进一步：每个候选特征只随机抽一个阈值，然后在这些随机切分里选使不纯度下降最多的那个。单棵树更差、更不稳定，树与树更不相像。平均之后，方差往往比同样棵数的随机森林更低，偏差略高。",
          "原论文还可以对全部样本而不是自助样本建树，随机性完全来自切分。sklearn 的 ExtraTreesClassifier 默认 bootstrap=False，也就是用全部样本。打开 bootstrap 就更接近「随机森林加上随机阈值」。",
        ],
      },
      {
        title: "速度来自不必搜索阈值",
        paragraphs: [
          "随机森林要对每个特征排序并扫描候选切点。极端随机树每个特征只试一个随机切点，建树更快，特征很多时差别明显。代价是单棵树的切分更粗糙，通常需要不少于随机森林的棵数，平均才追上。",
          "回归和分类都适用，叶的预测仍然是均值或类别比例。它不能外推，重要度同样有基于不纯度的偏差。",
        ],
      },
      {
        title: "和随机森林怎么选",
        paragraphs: [
          "两者都是强的表格基线，没有普遍的胜者。噪声大、希望更平滑的预测时，极端随机树的额外随机性有帮助。信号集中在很少几个精确阈值上时，随机森林认真搜索阈值更合适。用同一套交叉验证比较，不要拿默认棵数的一次运行下结论。",
        ],
      },
    ],
    pros: ["切分更随机，集成的方差常常更低。", "不必扫描所有阈值，训练比随机森林快。", "分类和回归接口与随机森林相同。"],
    cons: ["单棵树偏差更高，棵数不够时不如随机森林。", "阈值是随机的，单棵规则更难解释。", "同样不能外推。"],
    pitfalls: [
      { title: "bootstrap 的默认值和随机森林相反", detail: "ExtraTrees 默认不用自助样本。把两者当同一个模型比较时，先看这个开关是否一致。" },
      { title: "棵数太少就说它不如森林", detail: "随机性更大，平均需要的树往往不少于森林。把 n_estimators 加到误差平台再比。" },
    ],
    knobs: [
      { name: "n_estimators", hint: "树的棵数。加到验证误差不再下降。" },
      { name: "max_features", hint: "每次考虑的特征数。越小越随机，单棵越弱。" },
    ],
    python: [
      {
        filename: "extra_trees.py",
        caption: "与随机森林相同的数据接口。回归换成 ExtraTreesRegressor。",
        requires: "scikit-learn",
        code: code(`
          from sklearn.datasets import make_classification
          from sklearn.ensemble import ExtraTreesClassifier
          from sklearn.metrics import accuracy_score
          from sklearn.model_selection import train_test_split

          X, y = make_classification(n_samples=500, n_features=12, n_informative=5, random_state=0)
          X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=0, stratify=y)
          clf = ExtraTreesClassifier(n_estimators=200, max_features="sqrt", bootstrap=False, random_state=0)
          clf.fit(X_train, y_train)
          print(round(float(accuracy_score(y_test, clf.predict(X_test))), 3))
        `),
      },
    ],
    related: ["random-forest", "bagging", "decision-tree"],
    sources: ["Geurts、Ernst、Wehenkel, Extremely randomized trees, Machine Learning, 2006。"],
  },
  {
    id: "bagging",
    name: "装袋",
    nameEn: "Bagging",
    summary: "对自助样本各训一个模型再平均，用来压低不稳定学习器的方差。",
    family: "集成",
    tasks: ["classification", "regression", "ensemble"],
    libraries: ["scikit-learn"],
    aliases: ["Bagging", "自助聚合", "装袋"],
    principle: [
      {
        title: "平均独立误差",
        paragraphs: [
          "若若干模型的误差互不相关、期望相同，平均后的方差按模型个数下降。现实中模型用的是同一份数据，误差高度相关，平均的收益有限。装袋用有放回抽样制造不同的训练集，让不稳定的学习器（深树、神经网络）走出不同的拟合，从而降低相关。大约 37% 的样本在一次抽样里缺席，这些袋外样本可以估计单个模型的误差。",
          "稳定的学习器不该装袋。线性回归、岭回归对数据的微小改动不敏感，自助样本上的模型几乎一样，平均只增加计算。",
        ],
      },
      {
        title: "分类是投票，回归是平均",
        paragraphs: [
          "回归输出取算术平均。分类可取多数票，或先平均概率再取最大。平均概率通常比硬投票保留更多信息，尤其是后面还要选阈值的时候。基学习器必须支持 predict_proba，软投票才做得到。",
          "随机森林是装袋加上每次切分的特征子采样。只做装袋、每次用全部特征，树会更像，方差下降较少。极端随机树则把随机性放进阈值。三个方法是一条谱，不是三个无关的名字。",
        ],
      },
      {
        title: "偏差不会被平均掉",
        paragraphs: [
          "装袋几乎不降低偏差。若单棵浅树系统性地拟合不了交互，一百棵浅树的平均仍然拟合不了那些交互。想降偏差用提升：每一轮去拟合剩余误差。想在已经低偏差、高方差的模型上求稳，用装袋。先看单模型的训练误差，再决定平均能不能帮上忙。",
        ],
      },
    ],
    pros: ["对不稳定模型几乎总是降低方差。", "树与树可并行。", "袋外样本提供一个免费的误差估计，在独立同分布时可用。"],
    cons: ["稳定模型上浪费计算。", "不降低偏差。", "模型体积是单模型的若干倍。"],
    pitfalls: [
      { title: "用袋外误差评估时间序列", detail: "自助抽样打乱时间。相关样本的袋外误差偏乐观。" },
      { title: "基模型本身强正则，却期待装袋大涨", detail: "模型已经很稳时，自助样本的预测几乎相同，平均前后差别很小。" },
    ],
    knobs: [
      { name: "n_estimators", hint: "基模型个数。误差平台之后再加只增加成本。" },
      { name: "max_samples", hint: "每次抽取的样本比例。小于 1 时随机性更强，偏差也可能上升。" },
    ],
    python: [
      {
        filename: "bagging.py",
        caption: "基学习器是未剪枝的深树，正是高方差、适合装袋的对象。",
        requires: "scikit-learn",
        code: code(`
          from sklearn.datasets import make_classification
          from sklearn.ensemble import BaggingClassifier
          from sklearn.metrics import accuracy_score
          from sklearn.model_selection import train_test_split
          from sklearn.tree import DecisionTreeClassifier

          X, y = make_classification(n_samples=500, n_features=10, n_informative=5, random_state=0)
          X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=0, stratify=y)
          clf = BaggingClassifier(
              estimator=DecisionTreeClassifier(),
              n_estimators=50,
              random_state=0,
          )
          clf.fit(X_train, y_train)
          print(round(float(accuracy_score(y_test, clf.predict(X_test))), 3))
        `),
      },
    ],
    related: ["random-forest", "extra-trees", "voting"],
    sources: ["Breiman, Bagging predictors, Machine Learning, 1996。"],
  },
  {
    id: "voting",
    name: "投票集成",
    nameEn: "Voting Ensemble",
    summary: "把已经训练好的不同模型的类别票或概率平均起来，不要求它们来自同一种算法。",
    family: "集成",
    tasks: ["classification", "regression", "ensemble"],
    libraries: ["scikit-learn"],
    aliases: ["Voting", "软投票", "硬投票"],
    principle: [
      {
        title: "不同偏差的模型互相补",
        paragraphs: [
          "装袋重复同一种学习器。投票允许逻辑回归、树和邻域模型放在一起。若它们的错误发生在不同的样本上，多数票能消掉个别模型的失误。硬投票数类别；软投票平均 predict_proba。概率有意义时，软投票通常更好，因为它保留「有多确信」。",
          "回归对应的是平均预测值，可以对各模型设权重。权重若在同一份验证集上调到极致，投票会过拟合这份验证集，最终成绩要用没参与加权的数据。",
        ],
      },
      {
        title: "校准比权重更先决",
        paragraphs: [
          "软投票把概率当可加的分数。一个模型的概率贴着 0 和 1，另一个校准良好，平均会被前者主导。先在验证集上做概率校准，再平均。硬投票没有这个问题，也丢掉了置信度。",
          "模型必须多样。三个正则强度不同的逻辑回归错误高度相关，投票几乎等于其中最好的那一个。多样来自不同的特征、不同的算法或不同的数据子集。",
        ],
      },
      {
        title: "它不替代堆叠",
        paragraphs: [
          "投票的组合规则是固定的平均或多数。堆叠用一个新的模型学习怎么组合，能表示「树确信时听树，否则听线性模型」。数据少时，这个二级模型很容易过拟合，简单投票更稳。数据多、基模型错误模式清楚时，再上堆叠。",
        ],
      },
    ],
    pros: ["实现简单，基模型可以完全不同。", "软投票能利用概率，硬投票不要求概率。", "不增加新的训练不稳定性，只要基模型各自稳定。"],
    cons: ["组合规则不学习，无法做条件依赖的选择。", "软投票要求概率大致可比。", "多样性不够时没有收益。"],
    pitfalls: [
      { title: "未校准的概率直接软投票", detail: "过度自信的模型会主导平均值。先看可靠性曲线，或改用硬投票。" },
      { title: "基模型在全部数据上训练后再用交叉验证报投票成绩", detail: "每个基模型的验证预测必须来自它没训练过的折，否则投票看到了标签。" },
    ],
    knobs: [
      { name: "voting", hint: "hard 或 soft。有可靠概率再用 soft。" },
      { name: "weights", hint: "各模型权重。用单独的验证集选，不要和报分用同一份数据。" },
    ],
    python: [
      {
        filename: "voting.py",
        caption: "逻辑回归和一棵浅树软投票。两者都应只在训练集上拟合；VotingClassifier 会替你做这件事。",
        requires: "scikit-learn",
        code: code(`
          from sklearn.datasets import make_classification
          from sklearn.ensemble import VotingClassifier
          from sklearn.linear_model import LogisticRegression
          from sklearn.metrics import accuracy_score
          from sklearn.model_selection import train_test_split
          from sklearn.pipeline import make_pipeline
          from sklearn.preprocessing import StandardScaler
          from sklearn.tree import DecisionTreeClassifier

          X, y = make_classification(n_samples=400, n_features=8, n_informative=4, random_state=0)
          X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=0, stratify=y)
          linear = make_pipeline(StandardScaler(), LogisticRegression(max_iter=400))
          tree = DecisionTreeClassifier(max_depth=3, random_state=0)
          clf = VotingClassifier(estimators=[("lr", linear), ("tree", tree)], voting="soft")
          clf.fit(X_train, y_train)
          print(round(float(accuracy_score(y_test, clf.predict(X_test))), 3))
        `),
      },
    ],
    related: ["bagging", "stacking", "logistic-regression"],
    sources: ["集成投票是经典组合规则；软投票与多样性的讨论见 Zhou, Ensemble Methods, 2012。"],
  },
  {
    id: "stacking",
    name: "堆叠",
    nameEn: "Stacking",
    summary: "用基模型在留出折上的预测当特征，再训练一个二级模型学习如何组合它们。",
    family: "集成",
    tasks: ["classification", "regression", "ensemble"],
    libraries: ["scikit-learn"],
    aliases: ["Stacking", "堆叠泛化", "stacked generalization"],
    principle: [
      {
        title: "组合方式本身可以学习",
        paragraphs: [
          "投票用固定的平均。堆叠把每个基模型的输出当成新特征，训练一个元学习器决定权重，甚至决定在哪个区域听谁的。元学习器若用线性模型，学到的就是一组权重；若用树，可以做非线性的选择。",
          "关键是元特征不能来自基模型自己的训练集预测，否则元学习器看到的是过拟合后的自信分数，二级模型会信任这种自信。正确做法是 K 折：基模型在训练折上拟合，在留出折上产生预测，拼成和训练样本对齐的元特征。测试时，基模型在全部训练集上重训，再把测试预测交给已经训好的元学习器。",
        ],
      },
      {
        title: "泄漏是这个方法的主要失败方式",
        paragraphs: [
          "先用全部数据训练基模型，再对同一批数据 predict，然后把预测和标签交给元学习器，交叉验证分数会非常好看，上线就掉下去。sklearn 的 StackingClassifier 默认用交叉验证产生元特征，不要为了省事改成在全量上预测。",
          "元学习器要简单。基模型已经很灵活，二级再上深树，等于在少量元特征上过拟合。逻辑回归或岭回归是稳妥的默认。",
        ],
      },
      {
        title: "什么时候值得付出 K 倍训练",
        paragraphs: [
          "堆叠要训练 K 份基模型。收益通常来自误差互补的强模型，例如线性模型和梯度提升、或不同特征子集的模型。模型彼此很像时，元特征共线，堆叠退化为加权平均，却贵一个数量级。竞赛里常见，业务里先确认投票已经不够用。",
        ],
      },
    ],
    pros: ["组合规则可以随输入变化，比固定投票表达力强。", "交叉验证的元特征控制了最常见的泄漏。", "基模型可以是任意已有算法。"],
    cons: ["训练成本大约是基模型的 K 倍。", "元学习器容易过拟合，尤其是基模型少、样本少时。", "实现若省略留出折，成绩是假的。"],
    pitfalls: [
      { title: "用训练集上的拟合值做元特征", detail: "这是堆叠最常见的泄漏。元特征必须来自该样本未参与训练的模型。" },
      { title: "在选元学习器的同一份数据上报告最终分数", detail: "二级模型和它的超参也要有自己的验证。嵌套评估才诚实。" },
    ],
    knobs: [
      { name: "cv", hint: "产生元特征的折数。样本少时 5 折比 2 折稳，成本更高。" },
      { name: "final_estimator", hint: "元学习器。优先线性模型。passthrough=True 时把原始特征也交给它，更容易过拟合。" },
    ],
    python: [
      {
        filename: "stacking.py",
        caption: "逻辑回归和随机森林做基模型，元学习器是逻辑回归。默认 cv=5，元特征来自留出折。",
        requires: "scikit-learn",
        code: code(`
          from sklearn.datasets import make_classification
          from sklearn.ensemble import RandomForestClassifier, StackingClassifier
          from sklearn.linear_model import LogisticRegression
          from sklearn.metrics import accuracy_score
          from sklearn.model_selection import train_test_split

          X, y = make_classification(n_samples=500, n_features=10, n_informative=5, random_state=0)
          X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=0, stratify=y)
          stack = StackingClassifier(
              estimators=[
                  ("lr", LogisticRegression(max_iter=400)),
                  ("rf", RandomForestClassifier(n_estimators=50, random_state=0)),
              ],
              final_estimator=LogisticRegression(max_iter=400),
              cv=5,
          )
          stack.fit(X_train, y_train)
          print(round(float(accuracy_score(y_test, stack.predict(X_test))), 3))
        `),
      },
    ],
    related: ["voting", "bagging", "gradient-boosting"],
    sources: ["Wolpert, Stacked generalization, Neural Networks, 1992。"],
  },
  {
    id: "pls",
    name: "偏最小二乘",
    nameEn: "Partial Least Squares",
    summary: "寻找既说明特征协方差、又和目标相关的方向，而不是只说明特征自己的方差。",
    family: "线性模型",
    tasks: ["regression", "dimensionality"],
    libraries: ["scikit-learn"],
    aliases: ["PLS", "偏最小二乘", "PLSRegression"],
    principle: [
      {
        title: "PCA 的方向可能和 y 无关",
        paragraphs: [
          "主成分最大化 X 的方差。若与 y 有关的方向方差很小，前几个主成分会把它丢掉，回归用这些成分会失败。偏最小二乘同时看 X 和 Y：每一对方向使 X 的投影和 Y 的投影协方差最大。于是低维得分既压缩 X，又照顾预测。",
          "化学计量、光谱学里特征成千上万且高度共线，样本却很少，这是 PLS 的传统场景。它不像岭回归那样给出原始系数的收缩解释，而是给出一组潜得分。成分个数是主要的复杂度。",
        ],
        formula: {
          tex: String.raw`\max_{\|w\|=\|c\|=1}\mathrm{Cov}(Xw,\,Yc)`,
          caption: "第一对方向。之后在残差上重复。Y 可以是多列，所以 PLS 天然支持多输出。",
        },
      },
      {
        title: "成分数用交叉验证",
        paragraphs: [
          "成分加到和特征数一样时，PLS 可以拟合到和最小二乘相近，过拟合随之而来。成分个数必须看验证误差，不能看训练上的拟合。sklearn 的 PLSRegression 不内置交叉验证，要用 GridSearchCV 包一层。",
          "特征要中心化，通常也要按列缩放，否则协方差被大单位的列主导。缩放器放进 Pipeline，只在训练折上拟合。",
        ],
      },
      {
        title: "和主成分回归、岭回归",
        paragraphs: [
          "主成分回归是先 PCA 再回归，两步分离，方向不看 y。PLS 的方向看 y，预测往往更好，也更容易把噪声标签写进成分。岭回归直接收缩原始系数，不构造潜变量，解释更直接。特征共线但维数没那么夸张时，岭回归通常够用。",
        ],
      },
    ],
    pros: ["方向兼顾预测，不像 PCA 那样可能丢掉小方差信号。", "多输出是同一套分解。", "共线、高维、小样本的经典工具。"],
    cons: ["成分个数要仔细验证，否则比最小二乘更易过拟合。", "潜变量不如原始系数好解释。", "仍然是线性的。"],
    pitfalls: [
      { title: "用全部数据选成分个数再报同一份数据的误差", detail: "成分个数是超参。用交叉验证，测试折不能参与选成分。" },
      { title: "不缩放光谱或计数的强度列", detail: "协方差尺度不等时，第一成分只反映强度，不反映形状。" },
    ],
    knobs: [
      { name: "n_components", hint: "潜得分个数。交叉验证曲线通常先降后升。" },
      { name: "scale", hint: "是否按列标准化。单位不可比时应打开。" },
    ],
    python: [
      {
        filename: "pls.py",
        caption: "20 个共线特征里只有前两个进入 y。PLS 用 2 个成分预测。正式选成分个数要用交叉验证。",
        requires: "scikit-learn",
        code: code(`
          import numpy as np
          from sklearn.cross_decomposition import PLSRegression
          from sklearn.metrics import mean_squared_error
          from sklearn.model_selection import train_test_split
          from sklearn.preprocessing import StandardScaler

          rng = np.random.default_rng(0)
          z = rng.normal(size=(200, 2))
          X = z @ rng.normal(size=(2, 20)) + rng.normal(scale=0.05, size=(200, 20))
          y = z @ np.array([1.0, -0.5]) + rng.normal(scale=0.1, size=200)
          X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=0)
          scaler = StandardScaler().fit(X_train)
          pls = PLSRegression(n_components=2).fit(scaler.transform(X_train), y_train)
          pred = pls.predict(scaler.transform(X_test))
          print("RMSE", round(float(mean_squared_error(y_test, pred) ** 0.5), 3))
        `),
      },
    ],
    related: ["pca", "ridge", "cca"],
    sources: ["Wold、Sjöström、Eriksson, PLS-regression: a basic tool of chemometrics, Chemometrics and Intelligent Laboratory Systems, 2001。"],
  },
  {
    id: "quantile-regression",
    name: "分位数回归",
    nameEn: "Quantile Regression",
    summary: "预测条件分位数而不是条件均值，用检查损失让高估和低估的代价不对称。",
    family: "线性模型",
    tasks: ["regression"],
    libraries: ["scikit-learn"],
    aliases: ["分位数回归", "quantile regression"],
    principle: [
      {
        title: "均值不是唯一要的数",
        paragraphs: [
          "平方损失拟合条件均值。若你要的是「90% 的情况下不超过多少」或中位数，均值会被长尾拉开，而且给不出这个界限。分位数回归直接估计条件 τ 分位数。τ = 0.5 是中位数回归，对离群点比均值稳健；τ = 0.9 把低估的代价设得更高，拟合上尾。",
          "损失是检查函数：残差为正和为负的斜率不同，正斜率是 τ，负斜率是 τ − 1。它是凸的，但在零点不可导，没有最小二乘那种闭式解。线性分位数回归用线性规划。",
        ],
        formula: {
          tex: String.raw`\rho_\tau(u)=u(\tau-\mathbf{1}_{u<0})`,
          caption: "τ 分位数的检查损失。平方损失没有这个不对称的旋钮。",
        },
      },
      {
        title: "几条分位数要一起看",
        paragraphs: [
          "分别拟合 0.1、0.5、0.9 可以得到一条带。各条是分开优化的，可能交叉：预测的 0.9 分位数低于 0.5。这是分位数回归的已知问题，不是数据真的倒序。交叉时不要把三条线当成合法的分布，需要同时估计的模型或事后单调化。",
          "sklearn 的 QuantileRegressor 带 L1 惩罚，alpha 是惩罚强度。特征要标准化，否则惩罚不公平。样本大时线性规划比岭回归慢。",
        ],
      },
      {
        title: "它不是完整的预测分布",
        paragraphs: [
          "一条分位数是分布的一个点。要密度或区间的覆盖率，要么拟合多条并处理交叉，要么用能输出分布的模型（高斯过程、分位数梯度提升、DeepAR）。评估时看该分位数的覆盖：大约 τ 比例的真实值应落在预测之下。覆盖率偏离 τ，就是这条分位数没校准。",
        ],
      },
    ],
    pros: ["直接控制高估和低估的不对称代价。", "中位数回归对离群点稳健。", "不假设噪声是高斯或同方差。"],
    cons: ["不同 τ 分开拟合，分位数可能交叉。", "线性规划比最小二乘慢。", "一条分位数不是整个预测分布。"],
    pitfalls: [
      { title: "用均方误差选择 τ", detail: "均方误差奖励的是均值，不是你设的分位数。用该分位数的检查损失或覆盖率。" },
      { title: "交叉的分位数带拿去报区间", detail: "0.9 低于 0.1 时区间是空的或负的。需要联合估计或单调约束。" },
    ],
    knobs: [
      { name: "quantile", hint: "τ。0.5 是中位数。尾部越极端，有效样本越少，估计越吵。" },
      { name: "alpha", hint: "L1 强度。特征多时用验证集上的检查损失来选。" },
    ],
    python: [
      {
        filename: "quantile_regression.py",
        caption: "异方差噪声：x 越大，波动越大。比较中位数和 0.9 分位数的预测。alpha=0 表示不惩罚。",
        requires: "scikit-learn",
        code: code(`
          import numpy as np
          from sklearn.linear_model import QuantileRegressor

          rng = np.random.default_rng(0)
          x = rng.uniform(0, 3, size=300)
          y = 1.0 + 0.8 * x + rng.normal(scale=0.2 + 0.4 * x)
          X = x.reshape(-1, 1)
          med = QuantileRegressor(quantile=0.5, alpha=0.0, solver="highs").fit(X, y)
          up = QuantileRegressor(quantile=0.9, alpha=0.0, solver="highs").fit(X, y)
          print("median coef", np.round(med.coef_, 3), "q90 coef", np.round(up.coef_, 3))
        `),
      },
    ],
    related: ["linear-regression", "robust-regression", "gaussian-process"],
    sources: ["Koenker 与 Bassett, Regression quantiles, Econometrica, 1978。"],
  },
  {
    id: "poisson-glm",
    name: "泊松回归",
    nameEn: "Poisson Regression",
    summary: "用对数链接预测计数的均值，使均值恒为正，并用泊松似然而不是平方损失。",
    family: "线性模型",
    tasks: ["regression"],
    libraries: ["scikit-learn"],
    aliases: ["Poisson", "GLM", "广义线性模型", "计数回归"],
    principle: [
      {
        title: "计数不是高斯",
        paragraphs: [
          "访问次数、事故数、购买件数是非负整数，方差常常随均值变大。用线性回归加平方损失，预测会变成负数，大计数会主导损失。泊松回归是广义线性模型：线性部分写在对数均值上，log μ = wᵀx + b，因此 μ = exp(wᵀx + b) 恒为正。观测给定均值后服从泊松分布，损失是泊松负对数似然。",
          "泊松分布强制方差等于均值。计数里常见过度离散：方差明显大于均值。这时标准误会过于乐观，点预测也许还行，区间不对。负二项回归给方差多一个散度参数，是下一步。",
        ],
        formula: {
          tex: String.raw`\log\mu(x)=w^\top x+b,\qquad y\mid x\sim\mathrm{Poisson}(\mu(x))`,
          caption: "对数是链接函数。系数是对数均值上的斜率：该特征加 1，均值乘上 e 的该系数次方。",
        },
      },
      {
        title: "暴露时间和偏移",
        paragraphs: [
          "观察了十天和观察了一天的计数不能直接比。把 log(暴露时间) 作为偏移加进线性预测，系数固定为 1，模型拟合的是速率而不是原始计数。sklearn 的 PoissonRegressor 没有通用偏移接口时，可以把暴露写进样本权重的近似，或在线性预测前手工处理。不要把不同暴露的计数混在同一个 y 里还假装同分布。",
          "零很多时，泊松的零概率可能不够低或不够高。零膨胀模型把「结构性的零」和泊松的零分开。先画零的比例和均值，再决定要不要上这个扩展。",
        ],
      },
      {
        title: "系数怎么读",
        paragraphs: [
          "系数在对数尺度上。w_j = 0.1 表示该特征增加 1 个单位，均值约乘 1.105，不是增加 0.1 次。类别用独热编码时，系数是相对参照类的对数速率比。正则仍然需要，sklearn 用 L2，alpha 越大收缩越强。特征尺度不同要标准化，否则惩罚被单位主导；标准化之后系数要翻译回原始单位才能讲给人听。",
        ],
      },
    ],
    pros: ["预测的均值恒为正，符合计数。", "似然对大值和小值的处理比平方损失合理。", "对数链接的系数可以讲成倍数。"],
    cons: ["方差等于均值的假设经常不成立。", "过度离散时区间过窄。", "零膨胀、暴露时间需要额外结构，不是默认参数。"],
    pitfalls: [
      { title: "对计数做普通线性回归", detail: "会出现负的预测，并且平方损失被少数大计数支配。" },
      { title: "过度离散仍用泊松的标准误做决策", detail: "点预测可以保留，区间和 p 值不要用。检查残差方差是否远大于均值。" },
    ],
    knobs: [
      { name: "alpha", hint: "L2 强度。计数特征共线时和岭回归一样需要它。" },
      { name: "链接与暴露", hint: "默认对数链接不要改成恒等，除非你明确想允许线性均值并自己保证非负。" },
    ],
    python: [
      {
        filename: "poisson_glm.py",
        caption: "计数由 log μ = −0.2 + 0.4 x 生成。系数在标准化之后不能直接等于 0.4，这里只看预测是否非负以及平均泊松偏差。",
        requires: "scikit-learn",
        code: code(`
          import numpy as np
          from sklearn.linear_model import PoissonRegressor
          from sklearn.model_selection import train_test_split
          from sklearn.pipeline import make_pipeline
          from sklearn.preprocessing import StandardScaler

          rng = np.random.default_rng(0)
          x = rng.normal(size=400)
          mu = np.exp(-0.2 + 0.4 * x)
          y = rng.poisson(mu)
          X = x.reshape(-1, 1)
          X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=0)
          model = make_pipeline(StandardScaler(), PoissonRegressor(alpha=0.01, max_iter=300))
          model.fit(X_train, y_train)
          pred = model.predict(X_test)
          print("min pred", round(float(pred.min()), 3), "mean pred", round(float(pred.mean()), 3))
        `),
      },
    ],
    related: ["linear-regression", "quantile-regression", "ridge"],
    sources: ["广义线性模型的标准参考是 McCullagh 与 Nelder, Generalized Linear Models, 1989。"],
  },
  {
    id: "robust-regression",
    name: "稳健回归",
    nameEn: "Huber and RANSAC",
    summary: "当少数点远离主体时，用增长较慢的损失或内点共识，避免最小二乘被它们拉走。",
    family: "线性模型",
    tasks: ["regression"],
    libraries: ["scikit-learn"],
    aliases: ["Huber", "RANSAC", "稳健回归"],
    principle: [
      {
        title: "平方损失放大离群点",
        paragraphs: [
          "一个残差若是别人的十倍，平方之后是一百倍，最小二乘会移动整条直线去迁就它。Huber 损失在残差绝对值小于 δ 时仍用平方，大于 δ 时改成线性增长。小残差保持均值估计的效率，大残差不再以二次速度主导。δ 是「从哪开始算离群」的尺度。",
          "RANSAC 不改损失，而改样本。反复随机抽刚好能确定一条直线的最小子集，用这个子集拟合，再数有多少点的残差落在阈值内。内点最多的那次假设被留下，最后可以在全部内点上重拟合。它假设主体是多数，离群点再远也只是不投票。",
        ],
        formula: {
          tex: String.raw`L_\delta(u)=\begin{cases}\frac12 u^2 & |u|\le\delta\\ \delta(|u|-\frac12\delta) & |u|>\delta\end{cases}`,
          caption: "Huber 损失。δ 越小越接近绝对损失，越大越接近平方损失。",
        },
      },
      {
        title: "两种稳健针对的污染不同",
        paragraphs: [
          "Huber 适合存在一些中等离群点、主体仍然是一条线加近似对称噪声的回归。它每个点都参与，只是大残差的权重下降。RANSAC 适合有一小撮完全不属于这个关系的点，例如错误匹配的特征点。若离群比例超过一半，随机抽到的「最小子集」经常是纯离群，RANSAC 的共识假设不成立。",
          "两者都不是检测离群点的专用模型。Huber 的大残差、RANSAC 的外点可以当作诊断，但是阈值依赖 δ 或残差门限，换尺度就变。",
        ],
      },
      {
        title: "尺度先于稳健",
        paragraphs: [
          "δ 和 RANSAC 的 residual_threshold 都有单位。特征或目标没缩放时，阈值是没有意义的数字。先决定 y 的单位，或把 y 标准化后再把预测变回去。标准化统计量本身也会被离群点污染，必要时用中位数和 MAD 而不是均值和标准差。",
        ],
      },
    ],
    pros: ["主体关系不被少数极端点拉走。", "Huber 仍然使用全部样本，效率比直接删点高。", "RANSAC 能丢掉一整团不属于模型的假匹配。"],
    cons: ["δ 或残差阈值要设，设错就要么退回最小二乘，要么丢掉太多内点。", "离群点成为多数时两者都失效。", "系数的常规标准误不再直接可用。"],
    pitfalls: [
      { title: "用被污染的均值和方差做标准化", detail: "缩放已经被离群点撑大，Huber 的 δ 相对变小或变大。用稳健的尺度，或先粗删再缩放。" },
      { title: "把 RANSAC 的外点当成业务异常去处理", detail: "外点只是没服从这条线。它可能是另一个合法的机制，而不是错误数据。" },
    ],
    knobs: [
      { name: "epsilon（Huber）", hint: "sklearn 用 epsilon 表示 δ 相对尺度的倍数。越小越稳健，也越接近中位数回归。" },
      { name: "residual_threshold", hint: "RANSAC 的内点门限。用 y 的稳健尺度的一两倍作起点。" },
    ],
    python: [
      {
        filename: "robust_regression.py",
        caption: "主体是斜率 1 的直线，另有 15 个完全偏离的点。比较最小二乘、Huber 和 RANSAC 的斜率。",
        requires: "scikit-learn",
        code: code(`
          import numpy as np
          from sklearn.linear_model import HuberRegressor, LinearRegression, RANSACRegressor

          rng = np.random.default_rng(0)
          x = rng.uniform(0, 5, size=80)
          y = 1.0 * x + rng.normal(scale=0.2, size=80)
          y[:15] = rng.uniform(10, 15, size=15)
          X = x.reshape(-1, 1)
          ols = LinearRegression().fit(X, y).coef_[0]
          huber = HuberRegressor().fit(X, y).coef_[0]
          ransac = RANSACRegressor(random_state=0).fit(X, y).estimator_.coef_[0]
          print("ols", round(float(ols), 3), "huber", round(float(huber), 3), "ransac", round(float(ransac), 3))
        `),
      },
    ],
    related: ["linear-regression", "quantile-regression", "isolation-forest"],
    sources: ["Huber, Robust estimation of a location parameter, Annals of Mathematical Statistics, 1964。RANSAC：Fischler 与 Bolles, 1981。"],
  },
  {
    id: "perceptron",
    name: "感知机与被动攻击",
    nameEn: "Perceptron and Passive-Aggressive",
    summary: "只在分错时更新线性权重的在线算法；被动攻击用间隔约束控制每一次的步长。",
    family: "线性模型",
    tasks: ["classification"],
    libraries: ["scikit-learn"],
    aliases: ["Perceptron", "感知机", "Passive-Aggressive", "被动攻击"],
    principle: [
      {
        title: "分对了就不动",
        paragraphs: [
          "感知机维持一个线性得分 wᵀx + b。若当前样本已经分对，权重不变；若分错，把权重加上 yx（标签取 ±1），使这个点的得分朝正确方向移动。数据线性可分时，算法在有限步内收敛，步数和间隔有关。不可分时它不会停，会在错分点上永远更新，所以实践中要设最大迭代并打乱顺序。",
          "它没有概率，也没有间隔最大化。同样线性可分的数据，感知机的解依赖样本顺序，不一定是最大间隔的那个。想要间隔和软约束，用 SVM；想要概率，用逻辑回归。",
        ],
        formula: {
          tex: String.raw`w\leftarrow w+y_ix_i\quad\text{当 }y_i(w^\top x_i)\le 0`,
          caption: "经典感知机。分对则这一步是空的。",
        },
      },
      {
        title: "被动攻击约束每一次的改动",
        paragraphs: [
          "被动攻击算法在分对且间隔足够时完全不更新（被动），在间隔不够时更新，但只做能把这个点的间隔拉回到 1 所需的最小改动（攻击），再用 C 限制步长，避免一个噪声点把权重掀翻。它适合流式数据：一次看一个样本，内存不随历史增长。",
          "sklearn 的 PassiveAggressiveClassifier 有几种损失，C 越大越不愿意放松间隔，对噪声越敏感。和感知机一样，特征必须缩放，否则更新被大数值特征主导。",
        ],
      },
      {
        title: "在线学习的位置",
        paragraphs: [
          "两者都是在线线性分类的基线，和用对数损失的 SGDClassifier 属于同一族。对数损失每次都更新，概率更好用；感知机只在错误时更新，实现更瘦。数据若可以反复多轮扫描，批量的逻辑回归通常更稳。数据只能过一遍，或概念会漂移，再用这一类在线更新，并保留一段验证来检测漂移。",
        ],
      },
    ],
    pros: ["更新规则短，适合流式和内存紧的场景。", "线性可分时感知机有收敛保证。", "被动攻击用 C 限制单个噪声点的破坏。"],
    cons: ["没有概率，解依赖样本顺序。", "不可分时感知机不收敛，需要提前停。", "只能表示线性边界。"],
    pitfalls: [
      { title: "不打乱顺序就多轮训练感知机", detail: "按类别排好的数据会让权重先被一大段正类推走。每轮打乱。" },
      { title: "不缩放就比较 C", detail: "被动攻击的步长和特征范数有关。未缩放时 C 的网格没有迁移性。" },
    ],
    knobs: [
      { name: "max_iter 与打乱", hint: "感知机在不可分数据上必须设上限。shuffle=True。" },
      { name: "C", hint: "被动攻击的松弛。越小越保守，单个错点的更新越小。" },
    ],
    python: [
      {
        filename: "perceptron_pa.py",
        caption: "同一份可分性一般的数据上，感知机和被动攻击都只给出类别，不给概率。特征放进标准化。",
        requires: "scikit-learn",
        code: code(`
          from sklearn.datasets import make_classification
          from sklearn.linear_model import PassiveAggressiveClassifier, Perceptron
          from sklearn.metrics import accuracy_score
          from sklearn.model_selection import train_test_split
          from sklearn.pipeline import make_pipeline
          from sklearn.preprocessing import StandardScaler

          X, y = make_classification(n_samples=400, n_features=8, n_informative=4, random_state=0)
          X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=0, stratify=y)
          perc = make_pipeline(StandardScaler(), Perceptron(max_iter=50, random_state=0))
          pa = make_pipeline(StandardScaler(), PassiveAggressiveClassifier(C=0.5, max_iter=50, random_state=0))
          perc.fit(X_train, y_train)
          pa.fit(X_train, y_train)
          print("perceptron", round(float(accuracy_score(y_test, perc.predict(X_test))), 3))
          print("pa", round(float(accuracy_score(y_test, pa.predict(X_test))), 3))
        `),
      },
    ],
    related: ["logistic-regression", "svm", "online-learning"],
    sources: ["Rosenblatt, The perceptron, Psychological Review, 1958。被动攻击：Crammer 等, Online passive-aggressive algorithms, JMLR, 2006。"],
  },
  {
    id: "crf",
    name: "条件随机场",
    nameEn: "Conditional Random Field",
    summary: "直接建模标签序列在给定观测下的条件分布，用全局归一化避免标注偏置。",
    family: "序列模型",
    tasks: ["nlp", "timeseries", "probabilistic"],
    libraries: ["NumPy"],
    aliases: ["CRF", "条件随机场", "线性链 CRF"],
    principle: [
      {
        title: "判别式的序列模型",
        paragraphs: [
          "隐马尔可夫模型生成观测：给定状态才生成字，并且观测在状态条件下独立。标注问题里观测是给定的，我们要的是 P(标签序列 | 观测)。条件随机场直接写这个条件分布。线性链 CRF 的势函数只连相邻标签，以及标签和当前位置的观测特征。",
          "和最大熵马尔可夫模型相比，CRF 的归一化是对整条标签序列求和，不是在每个位置单独归一化。局部归一化会偏向观测特征多的那些状态（标注偏置）。全局归一化避免了这一点，代价是训练时每一步都要跑前向算法。",
        ],
        formula: {
          tex: String.raw`P(y\mid x)=\frac{1}{Z(x)}\exp\sum_t\Big(\lambda^\top f(y_t,y_{t-1},x,t)\Big)`,
          caption: "Z(x) 对所有标签序列求和，由前向算法在线性链上完成。",
        },
      },
      {
        title: "特征是人设计的，解码是维特比",
        paragraphs: [
          "经典 CRF 的力量在特征：词本身、前后缀、是否大写、词典命中。权重 λ 用正则化的条件似然学习，梯度来自「观测到的特征计数减去模型期望计数」，期望由前向-后向给出。解码在学好的势函数上做维特比，和 HMM 相同，只是势不再是概率表。",
          "下面的例子不估计权重，只在给定的一元势和转移势上做维特比，用来看清解码。真正训练序列标注时用 sklearn-crfsuite（pip install sklearn-crfsuite）或 pytorch-crf。神经网络 CRF 把一元势换成 BiLSTM 或 Transformer 的输出，转移势仍然是一个小矩阵。",
        ],
      },
      {
        title: "和逐位置分类的差别",
        paragraphs: [
          "把每个字单独分类会忽略「形容词后面更常接名词」这种转移。CRF 的转移矩阵专门记这件事。若标签之间几乎独立，转移学出来接近均匀，CRF 退化为位置分类，还更慢。序列很短、标签集很大时，转移矩阵的参数数量是标签数的平方，稀有转移估不准。",
        ],
      },
    ],
    pros: ["条件模型，不必为观测建生成分布。", "全局归一化，没有标注偏置。", "线性链上的训练和解码是精确的动态规划。"],
    cons: ["特征要设计，或交给神经网络但仍要序列级训练。", "标签数一大，转移矩阵和动态规划都变贵。", "比逐点分类慢，收益取决于标签是否真的互相约束。"],
    pitfalls: [
      { title: "用逐点准确率忽略非法标签序列", detail: "每个位置都对，串起来仍可能违反转移约束。报告序列级的 F1 或实体级分数。" },
      { title: "在测试句上估计转移再解码", detail: "转移权重只能来自训练。用测试集的标签统计会泄漏。" },
    ],
    knobs: [
      { name: "L1 与 L2", hint: "稀疏特征上 L1 能把无用特征的权重收到零。L2 更稳。" },
      { name: "标签集合", hint: "转移矩阵随标签数平方增长。合并稀有标签再训练。" },
    ],
    python: [
      {
        filename: "crf_viterbi.py",
        caption: "一元势 emit[t, state] 和转移 trans[prev, cur] 已给定，都是对数分数。维特比返回最可能的标签序列。学习权重需 sklearn-crfsuite 或等价库。",
        requires: "NumPy",
        code: code(`
          import numpy as np

          emit = np.log(np.array([
              [0.7, 0.2, 0.1],
              [0.2, 0.6, 0.2],
              [0.1, 0.3, 0.6],
              [0.6, 0.3, 0.1],
          ]))
          trans = np.log(np.array([
              [0.6, 0.3, 0.1],
              [0.2, 0.5, 0.3],
              [0.1, 0.3, 0.6],
          ]))
          length, states = emit.shape
          delta = emit[0] + np.log(np.full(states, 1.0 / states))
          psi = np.zeros((length, states), dtype=int)
          for t in range(1, length):
              scores = delta[:, None] + trans
              psi[t] = np.argmax(scores, axis=0)
              delta = scores.max(axis=0) + emit[t]
          path = np.empty(length, dtype=int)
          path[-1] = int(np.argmax(delta))
          for t in range(length - 2, -1, -1):
              path[t] = psi[t + 1, path[t + 1]]
          print(path.tolist())
        `),
      },
    ],
    related: ["hmm", "logistic-regression", "rnn"],
    sources: ["Lafferty、McCallum、Pereira, Conditional random fields, ICML, 2001。"],
  },
];
