import type { Method } from "../types";
import { code } from "../text";

export const appliedExtraMethods: Method[] = [
  {
    id: "two-tower",
    name: "双塔召回",
    nameEn: "Two-Tower Retrieval",
    summary: "用户塔和物品塔分开编码，用向量内积打分，从而可以预先为全部物品建近邻索引。",
    family: "推荐",
    tasks: ["ranking"],
    libraries: ["PyTorch"],
    aliases: ["双塔", "two-tower", "DSSM"],
    principle: [
      {
        title: "把打分拆成两个向量",
        paragraphs: [
          "精排模型可以看用户和物品的交叉特征，但要对每个候选跑一遍，全库做不到。双塔要求分数是 u(用户) 和 v(物品) 的内积或余弦。物品向量可以离线算好，放进近似最近邻索引；请求来时只算一次用户向量，再检索最近的物品。召回的表达力被限制在内积里，交叉必须发生在各自的编码器内部，或者留给后面的精排。",
          "训练样本通常是点击为正、曝光未点或随机物品为负。随机负样本太容易，模型只学会「流行的东西比较像」；曝光未点更难，也更接近线上。批内其他物品可以当负样本，但流行物品会作为负样本出现太多次，需要频率修正或 logQ 校正。",
        ],
      },
      {
        title: "和矩阵分解的差别",
        paragraphs: [
          "矩阵分解的两侧是可学习的身份向量，冷启动没有向量。双塔的输入可以是侧信息：用户历史序列、物品文本和类目，经嵌入和池化得到向量。新物品只要有内容就能算出 v。只有身份、没有内容时，双塔退化为带神经网络的矩阵分解，冷启动问题还在。",
          "温度或内积的尺度影响 softmax 有多尖。不归一化时，模型可以把向量范数越学越大来提高正样本内积。检索若用余弦，训练时就要归一化并明确温度。",
        ],
      },
      {
        title: "召回指标不是精排指标",
        paragraphs: [
          "双塔优化的是「正样本是否比负样本更靠前」，评估用召回率或命中率，看前几十个里有没有用户随后交互的物品。用精排的 AUC 直接套在双塔上，会忽略索引的近似误差和负采样偏差。",
        ],
      },
    ],
    pros: ["物品向量可预计算，全库召回变成近邻搜索。", "侧信息可以进塔，缓解纯身份模型的冷启动。", "和矩阵分解一样，分数是内积，索引工具成熟。"],
    cons: ["用户和物品的细粒度交叉要留到精排。", "负采样偏差会让模型追逐流行物品。", "不归一化时范数会取代方向。"],
    pitfalls: [
      { title: "只用随机负样本评估", detail: "随机负样本上的命中率很高，不代表在真实候选里排得上。评估要用曝光或后续交互。" },
      { title: "训练内积、线上余弦", detail: "尺度不一致，离线最好的温度到线上全错。训练和检索用同一种相似度。" },
    ],
    knobs: [
      { name: "温度", hint: "归一化向量上的 softmax 温度。过小则只顾最难的负样本。" },
      { name: "负样本来源", hint: "批内、随机、曝光未点，偏差不同。流行度校正要和采样方式一起定。" },
    ],
    python: [
      {
        filename: "two_tower.py",
        caption: "两侧都是嵌入表，分数是内积。真实系统把嵌入换成对侧信息的编码器，检索换成近似最近邻。",
        requires: "PyTorch",
        code: code(`
          import torch
          from torch import nn

          torch.manual_seed(0)
          user_emb = nn.Embedding(20, 8)
          item_emb = nn.Embedding(30, 8)
          opt = torch.optim.Adam(list(user_emb.parameters()) + list(item_emb.parameters()), lr=1e-2)
          users = torch.randint(0, 20, (64,))
          pos = torch.randint(0, 30, (64,))
          neg = torch.randint(0, 30, (64,))
          for _ in range(40):
              u = nn.functional.normalize(user_emb(users), dim=1)
              p = nn.functional.normalize(item_emb(pos), dim=1)
              n = nn.functional.normalize(item_emb(neg), dim=1)
              loss = -torch.log(torch.sigmoid((u * p).sum(1) - (u * n).sum(1))).mean()
              opt.zero_grad()
              loss.backward()
              opt.step()
          print(round(float(loss.detach()), 3))
        `),
      },
    ],
    related: ["matrix-factorization", "deepfm", "lambdamart"],
    sources: ["Yi 等, Sampling-bias-corrected neural modeling for large corpus item recommendations, RecSys, 2019。"],
  },
  {
    id: "deepfm",
    name: "DeepFM",
    nameEn: "DeepFM",
    summary: "同时用因子分解机的二阶交叉和深度网络的高阶交叉，两部分共享同一套嵌入。",
    family: "推荐",
    tasks: ["ranking", "classification"],
    libraries: ["PyTorch"],
    aliases: ["DeepFM", "Wide and Deep", "因子分解机"],
    principle: [
      {
        title: "低阶交叉和高阶交叉分开学",
        paragraphs: [
          "点击率预估里，大量特征是高基数类别。线性模型要人手做交叉，交叉一多就稀疏。因子分解机把每个类别映射成低维向量，二阶交互用向量内积表示，参数量是线性的而不是类别对的平方。深度网络能学更高阶的组合，但在稀疏类别上需要大量数据才稳定。",
          "DeepFM 把两部分加在同一个 logit 上，并且共享嵌入：FM 看到的向量和网络第一层看到的是同一套。Wide & Deep 的思路相近，宽侧是线性（可含人工交叉），深侧是网络，不强制共享 FM 的二阶项。两者都是「记住已经见过的强信号，同时泛化到没见过的组合」。",
        ],
        formula: {
          tex: String.raw`\hat y=\sigma\Big(w_0+\sum_i w_ix_i+\sum_{i<j}\langle v_i,v_j\rangle x_ix_j+f_{\mathrm{DNN}}(x)\Big)`,
          caption: "中间一项是因子分解机，可以用平方技巧在线性时间算完。",
        },
      },
      {
        title: "嵌入维度是容量",
        paragraphs: [
          "维度大，稀有类别的向量噪；维度小，交叉表达不够。稀有类别应降维、共享或用哈希，而不是和头部类别一样的大向量。数值特征要分桶或做归一化后再进嵌入，不要和类别编号混在一个嵌入表里。",
          "标签是点击时负样本远多于正样本。损失用加权交叉熵或焦点损失，评估用 AUC 和对数损失，不要用准确率。",
        ],
      },
      {
        title: "它是精排不是召回",
        paragraphs: [
          "DeepFM 的计算依赖两侧特征同时出现，不能把物品向量全部预先算好再做全库内积。典型位置是召回之后的几百个候选。召回用双塔或矩阵分解，精排再用 DeepFM 或排序树。",
        ],
      },
    ],
    pros: ["二阶交叉有参数共享，比枚举特征对省。", "深度部分补高阶组合，共享嵌入少一套参数。", "点击率场景的标准结构，便于加特征。"],
    cons: ["不能做全库内积召回。", "稀有类别的嵌入仍然不稳。", "深度部分在小数据上容易只是噪声。"],
    pitfalls: [
      { title: "类别编号直接当数值进线性层", detail: "编号没有大小含义。类别走嵌入，数值走归一化或分桶。" },
      { title: "正负样本不平衡仍看准确率", detail: "全猜不点就有很高准确率。用 AUC 或对数损失。" },
    ],
    knobs: [
      { name: "嵌入维度", hint: "常用 8 到 32。类别越稀，维度应越小。" },
      { name: "深度侧的宽度", hint: "数据量不大时，浅网络或不加深度侧，只留 FM。" },
    ],
    python: [
      {
        filename: "deepfm_fm.py",
        caption: "只演示因子分解机的二阶项如何用平方技巧计算。深度侧是在同一嵌入上再叠 MLP，加进 logit 即可。",
        requires: "PyTorch",
        code: code(`
          import torch

          torch.manual_seed(0)
          V = torch.randn(5, 4, requires_grad=True)
          x = torch.randint(0, 2, (16, 5)).float()
          opt = torch.optim.Adam([V], lr=1e-2)
          y = torch.randint(0, 2, (16,)).float()
          for _ in range(30):
              xv = x.unsqueeze(2) * V
              square_of_sum = xv.sum(1).pow(2).sum(1)
              sum_of_square = xv.pow(2).sum(1).sum(1)
              logit = 0.5 * (square_of_sum - sum_of_square)
              loss = torch.nn.functional.binary_cross_entropy_with_logits(logit, y)
              opt.zero_grad()
              loss.backward()
              opt.step()
          print(round(float(loss.detach()), 3))
        `),
      },
    ],
    related: ["two-tower", "logistic-regression", "lambdamart"],
    sources: ["Guo 等, DeepFM: a factorization-machine based neural network for CTR prediction, IJCAI, 2017。Wide & Deep：Cheng 等, 2016。"],
  },
  {
    id: "ranknet",
    name: "RankNet",
    nameEn: "RankNet",
    summary: "用成对的逻辑损失学习文档的相对次序，是 LambdaRank 和 LambdaMART 的前身。",
    family: "排序",
    tasks: ["ranking"],
    libraries: ["PyTorch"],
    aliases: ["RankNet", "成对排序", "LambdaRank"],
    principle: [
      {
        title: "比较的是一对文档",
        paragraphs: [
          "给定同一查询下的两篇文档，若 i 应该排在 j 前面，模型输出分数 s_i、s_j，用 σ(s_i − s_j) 表示模型认为这个次序正确的概率，损失是交叉熵。只优化这个成对概率，不直接优化 NDCG。分数的绝对大小没有意义，加一个常数不改变任何一对的差。",
          "LambdaRank 不改网络，只改反传的梯度大小：一对文档若对换会让 NDCG 变化很多，梯度就放大。于是优化目标仍通过成对逻辑函数反传，但步长对齐列表指标。LambdaMART 把这个梯度用提升树来拟合。本页的代码是 RankNet 的成对损失；列表指标的加权是 LambdaRank 的那一步。",
        ],
        formula: {
          tex: String.raw`L_{ij}=\log\big(1+\exp(-(s_i-s_j))\big)`,
          caption: "i 应排在 j 前时的逻辑损失。标签相同的对不产生损失。",
        },
      },
      {
        title: "样本必须按查询成对",
        paragraphs: [
          "不同查询的分数不能拿来比。构造训练对时只在查询内部连接有偏好差异的文档。随机把全库文档配成对，模型会去拟合查询之间的绝对分数，偏离排序。列表很长时全部成对是平方级，可以采样。",
          "评估用查询内的 NDCG，而不是成对准确率。成对准确率会被大量低相关文档对主导。",
        ],
      },
      {
        title: "和 ListNet 的差别",
        paragraphs: [
          "ListNet 在整个列表上放一个 softmax 分布，让预测分数的分布接近由相关性定义的分布，是列表损失。RankNet 是成对的。列表损失直接看整份名单，成对损失更灵活也更容易被无关对淹没。两者都要求同一查询的文档分组。",
        ],
      },
    ],
    pros: ["只需要成对偏好，不需要校准过的绝对分数。", "实现是逻辑损失，容易接任何打分网络。", "加上 NDCG 的权就是 LambdaRank。"],
    cons: ["不直接优化 NDCG，除非改成 LambdaRank。", "成对数量是平方级。", "分数不可跨查询比较。"],
    pitfalls: [
      { title: "把不同查询的文档配成一对", detail: "偏好只在查询内有定义。跨查询的对会让模型拟合无意义的绝对分。" },
      { title: "用成对准确率选择模型", detail: "和 NDCG 不一致。按查询计算 NDCG 再平均。" },
    ],
    knobs: [
      { name: "成对采样", hint: "优先采相关性差得多的对，或按 Lambda 权重采样。" },
      { name: "列表截断", hint: "只关心前 k 名时，涉及榜尾的对可以降权。" },
    ],
    python: [
      {
        filename: "ranknet.py",
        caption: "一个查询内 6 篇文档，标签越大越应靠前。损失只加在标签严格不同的有序对上。",
        requires: "PyTorch",
        code: code(`
          import torch
          from torch import nn

          torch.manual_seed(0)
          X = torch.randn(6, 4)
          relevance = torch.tensor([3.0, 2.0, 2.0, 1.0, 0.0, 0.0])
          scorer = nn.Linear(4, 1)
          opt = torch.optim.Adam(scorer.parameters(), lr=1e-2)
          for _ in range(50):
              s = scorer(X).view(-1)
              loss = s.new_zeros(())
              count = 0
              for i in range(6):
                  for j in range(6):
                      if relevance[i] > relevance[j]:
                          loss = loss + torch.nn.functional.softplus(-(s[i] - s[j]))
                          count += 1
              loss = loss / count
              opt.zero_grad()
              loss.backward()
              opt.step()
          print(round(float(loss.detach()), 3))
          print(torch.argsort(s.detach(), descending=True).tolist())
        `),
      },
    ],
    related: ["lambdamart", "listnet", "logistic-regression"],
    sources: ["Burges 等, Learning to rank using gradient descent, ICML, 2005。LambdaRank 见 Burges 等, 2006。"],
  },
  {
    id: "listnet",
    name: "ListNet",
    nameEn: "ListNet",
    summary: "把一个查询下的相关性做成分布，让模型分数的 softmax 去匹配它，从而按整份列表训练。",
    family: "排序",
    tasks: ["ranking"],
    libraries: ["PyTorch"],
    aliases: ["ListNet", "列表排序"],
    principle: [
      {
        title: "列表是一个分布",
        paragraphs: [
          "RankNet 看一对。ListNet 把查询内所有文档的相关性通过 softmax 变成一个目标分布，模型分数也同样 softmax，用交叉熵让两个分布接近。排在前面的高相关文档会在 softmax 里占更大的质量，所以顶部错误比底部错误更贵，这和 NDCG 的直觉一致，但目标仍不是 NDCG 本身。",
          "温度会改变分布有多尖。相关性已经是 0、1、2 这种小整数时，直接 softmax 可能太平，实践中会放大相关性再 softmax。放大多少是超参。",
        ],
        formula: {
          tex: String.raw`L=-\sum_i \mathrm{softmax}(y)_i\log\mathrm{softmax}(s)_i`,
          caption: "y 是相关性，s 是模型分数，求和在一个查询内部。",
        },
      },
      {
        title: "分组和填充",
        paragraphs: [
          "每个查询的文档数不同。批训练时要按查询掩码，不能把填充出来的空文档算进 softmax。空文档的分数若是 0，会偷走概率质量。不同查询的损失再平均，避免长查询主导。",
          "和 LambdaMART 相比，ListNet 是可微的列表损失，适合神经网络；LambdaMART 把列表指标的变化塞进树的梯度。数据是表格、希望用树时，仍是 LambdaMART 更常见。",
        ],
      },
      {
        title: "顶部近似",
        paragraphs: [
          "完整排列的概率在列表长时不可算，原始 ListNet 用的是顶部一次的近似：只建模「谁排第一」的分布，也就是上面的 softmax。这不是所有位置的精确 NDCG 梯度。列表特别长时，只在前几十个候选上计算。",
        ],
      },
    ],
    pros: ["一次看到整个查询，不像成对损失那样被无关对淹没。", "实现就是带掩码的交叉熵。", "适合神经网络排序。"],
    cons: ["softmax 目标只是 NDCG 的代理。", "变长列表必须掩码。", "相关性的尺度要调，否则分布太平或太尖。"],
    pitfalls: [
      { title: "填充文档参与 softmax", detail: "填充位置要在 softmax 之前设成负无穷，或用掩码归一化。" },
      { title: "把所有查询的文档放进同一个 softmax", detail: "分布是查询内的。跨查询 softmax 没有排序意义。" },
    ],
    knobs: [
      { name: "相关性温度", hint: "放大 y 让头部文档占更多质量。过大则只顾第一名。" },
      { name: "列表截断", hint: "只在召回后的前 N 个上计算，控制和精排候选一致。" },
    ],
    python: [
      {
        filename: "listnet.py",
        caption: "单查询上的顶部 ListNet。多查询时对每个查询分别 softmax，再对查询取平均。",
        requires: "PyTorch",
        code: code(`
          import torch
          from torch import nn

          torch.manual_seed(0)
          x = torch.randn(5, 3)
          relevance = torch.tensor([3.0, 1.0, 0.0, 2.0, 0.0])
          model = nn.Linear(3, 1)
          opt = torch.optim.Adam(model.parameters(), lr=1e-2)
          for _ in range(40):
              scores = model(x).view(-1)
              loss = torch.nn.functional.cross_entropy(scores, torch.softmax(relevance, dim=0))
              opt.zero_grad()
              loss.backward()
              opt.step()
          print(round(float(loss.detach()), 3))
        `),
      },
    ],
    related: ["ranknet", "lambdamart", "two-tower"],
    sources: ["Cao 等, Learning to rank: from pairwise approach to listwise approach, ICML, 2007。"],
  },
  {
    id: "holt-winters",
    name: "霍尔特-温特斯指数平滑",
    nameEn: "Holt-Winters / ETS",
    summary: "用水平、趋势和季节三条递归平滑序列，季节可以相加，也可以随水平相乘。",
    family: "时间序列",
    tasks: ["timeseries"],
    libraries: ["statsmodels"],
    aliases: ["Holt-Winters", "ETS", "指数平滑", "三次指数平滑"],
    principle: [
      {
        title: "三条状态递归更新",
        paragraphs: [
          "简单指数平滑只有水平，适合没有趋势和季节的序列。霍尔特加上趋势。霍尔特-温特斯再加季节项，季节长度必须事先知道，例如 7 或 12。每一期用预测误差修正水平、趋势和对应的季节因子，平滑系数 α、β、γ 决定修正有多快。",
          "季节若幅度差不多，用加法；若旺季的波动随水平一起变大，用乘法。ETS 框架把误差、趋势、季节的组合写成状态空间模型，可用似然选型和给出区间。霍尔特-温特斯是其中一组常见规格。",
        ],
        formula: {
          tex: String.raw`\hat y_{t+h}=\ell_t+hb_t+s_{t+h-m}`,
          caption: "加法季节的 h 步预测。ℓ 是水平，b 是趋势，s 是季节因子，m 是周期。",
        },
      },
      {
        title: "初始化和周期",
        paragraphs: [
          "季节因子的初始值通常用来自第一个或前两个周期的去趋势序列。历史短于两个完整周期时，季节项估不准，应关掉季节或改用更短的周期。平滑系数可以固定，也可以由极大似然估计。系数贴着 0 表示几乎不更新，贴着 1 表示只相信最近一期。",
          "它没有 ARIMA 那种对残差相关结构的细模型，优势是稳健、好解释、缺测相对好处理。突然的水平变化会让趋势项乱掉，需要阻尼趋势（让趋势逐步衰减）或先做变点检测。",
        ],
      },
      {
        title: "和 ARIMA、Prophet 的位置",
        paragraphs: [
          "许多 ETS 模型与某类 ARIMA 有对应，但季节的参数化不同，实践中不必只留一个。指数平滑是强基线：若神经网络不能稳定打败它，就不要上神经网络。Prophet 把季节写成傅里叶级数，节假日更方便；指数平滑的季节是一个周期内的一组因子，周期短时更直接。",
        ],
      },
    ],
    pros: ["水平、趋势、季节分开，系数有更新速度的含义。", "计算便宜，适合大量序列。", "状态空间形式可以给预测区间。"],
    cons: ["周期必须已知，且最好有两个以上完整周期。", "对结构突变敏感，趋势会被单点带跑。", "乘法季节要求序列为正。"],
    pitfalls: [
      { title: "历史不足两个周期就开季节", detail: "季节因子会把趋势和噪声吃进去。先画季节叠加图。" },
      { title: "用随机切分评估", detail: "平滑状态必须按时间滚动。打乱后的误差没有预测意义。" },
    ],
    knobs: [
      { name: "trend 与 seasonal", hint: "加法或乘法，或关掉。幅度随水平变化用乘法。" },
      { name: "seasonal_periods", hint: "周期长度。周数据常用 7，月数据常用 12。" },
    ],
    python: [
      {
        filename: "holt_winters.py",
        caption: "statsmodels 的 ExponentialSmoothing。下面生成带周季节的序列。pip install statsmodels。",
        requires: "statsmodels",
        code: code(`
          import numpy as np
          from statsmodels.tsa.holtwinters import ExponentialSmoothing

          rng = np.random.default_rng(0)
          t = np.arange(140)
          season = np.array([0, 1, 2, 1, 0, -1, -2], dtype=float)
          y = 10 + 0.05 * t + season[t % 7] + rng.normal(scale=0.3, size=140)
          fit = ExponentialSmoothing(y, trend="add", seasonal="add", seasonal_periods=7).fit()
          forecast = fit.forecast(7)
          print(np.round(forecast, 2))
        `),
      },
    ],
    related: ["arima", "prophet", "changepoint"],
    sources: ["Hyndman 与 Athanasopoulos, Forecasting: Principles and Practice，ETS 一章。Winters, 1960。"],
  },
  {
    id: "nhits",
    name: "N-HiTS",
    nameEn: "N-HiTS",
    summary: "用多层全连接块分别预测不同尺度的回看和未来，再用残差把多步预测加起来。",
    family: "时间序列",
    tasks: ["timeseries"],
    libraries: ["PyTorch"],
    aliases: ["N-HiTS", "N-BEATS", "多步预测"],
    principle: [
      {
        title: "多步预测不必自回归",
        paragraphs: [
          "用循环网络一步步滚下去，误差会累积，也很难专门照顾长期季节。N-BEATS 和 N-HiTS 直接输出未来一整段，每个块同时输出两样东西：对输入窗口的回看（backcast）和对未来的预测（forecast）。下一块看到的是输入减去回看的残差，最终预测是各块预测之和。",
          "N-HiTS 在这个残差结构上加了多尺度：不同的块用不同的池化或抽样看更长或更短的历史，使有的块负责趋势，有的块负责短季节。它不是又一个 LSTM。归纳偏置是残差加多尺度，而不是隐状态。",
        ],
      },
      {
        title: "基函数可以限制形状",
        paragraphs: [
          "块的输出可以是自由的向量，也可以是少量系数去线性组合多项式或傅里叶基。有基函数时，预测更平滑、更好解释，表达力更低。自由向量在数据多时更准，也更容易拟合噪声。深度时序预测那一页把 N-BEATS 和 DeepAR 放在一起做了总览；这里强调的是残差多步头本身。",
          "切分必须按时间。标准化只用训练段。多序列可以共享块的权重，每条序列仍用自己的窗口。",
        ],
      },
      {
        title: "和指数平滑比什么",
        paragraphs: [
          "N-HiTS 的容量远大于霍尔特-温特斯，数据短时会输给平滑，还更难解释。它适合有许多相关序列、季节不止一个、或协变量可以拼进窗口的场合。评估用滚动起点的多步误差，不要只报拟合窗口里的损失。",
        ],
      },
    ],
    pros: ["一次输出整个预测段，没有自回归曝光偏差。", "残差块可以分工不同尺度。", "不依赖循环，训练可以并行。"],
    cons: ["比指数平滑难解释，小数据上不一定更好。", "窗口和预测长度要事先固定。", "自由输出头容易过拟合噪声。"],
    pitfalls: [
      { title: "用含测试段的统计量做归一化", detail: "多步预测对水平很敏感。均值和方差只能来自每个预测起点之前。" },
      { title: "只看单步损失就宣称多步有效", detail: "模型可以一步很准、视野末端崩掉。按视野分别报误差。" },
    ],
    knobs: [
      { name: "块的个数与下采样率", hint: "不同下采样对应不同尺度。只留一个尺度就失去 N-HiTS 的要点。" },
      { name: "预测长度", hint: "和业务视野一致。训练的损失权重要覆盖末端，不要被第一步主导。" },
    ],
    python: [
      {
        filename: "nhits_toy.py",
        caption: "两个块都输出回看和未来，第二块看的是残差。这是结构演示，不是完整的多尺度池化实现。",
        requires: "PyTorch",
        code: code(`
          import torch
          from torch import nn

          class Block(nn.Module):
              def __init__(self, lookback, horizon, width=32):
                  super().__init__()
                  self.fc = nn.Linear(lookback, width)
                  self.backcast = nn.Linear(width, lookback)
                  self.forecast = nn.Linear(width, horizon)

              def forward(self, x):
                  h = torch.relu(self.fc(x))
                  return self.backcast(h), self.forecast(h)

          torch.manual_seed(0)
          lookback, horizon = 24, 6
          b1, b2 = Block(lookback, horizon), Block(lookback, horizon)
          opt = torch.optim.Adam(list(b1.parameters()) + list(b2.parameters()), lr=1e-3)
          t = torch.arange(lookback + horizon).float()
          series = torch.sin(2 * torch.pi * t / 12)
          x, y = series[:lookback], series[lookback:]
          for _ in range(60):
              back1, fore1 = b1(x)
              back2, fore2 = b2(x - back1)
              loss = (fore1 + fore2 - y).pow(2).mean()
              opt.zero_grad()
              loss.backward()
              opt.step()
          print(round(float(loss.detach()), 4))
        `),
      },
    ],
    related: ["deep-forecast", "holt-winters", "mlp"],
    sources: ["Challu 等, N-HiTS: neural hierarchical interpolation for time series forecasting, AAAI, 2023。N-BEATS：Oreshkin 等, ICLR, 2020。"],
  },
  {
    id: "changepoint",
    name: "变点检测",
    nameEn: "Change-Point Detection",
    summary: "寻找序列统计性质突然改变的时刻，而不是给每个时刻一个平滑的预测。",
    family: "时间序列",
    tasks: ["timeseries", "anomaly"],
    libraries: ["NumPy"],
    aliases: ["变点", "change point", "PELT", "二分分割"],
    principle: [
      {
        title: "分段平稳，而不是全局一个模型",
        paragraphs: [
          "均值、方差或斜率在某个未知时刻跳变，整段拟合一个 ARIMA 或一条趋势会两边都不对。变点检测把时间切成几段，每段内部用一个简单代价（例如段内平方误差），段的个数或跳变的惩罚由你控制。代价下降必须超过惩罚，才允许多一个变点，否则会把每个噪声尖峰都当成变点。",
          "二分分割是贪心：先找一个使两段代价之和最小的切点，再对子段重复。它快，但不保证全局最优。PELT 在惩罚合适时能用剪枝做精确搜索，复杂度接近线性。下面实现的是二分分割，便于看清代价和切点。生产环境常用 ruptures 库，pip install ruptures。",
        ],
      },
      {
        title: "在线与离线",
        paragraphs: [
          "离线方法看完整段历史，适合复盘。在线方法每来一个点决定是否报警，例如 CUSUM：累积偏差超过阈值就报。在线阈值对应平均运行长度，也就是误报前平均能撑多久，不是一个可以事后在同一段数据上调到刚好的数。",
          "变点和异常点不同。异常点是个别观测偏离，变点之后的机制持续不同。把变点后面的整段都标成异常，处理方式会错。",
        ],
      },
      {
        title: "代价函数决定你在找什么变化",
        paragraphs: [
          "段内平方误差找的是均值变化。方差变化需要别的代价，例如段内高斯负对数似然同时含均值和方差。分布自由的非参数代价更灵活，也更吃样本。先写清楚要检测的是水平、方差还是相关结构，再选代价。",
        ],
      },
    ],
    pros: ["直接回答「从哪一天开始不一样了」。", "惩罚项控制变点个数，避免每点都切。", "二分分割容易实现和调试。"],
    cons: ["贪心分割不是全局最优。", "代价函数设错就会找错类型的变化。", "在线阈值不能在报警数据上无偏地调。"],
    pitfalls: [
      { title: "不设惩罚，按代价最小无限切", detail: "切得越细，段内平方误差越小。必须有每增加一个变点的惩罚，或事先限制个数。" },
      { title: "在被检测出来的同一段上报告显著性", detail: "切点是选出来的。要评估就用后一段没参与选择的数据，或用专门的选择后推断。" },
    ],
    knobs: [
      { name: "最大变点数或惩罚", hint: "二者取一。惩罚越大，变点越少。" },
      { name: "段的最小长度", hint: "太短的段无法估计均值。短于一个业务周期的切分通常不可信。" },
    ],
    python: [
      {
        filename: "changepoint.py",
        caption: "均值在 40 和 70 处跳变。二分分割找两个切点。完整的 PELT 可用 ruptures。",
        requires: "NumPy",
        code: code(`
          import numpy as np

          rng = np.random.default_rng(0)
          y = np.concatenate([
              rng.normal(0, 0.4, 40),
              rng.normal(2, 0.4, 30),
              rng.normal(-1, 0.4, 30),
          ])

          def sse(a, b):
              seg = y[a:b]
              return float(np.sum((seg - seg.mean()) ** 2))

          def best_split(a, b):
              best, at = None, None
              for k in range(a + 5, b - 5):
                  cost = sse(a, k) + sse(k, b)
                  if best is None or cost < best:
                      best, at = cost, k
              return at

          cuts = []
          segments = [(0, len(y))]
          for _ in range(2):
              gains = []
              for a, b in segments:
                  k = best_split(a, b)
                  if k is None:
                      continue
                  gain = sse(a, b) - sse(a, k) - sse(k, b)
                  gains.append((gain, a, b, k))
              gain, a, b, k = max(gains)
              cuts.append(k)
              segments.remove((a, b))
              segments.extend([(a, k), (k, b)])
          print(sorted(cuts))
        `),
      },
    ],
    related: ["holt-winters", "arima", "isolation-forest"],
    sources: ["Killick、Fearnhead、Eckley, Optimal detection of changepoints with a linear computational cost, JASA, 2012，PELT。"],
  },
  {
    id: "gcn",
    name: "图卷积网络",
    nameEn: "Graph Convolutional Network",
    summary: "用归一化的邻接矩阵对邻居特征做加权平均，再乘权重，层数就是扩散的步数。",
    family: "图神经网络",
    tasks: ["graph", "classification"],
    libraries: ["PyTorch"],
    aliases: ["GCN", "图卷积"],
    principle: [
      {
        title: "一阶邻域上的线性滤波",
        paragraphs: [
          "节点特征矩阵是 H，加了自环的邻接是 Ã = A + I。对 Ã 做对称归一化，得到 D̃⁻¹ᐟ² Ã D̃⁻¹ᐟ²，每一行是「自己和邻居」的加权平均，度数高的邻居权重被压低，避免枢纽节点主导。再右乘可学习的 W。这就是一层 GCN。堆两层，每个节点能看到两跳之内的信息。",
          "它假设相连的节点应更相似。异配图（相连节点标签相反）上，平均邻居会把信号抹掉。此时需要能区分自身和邻居的模型，而不是更深层的同一种平均。",
        ],
        formula: {
          tex: String.raw`H'=\tilde D^{-1/2}\tilde A\tilde D^{-1/2}HW`,
          caption: "Ã = A + I，D̃ 是 Ã 的度矩阵。不加自环时节点会丢掉自己的特征。",
        },
      },
      {
        title: "过度平滑",
        paragraphs: [
          "层数变多，重复平均让所有节点的表示趋向同一个向量，分类变差。这不是普通的过拟合，训练损失也会变差。两到三层是常见起点。残差连接、跳跃知识到初始特征，是缓解手段，不是把层数加到几十层的许可证。",
          "训练大图时不能每次全图相乘。邻居采样或按子图训练是工程问题，采样分布会改变归一化的含义，论文里的全图公式和实现里的采样公式要分清。",
        ],
      },
      {
        title: "切分",
        paragraphs: [
          "随机遮住节点再预测，它的邻居大多仍是训练节点，信息沿边泄漏。更严格的是按时间或按归纳设定：测试节点及其边在训练时不可见。转导设定（同一张图上遮住标签）和归纳设定的数字不能比。",
        ],
      },
    ],
    pros: ["公式短，是图上的默认基线。", "归一化减轻枢纽节点的影响。", "两跳之内的平滑标签很合适。"],
    cons: ["异配图上平均邻居是错的归纳偏置。", "深层过度平滑。", "全图相乘不适合超大图。"],
    pitfalls: [
      { title: "忘记自环", detail: "节点自己的特征在第一层就被邻居替换。除非特征本身无用，否则加自环。" },
      { title: "用转导切分的准确率宣称归纳能力", detail: "测试节点若已在训练图里，模型见过它的邻居结构。归纳测试要把节点拿掉。" },
    ],
    knobs: [
      { name: "层数", hint: "2 或 3。再深先加残差，而不是直接堆。" },
      { name: "隐藏维与 dropout", hint: "图小、标签少时，宽网络会记住邻域。dropout 和权重衰减一起用。" },
    ],
    python: [
      {
        filename: "gcn.py",
        caption: "四个节点的玩具图。真实训练用 PyG 或 DGL 处理稀疏乘。这里把归一化邻接写明。",
        requires: "PyTorch",
        code: code(`
          import torch
          from torch import nn

          A = torch.tensor([[0, 1, 1, 0], [1, 0, 1, 0], [1, 1, 0, 1], [0, 0, 1, 0]], dtype=torch.float)
          A_hat = A + torch.eye(4)
          deg = A_hat.sum(1)
          D_inv_sqrt = torch.diag(deg.pow(-0.5))
          A_norm = D_inv_sqrt @ A_hat @ D_inv_sqrt
          X = torch.eye(4)
          y = torch.tensor([0, 0, 1, 1])

          class GCN(nn.Module):
              def __init__(self):
                  super().__init__()
                  self.w1 = nn.Linear(4, 4)
                  self.w2 = nn.Linear(4, 2)

              def forward(self, x):
                  h = torch.relu(A_norm @ self.w1(x))
                  return self.w2(A_norm @ h)

          model = GCN()
          opt = torch.optim.Adam(model.parameters(), lr=0.05)
          for _ in range(40):
              loss = nn.functional.cross_entropy(model(X), y)
              opt.zero_grad()
              loss.backward()
              opt.step()
          print(round(float(loss.detach()), 3))
        `),
      },
    ],
    related: ["gat", "graphsage", "label-propagation"],
    sources: ["Kipf 与 Welling, Semi-supervised classification with graph convolutional networks, ICLR, 2017。"],
  },
  {
    id: "gat",
    name: "图注意力网络",
    nameEn: "Graph Attention Network",
    summary: "邻居的权重不由度预先定死，而由两端特征算出来的注意力决定。",
    family: "图神经网络",
    tasks: ["graph", "classification"],
    libraries: ["PyTorch"],
    aliases: ["GAT", "图注意力"],
    principle: [
      {
        title: "注意力代替固定归一化",
        paragraphs: [
          "GCN 的权重只看图结构：度越大，每个邻居分到的越少，与特征无关。GAT 对每个邻居算一个分数，通常是两端特征变换后拼接，再过一个向量和 LeakyReLU，然后在该节点的邻居（含自己）上 softmax。不同节点、不同邻居可以有不同权重。多头把这个过程做几次再拼接或平均。",
          "注意力不等于可解释的重要性。它是为当前任务训练出来的系数，换一个标签可能完全不同。度归一化的归纳偏置被拿掉了，小数据上 GAT 比 GCN 更容易过拟合。",
        ],
      },
      {
        title: "计算与稳定性",
        paragraphs: [
          "每个边都要算分数，成本随边数增长，常数比稀疏矩阵乘 GCN 大。注意力在邻居很多时会变尖或变平，取决于特征和初始化。有工作表明早期 GAT 的注意力在某些图上接近均匀，表达力没有理论上看起来那么多。使用时要看注意力是不是真的非均匀，而不是只看精度比 GCN 高零点几个点。",
          "仍会过度平滑：多层注意力若都接近均匀，效果和多层平均一样。层数同样不宜深。",
        ],
      },
      {
        title: "什么时候比 GCN 值得",
        paragraphs: [
          "邻居的类型差很多，例如引用网络里只有一部分引用和当前任务有关，注意力有机会压低其余边。图是同配且规则的，GCN 的固定权重已经够，还更稳。异配图上，标准 GAT 仍在聚合邻居，只是权重不同，不一定能解决「邻居标签相反」；需要显式区分自身与邻居的结构。",
        ],
      },
    ],
    pros: ["权重随特征变化，不依赖预先的度归一化。", "多头提供多组邻居加权。", "和 Transformer 的注意力是同一想法，限制在图的边上。"],
    cons: ["比 GCN 慢，小图上更容易过拟合。", "注意力可能学成接近均匀，多出来的容量是空的。", "深层同样过度平滑。"],
    pitfalls: [
      { title: "不把自身算进注意力的归一化", detail: "softmax 的分母应包含自身和邻居。漏掉自身，节点无法保留自己的特征。" },
      { title: "用注意力权重解释因果重要性", detail: "权重是拟合当前损失的结果，不是干预某个邻居会怎样。" },
    ],
    knobs: [
      { name: "头数", hint: "常用 4 或 8。头太多而隐藏维太小，单头没有容量。" },
      { name: "dropout", hint: "加在注意力系数和特征上。小图尤其需要。" },
    ],
    python: [
      {
        filename: "gat.py",
        caption: "单头、四个节点。注意力在自身和邻居上 softmax。多头是把这个模块复制几次再拼接。",
        requires: "PyTorch",
        code: code(`
          import torch
          from torch import nn

          torch.manual_seed(0)
          A = torch.tensor([[1, 1, 1, 0], [1, 1, 1, 0], [1, 1, 1, 1], [0, 0, 1, 1]], dtype=torch.bool)
          X = torch.randn(4, 6)
          W = nn.Linear(6, 4, bias=False)
          a = nn.Linear(8, 1, bias=False)
          opt = torch.optim.Adam(list(W.parameters()) + list(a.parameters()), lr=0.05)
          y = torch.tensor([0, 0, 1, 1])
          for _ in range(40):
              H = W(X)
              scores = []
              for i in range(4):
                  neigh = torch.nonzero(A[i], as_tuple=False).view(-1)
                  cat = torch.cat([H[i].expand(len(neigh), -1), H[neigh]], dim=1)
                  e = torch.nn.functional.leaky_relu(a(cat).view(-1), 0.2)
                  alpha = torch.softmax(e, dim=0)
                  scores.append(alpha @ H[neigh])
              logits = torch.stack(scores) @ torch.eye(4, 2)
              loss = nn.functional.cross_entropy(logits, y)
              opt.zero_grad()
              loss.backward()
              opt.step()
          print(round(float(loss.detach()), 3))
        `),
      },
    ],
    related: ["gcn", "transformer", "graphsage"],
    sources: ["Veličković 等, Graph attention networks, ICLR, 2018。"],
  },
  {
    id: "graphsage",
    name: "GraphSAGE",
    nameEn: "GraphSAGE",
    summary: "从每个节点采样固定数量的邻居并聚合，从而可以归纳到训练时没见过的节点。",
    family: "图神经网络",
    tasks: ["graph", "representation"],
    libraries: ["PyTorch"],
    aliases: ["GraphSAGE", "图采样聚合"],
    principle: [
      {
        title: "聚合函数代替整张邻接矩阵",
        paragraphs: [
          "GCN 用整张图的归一化邻接做一次乘法，测试节点最好训练时就在图里。GraphSAGE 为每个节点采样固定数量的邻居，用均值、池化或 LSTM 把邻居特征合成一个向量，再和自身特征拼接后做线性变换。层数等于采样的跳数。采样数固定，计算量不随某个节点的真实度数爆炸。",
          "均值聚合最常见。它和 GCN 的差别在于：自身特征通常被单独拼接，而不是和邻居混在同一次平均里，因此模型可以学「我自己」和「我的邻居」的不同用法。这对异配图更重要。",
        ],
      },
      {
        title: "归纳而不是转导",
        paragraphs: [
          "训练目标可以是无监督的：邻近节点的表示应比随机节点更近。也可以是有监督的节点分类。关键是参数只在聚合函数里，不在一张固定的节点嵌入表里。新节点到来时，只要能读到它的特征和邻居，就能算出表示，不必重训整张图。",
          "采样带来方差。训练时每步采样不同邻居，预测时可以多采样几次再平均，或在小图上改用全部邻居。评估归纳能力时，测试节点不能出现在训练图的采样里。",
        ],
      },
      {
        title: "采样会改变邻居分布",
        paragraphs: [
          "高度节点被采样的机会和低度节点不同，若实现按边均匀抽，枢纽的邻居会被抽到更多。论文和库的采样分布要和你以为的「均匀邻居」核对。深度两跳以上，采样节点数按扇出相乘，批会迅速变大，所以跳数和每跳样本数要一起算内存。",
        ],
      },
    ],
    pros: ["新节点可以前向，不必重训嵌入表。", "自身与邻居分开聚合，比纯平均更灵活。", "扇出固定，度数很高时也好预算。"],
    cons: ["采样方差使训练比全图 GCN 吵。", "跳数和扇出相乘，深层仍然贵。", "无监督目标若只拉近随机负样本，表示可能只反映流行度。"],
    pitfalls: [
      { title: "测试节点的边在训练损失里出现", detail: "那就不是归纳。划分时先去掉测试节点再构图。" },
      { title: "推理仍用训练时的小扇出", detail: "小扇出的方差会直接进评估。推理可以对邻居取平均或加大采样。" },
    ],
    knobs: [
      { name: "每跳采样数", hint: "第一跳可以大一些，第二跳小一些，控制展开后的节点数。" },
      { name: "聚合器", hint: "均值最稳。池化表达力更强，也更易过拟合。" },
    ],
    python: [
      {
        filename: "graphsage.py",
        caption: "均值聚合加自身拼接。示例用全部邻居；大图上把 neigh 换成随机子集。",
        requires: "PyTorch",
        code: code(`
          import torch
          from torch import nn

          torch.manual_seed(0)
          X = torch.randn(5, 6)
          neigh = [torch.tensor([1, 2]), torch.tensor([0, 2]), torch.tensor([0, 1, 3]), torch.tensor([2, 4]), torch.tensor([3])]
          self_lin = nn.Linear(6, 4)
          neigh_lin = nn.Linear(6, 4)
          head = nn.Linear(4, 2)
          opt = torch.optim.Adam(list(self_lin.parameters()) + list(neigh_lin.parameters()) + list(head.parameters()), lr=0.05)
          y = torch.tensor([0, 0, 0, 1, 1])
          for _ in range(40):
              outs = []
              for i in range(5):
                  pooled = X[neigh[i]].mean(0)
                  outs.append(torch.relu(self_lin(X[i]) + neigh_lin(pooled)))
              logits = head(torch.stack(outs))
              loss = nn.functional.cross_entropy(logits, y)
              opt.zero_grad()
              loss.backward()
              opt.step()
          print(round(float(loss.detach()), 3))
        `),
      },
    ],
    related: ["gcn", "gat", "two-tower"],
    sources: ["Hamilton、Ying、Leskovec, Inductive representation learning on large graphs, NeurIPS, 2017。"],
  },
];
