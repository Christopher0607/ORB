# Topstep 全自动接入指南

把 EMA 开盘动量策略接到 Topstep 上自动交易。从买账户开始，到机器人跑起来。

---

## 0. 先读这三条，不然会白折腾

### ⚠ 一：网上教你的那套架构很可能违规

搜「TradingView Topstep 自动化」出来的基本都是
**TradingView → PickMyTrade / AWS Lambda / VPS → Topstep**。

Topstep 官方 API 文档写得很清楚：

> **所有交易活动必须源自你的个人设备。禁止使用 VPS、VPN 和远程服务器。**
> 你的服务器可以观察和记录，但**不能交易**。

那些中介服务是有商业动机推销的第三方，不是 Topstep 官方渠道。
**本仓库不提供任何云端转发方案。** 下单进程必须跑在你自己的电脑上。

### ⚠ 二：Pine 脚本装不进 TopstepX

TopstepX 内嵌的是**授权的** TradingView 图表控件 ——
不能连接你的 TradingView 账号，也不支持第三方自定义指标。

所以这是**双屏**：`tradingview.com` 看图，本机机器人下单。两者不直接通信。

### ⚠ 三：拿到 Live Funded Account 那天，必须关掉自动化

| 阶段 | API 自动化 |
|---|---|
| Trading Combine | ✅ 允许 |
| Express Funded Account (XFA) | ✅ 允许 |
| **Live Funded Account (LFA)** | ❌ **禁止** |

拿到 LFA 之后继续跑机器人 = 违规。把 `--live` 换成 `--dry-run`，改手动下单。

---

## 1. 架构

```
        你的电脑（唯一允许下单的地方）
        ┌──────────────────────────────────────────────┐
        │                                              │
  ┌─────┴──────┐                        ┌──────────────┴────────┐
  │ 浏览器      │                        │  run_live.py          │
  │ TradingView│                        │  ├ 拉 5m K 线          │
  │ + Pine 面板 │  ← 人工监督，不是执行 →  │  ├ 复用回测同一套信号   │
  │            │                        │  ├ 过风控闸门          │
  └────────────┘                        │  └ 下单（带服务端止损） │
                                        └──────────┬────────────┘
                                                   │ HTTPS
                                        ┌──────────▼────────────┐
                                        │  api.topstepx.com     │
                                        │  服务端 bracket 止损   │←── 机器人崩了
                                        └───────────────────────┘     它还在
```

**信号不重写**：`live/session_live.py` 把实时 K 线拼成 `orb.data.Session`，
喂给回测用的同一个 `EmaOpenStrategy`。`--replay` 会验证这一点。

---

## 2. 从零开始

### 2.1 买 Combine

去 [topstep.com](https://www.topstep.com) 买 **$50K Trading Combine**。

选 **Standard（$49/月）**，不要选 No Activation Fee（$85/月）。
理由在研究报告里：解析临界点是「月数 + reset 次数 > 4.14 时 Standard 更便宜」，
而这个策略一次尝试中位数要 102 个交易日 ≈ 5 个月，2 手时期望 12.3 个月，远超临界点。

**Responsible Trading Advantage 打开。** 它加一条 $1,000 日亏上限，
但我们每天最多一笔、止损约 $60（2 手），这条约束**永远碰不到**；
换来的双倍出金上限是白给的。

### 2.2 订阅 TopstepX API

在 TopstepX 里 → Settings → API。$29/月，**用码 `topstep` 打五折到 $14.50**。

拿到 API key 后立刻存进环境变量，**不要写进任何文件**：

```bash
# ~/.zshrc 或 ~/.bashrc
export TOPSTEPX_USERNAME="你的用户名"
export TOPSTEPX_API_KEY="你的key"
```

### 2.3 TradingView 设置

1. 新建图表，符号 **`NQ1!`**（或 `MNQ1!`）
2. **周期切到 5 分钟**
3. **时段切到完整电子盘**（不是 RTH-only）—— 这一步最容易错，见下
4. Pine 编辑器 → 打开 `pine/ema_open_dashboard.pine` 的内容 → 保存 → 添加到图表
5. 面板参数里把「手数」设成 2、「每点美元」设成 2（MNQ）

**怎么确认时段对了**：看面板最后一行「时段检查」。
5 分钟图完整时段应该是 **~276 根/天**；如果显示 ~78 根就是 RTH-only，
会在图上打红色警告。

> 为什么这条这么重要：EMA12 和 ATR14 跑在 24 小时连续序列上。
> RTH-only 的 EMA 是**另一个数**，会给出不同信号，**而且不会报任何错**。
> 机器人侧也有同样的检查（`session_bars < 150` 直接拒单）。

### 2.4 本机安装

```bash
git clone <这个仓库>
cd ORB
uv venv && uv pip install -e ".[dev]"
```

### 2.5 验证：先跑 replay

**这一步不要跳。** 它用实盘代码路径跑历史数据，逐日对比回测结果：

```bash
uv run python scripts/run_live.py --replay
```

必须看到：

```
compared 2748 days
  direction matches : 2748 / 2748
  entry matches     : 2748 / 2748
  stop distance     : 2748 / 2748
  mismatches        : 0

PASS - the live signal path reproduces the backtest exactly
```

有任何 mismatch 就**不要往下走**。

### 2.6 空跑

```bash
uv run python scripts/run_live.py --dry-run
```

在 09:30–09:40 ET 之间跑。它会算信号、过闸门、打印「本来会下什么单」，但不发单。
**连着跑一两周**，每天拿它的输出和 TradingView 面板对一下，确认方向和止损价一致。

### 2.7 上真单

```bash
uv run python scripts/run_live.py --live --contracts 2
```

会要求你手打 `trade live` 确认。

---

## 3. 日常流程

| 时间 (ET) | 事情 |
|---|---|
| 09:25 | 启动 `run_live.py --live`，确认打印的账户状态和缓冲 |
| 09:35 | 信号计算 + 下单（带服务端止损） |
| 盘中 | 机器人轮询持仓；止损在 Topstep 服务器上 |
| 15:35 | 定时平仓 |
| 收盘后 | 看 `out/live_audit.jsonl`；用 TopstepX 对一下当日盈亏 |

**急停**：在仓库根目录 `touch STOP`。机器人会停止开新仓并平掉现有仓。

---

## 4. 机器人的风控闸门

任何一条不过就**拒单**（不是警告）：

| 闸门 | 逻辑 |
|---|---|
| 急停 | `STOP` 文件存在 |
| 已有持仓 | 拒绝叠仓 |
| 今日已交易 | 每天最多一笔 |
| 时钟偏差 | 超 30 秒拒单（信号定义在某一分钟上，晚了就是另一个价） |
| 时段检查 | 当日 K 线数 < 150 根，疑似 RTH-only |
| **回撤缓冲** | **剩余缓冲 − 安全垫 < 最坏亏损 → 自动减仓或拒单** |
| 日亏上限 | 同上，按 $1,000 减仓 |
| 手数上限 | 50 micro |

**缓冲闸门是最重要的一条。** 研究发现这个策略不会死于单笔亏损
（2 手最坏单日约 $60，离 $1,000 极远），而是死于**连亏累积吃掉 $2,000 回撤额度**。
所以风险是按「剩余缓冲」算的，不是按固定风险预算。

---

## 5. 为什么止损挂在服务端

下单时用 `stopLossBracket` 把止损直接挂在 Topstep 服务器上，不由机器人维护。

**机器人崩了、网断了、电脑睡了、Python 抛异常了 —— 止损都还在。**

这是整套设计里最重要的一条。本地维护止损的方案在任何一次意外中都会裸奔。

---

## 6. 故障排查

| 症状 | 原因 / 处理 |
|---|---|
| `set TOPSTEPX_USERNAME and TOPSTEPX_API_KEY` | 环境变量没生效，重开终端 |
| `authentication returned no token` | key 错了，或 API 订阅过期 |
| `no contract matched 'MNQ'` | 合约换月了，用 `--contract-id` 显式指定 |
| `MNQ is ambiguous` | 同上，脚本拒绝猜（下错合约比不下单更糟） |
| `feed returned 78 bars ... regular-hours only` | 数据源给的是 RTH，检查合约和 `live` 参数 |
| `too late: 09:41 ET` | 启动晚了。信号窗口是 09:34 + 3 分钟 |
| `drawdown buffer $X is inside the safety margin` | 亏太多了，账户快爆了。这是保护，不是 bug |
| `could not flatten` | **立刻手动去 TopstepX 平仓**。服务端止损还在，但别赌 |
| Pine 面板显示「⚠ 仅 78 根」 | 图表时段错了，切完整电子盘 |

---

## 7. 开跑前，请向 Topstep 客服书面确认这几条

规则会变，我查到的是 2026 年 8 月的状态。**要邮件回复，不要电话口头。**

1. 我在自己的个人电脑上跑一个通过 TopstepX API 下单的程序，每个交易日最多一笔，
   持仓约 6 小时 —— 这在 **Trading Combine** 和 **Express Funded Account** 上是否合规？
2. 「所有交易活动必须源自个人设备」这条，家用宽带 + 本机进程是否满足？
   如果我的电脑通过公司 VPN 上网会不会被判违规？
3. 自动化订单是否需要按 **CME Rule 575** 打 `isAutomated` 标记？
   这个标记是平台侧自动加，还是需要我在 API 请求里设置？
4. **Max Loss Limit ($2,000)** 是按**日终结算余额**跟随，还是按**盘中未实现权益峰值**跟随？
   （这一条差 7 个百分点的通过率，官网截图没写）
5. 拿到 **Live Funded Account** 之后，API 自动化是否必须完全停止？
   保留只读的行情/持仓查询是否可以？

---

## 8. 已知局限

- **出金阶段的规则我无法确认**：payout 上限、缓冲、提现间隔都是假设。
- **当日盈亏是机器人估算的**，以 TopstepX 后台为准。`out/live_state.json` 可以手工改。
- **没有实盘验证**：这套代码从没在真实账户上跑过。`--replay` 只证明信号逻辑与回测一致，
  不证明报单、成交、滑点在真实环境里的表现。**先 dry-run 两周。**
- **回测数据源与 TradingView 不同**：Databento `NQ.v.0` vs TradingView `NQ1!`，
  两边数字不会完全一样。
- **策略本身的期望**：样本外通过率 38.6%，零边缘对照 19.5%。
  这是一门概率生意，不是稳赚。一半以上的尝试会失败。

---

## 9. Pine 脚本对账

`pine/ema_open_strategy.pine` 是回测版，用来跟 Python 对数。预期（1 手 MNQ，2016–2026）：

| 指标 | Python 回测 |
|---|---|
| 净利 | $22,534 |
| 最大回撤 | −$2,040 |
| Profit factor | 1.312 |
| 胜率 | 13.5% |
| 笔数 | 2,748 |

**不要求逐笔相同** —— 数据源不同。看方向和量级：净利应该是正的一两万美元级别，
胜率一成多，PF 略大于 1.3。如果 TradingView 上算出来胜率 50% 或者净利是负的，
说明设置错了（大概率是时段或周期）。

---

数据版权归 Databento / CME。本文档不构成投资建议。
