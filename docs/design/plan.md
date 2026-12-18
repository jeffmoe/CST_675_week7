# RL Inventory Replenishment Plan for a Multi-Store Retail Chain

Dec 9, 2026 · @Someone

## Introduction

This report proposes a reinforcement learning (RL) system that sets daily reorder quantities for every product at every store in a multi-store retail chain. The goal is to lower the combined cost of stockouts and overstock while still guaranteeing each store a minimum level of service. This is a written plan for building and training the model, and no model has been trained yet.

The design is built on five decisions. Walmart's public M5 sales data is used as the running example, and demand that was hidden by past stockouts is estimated before any learning takes place. Unmet demand is treated as a lost sale, which is the realistic case for a store where shoppers who find an empty shelf buy somewhere else. One shared policy makes the decision for every store and item pair, which allows the system to scale. Fixed rules that sit outside the learned policy guarantee every store a 90% fill-rate floor and smooth out the orders sent to suppliers. Lastly, the plan uses Proximal Policy Optimization (PPO), trained in a simulator, and only deploys it where it beats the classical reorder policies.

Section 1 describes the problem. Sections 2 through 4 define the model, justify the choice of algorithm, and lay out how the model is trained and how it adapts over time. Sections 5 and 6 cover the challenges and ethical considerations, and Sections 7 and 8 present the expected outcomes and the implementation roadmap.

## 1. Problem Context

### 1.1 What inventory mistakes cost retailers

Retailers lose money in two opposite ways. A stockout loses the sale and possibly the customer, while overstock ties up cash and space and often ends up being sold at a discount.

IHL Group, a retail technology research and advisory firm, combines both of these costs into a single industry estimate that it calls "inventory distortion." Its figures are not peer-reviewed and are often distributed by technology vendors, so they should be read as a sense of scale rather than an exact cost. The 2026 measurement puts the worldwide annual cost at about $1.7 trillion, or 6.2% of global retail sales (IHL Group, 2026). In IHL's 2023 breakdown, out-of-stocks made up 68.2% of the total ($1.2 trillion) and overstocks made up 31.8% ($562 billion).

Academic research shows that the problem has been around for a long time and that much of it starts inside the store. A 2002 global review of 52 studies found an average out-of-stock rate of 8.3% in fast-moving consumer goods, and traced about 47% of out-of-stocks back to store ordering and forecasting (Gruen et al., 2002). The same review supports treating unmet demand as a lost sale for a general retailer. When shoppers found an item out of stock, about 31% went to another store and 26% switched to a different brand.

Walmart does not publish an out-of-stock rate, but it has paid for research to measure the problem. In a 29-week study it commissioned from the University of Arkansas in 2005, 12 stores using RFID tagging were compared against 12 control stores. RFID tagging cut out-of-stocks by 30% for items selling between 0.1 and 15 units a day (Hardgrave et al., 2006).

Overstock has its own ongoing cost. Published estimates of annual holding cost range from about 12% to 50% of inventory value, depending on the industry and the storage system (Azzi et al., 2014). This plan uses 25% per year as a mid-range baseline and tests other values.

### 1.2 Why a multi-store chain finds this hard

For a retail chain, reordering is thousands of decisions made at the same time, and those decisions affect each other. Four pressures make this difficult:

- Balancing across locations: stores compete for the same limited warehouse stock, so giving more to one store means giving less to another.
- Lead times: orders take days to arrive, so each decision has to account for stock already in transit or the chain will over-order.
- Shifting demand: demand changes with seasons, holidays, promotions, local events, and sudden shocks.
- Supplier variability: late or partial deliveries can turn a correct order into a stockout.

Fixed reorder rules, such as reordering up to a set level, are set once and are slow to adjust. They have a hard time when all four of these pressures are present at the same time.

### 1.3 Running example: the M5 Walmart dataset

The M5 dataset is used as the running example throughout this plan. The M5 competition asked participants to predict 42,840 hierarchical unit-sales series for Walmart (Makridakis et al., 2022). At its most detailed level, the data covers 3,049 products in three categories (hobbies, foods, and household) across ten stores in California, Texas, and Wisconsin. It also includes weekly prices, calendar events, and a daily flag for each state that shows whether SNAP purchases were allowed on that date.

The SNAP flag is important for both demand and fairness. SNAP is the US food assistance program, and many SNAP households spend most of their benefits within the first week of receiving them (U.S. Department of Agriculture, Economic Research Service, 2019). This means food demand spikes on predictable days, and stockouts on those days may fall hardest on shoppers with fewer alternatives.

### 1.4 The hidden problem: sales are not demand

Historical sales records understate true demand any time a shelf was empty. This is known as censored demand, and inventory research has recognized it for decades (Conrad, 1976; Nahmias, 1994). The risk is a feedback loop. Forecasting models trained on censored sales underestimate true demand, which leads to more stockouts (Wang et al., 2025). M5 does not have a stockout flag, so a run of zero sales on an item that usually sells steadily could mean there was no demand or that the shelf was empty. Any system trained on this data has to estimate what demand would have been before it can learn from it.

### 1.5 What a solution needs to do

The retail chain needs a decision system that does four things. It has to make reorder decisions for every store and product while accounting for stock in transit. It has to weigh lost sales against holding cost instead of optimizing only one of them. It also has to adapt when demand patterns shift and share limited stock fairly across stores. Together these describe a sequential decision problem under uncertainty, which is the type of problem reinforcement learning was designed for. Section 2 develops this approach.

## 2. MDP Formulation

The problem is modeled as a Markov decision process (MDP). Each day, one shared policy chooses an order for every store-item pair, a fixed rule allocates warehouse stock when it is scarce, and the reward is the negative of the day's total cost. The notation uses s for store, i for item, and t for day. All quantities are scaled by μ, the item's average de-censored daily demand at that store, so that slow and fast sellers can share one policy.

### 2.1 Daily decision cycle

1. Orders due that day arrive and are added to the stock on hand.
2. The policy observes the state and requests an order for each store-item pair.
3. If the warehouse cannot fill every request, the allocation rule in Section 2.4 splits up what it has.
4. Customer demand happens. Sales are the smaller of demand and stock on hand, and the rest is lost.
5. Holding, lost-sales, and ordering costs are charged, and the day ends.

### 2.2 State space

| Component | What it captures | Source |
| --- | --- | --- |
| On-hand inventory | Stock available today | Simulator |
| In-transit orders (one slot per day of lead time) | Stock already ordered, so the agent does not re-order it | Simulator |
| Recent de-censored demand (7- and 28-day mean and spread) | Sales trend and volatility | M5 sales after de-censoring |
| Calendar features (day of week, month, event type) | Seasonality and holidays | M5 `calendar` |
| SNAP flag for the store's state | Predictable food-demand spikes | M5 `calendar` (`snap_CA`, `snap_TX`, `snap_WI`) |
| Current price and change vs 4-week average | Promotion and price effects | M5 `sell_prices` |
| Store, category, and department identifiers | Lets one policy behave differently by context | M5 hierarchy |
| Supplier lead-time mean, spread, and recent on-time rate | Supplier reliability | Assumed distribution (data gap) |
| Warehouse fill ratio (stock available ÷ total requested, yesterday) | Signals coming shortages | Simulator |

### 2.3 Action space

The policy chooses a target number of days of cover, k, between 0 and 21. The order turns that target into units by subtracting the inventory position, which is stock on hand plus stock in transit:

```latex
q_{s,i,t} = \max\left(0,\ \operatorname{round}\left(k \cdot \hat{\mu}_{s,i,t} - IP_{s,i,t}\right)\right), \quad k \in \{0, 1, \dots, 21\}
```

This keeps the action set small, with 22 choices that are the same for every item, and any order size can still be reached because the target is chosen again every day. It is also easy to explain to a store manager, for example, "the system wants 9 days of stock on hand and on order." The algorithm section decides whether to keep these 22 discrete choices or use a continuous version.

### 2.4 Allocation and supplier smoothing rules (fixed, not learned)

When total requests are more than the warehouse stock C, each store first receives its floor. The floor is the order needed to cover 90% of the store's forecast demand over the lead time, given what the store already holds.

```latex
f_s = \min\left(q_s,\ \max\left(0,\ 0.9 \cdot \hat{D}_s^{(L+1)} - IP_s\right)\right)
```

Any stock left after the floors are filled is split in proportion to each store's remaining request. If C cannot cover even the floors, the floors are scaled down proportionally and the shortfall is logged for review.

```latex
x_s = f_s + \left(C - \textstyle\sum_j f_j\right) \cdot \frac{q_s - f_s}{\sum_j (q_j - f_j)}
```

Supplier smoothing is applied after allocation. The total ordered from each supplier over the last 7 days cannot rise or fall by more than 25% compared to the 7 days before. If it would rise more than that, every order for that supplier's items is scaled down proportionally. If it would fall more, the drop is spread out over the following week. Planners can lift the cap during a detected demand shock (Section 4.4).

```latex
0.75 \cdot Q_{v}^{\text{prev}} \le Q_{v}^{\text{7d}} \le 1.25 \cdot Q_{v}^{\text{prev}}
```

Here Q is the total units ordered from supplier v. The cap keeps the policy from passing sharp swings in orders up the supply chain, which matters most for small suppliers (Section 6).

### 2.5 Transition dynamics

Demand D comes from the de-censored M5 demand model. Lead time L is drawn from the assumed supplier distribution, so an order placed on day t arrives on day t + L.

```latex
S_t = \min(D_t,\ I_t + A_t), \qquad U_t = D_t - S_t, \qquad I_{t+1} = I_t + A_t - S_t
```

In these equations, S is sales, U is lost demand, A is that day's arrivals, and I is stock on hand.

### 2.6 Reward and objective

The daily reward is the negative of three costs added up across all store-item pairs. These are the cost of holding the stock left at the end of the day, the lost margin plus a goodwill penalty on unmet demand, and a fixed cost for each order placed.

```latex
r_t = -\sum_{s,i}\left[h_i\, I_{s,i,t+1} + (m_i + g_i)\, U_{s,i,t} + K \cdot \mathbf{1}\{q_{s,i,t} > 0\}\right]
```

```latex
h_i = \frac{0.25 \cdot c_i}{365}, \qquad m_i = p_i - c_i, \qquad g_i = \beta \cdot m_i,\ \beta \in \{0,\ 0.5,\ 1\}
```

The policy maximizes expected discounted reward with γ = 0.99, which gives an effective horizon of about 100 days. Fill rate, which is total sales divided by de-censored demand, is tracked for each store as the service metric. The allocation floor enforces 90%, and results are reported at floors of 90%, 92.5%, and 95%.

### 2.7 Assumptions to defend

| Assumption | Value in this plan | Basis | How it is tested |
| --- | --- | --- | --- |
| Holding rate | 25% of unit cost per year | Mid-range of the published 12–50% (Azzi et al., 2014) | Rerun at 15% and 40% |
| Gross margin (sets unit cost and lost margin) | 24% of price, so unit cost = 0.76 × price | Walmart's consolidated gross profit rate was 24.2% in fiscal 2026 (Walmart Inc., 2026); it covers all segments, not only the US stores in M5 | Rerun at 14% and 34% |
| Goodwill penalty | β = 0, 0.5, or 1 times unit margin | No reliable public estimate of a lost customer's long-term cost | Report all three |
| Fixed order cost K | Calibrated so a tuned (s,S) baseline orders about twice a week for a median item | No public cost data; calibration keeps order frequency realistic | Rerun at half and double |
| Store lead time | 2 days; 10% of orders arrive 1–2 days late | Walmart requires 90% of supplier shipments on time (SupplyChainBrain, 2024), used here as a proxy for store deliveries | Late rate 5% and 20%; base lead time 1 and 4 days |
| Warehouse supply | Base case fills 95% of requests | Matches Walmart's 95% in-full requirement for suppliers (SupplyChainBrain, 2024) | 85%, 90%, 95%, and 100% |
| No spoilage | Stock never expires | Keeps the model simple | Flagged as a limitation for FOODS |
| Floor proxy | 90% of forecast lead-time demand stands in for a 90% fill rate | Exact fill-rate floors need the full demand distribution | Compare against realized fill rate in simulation |
| Supplier smoothing cap | ±25% change in a supplier's 7-day order total | Limits order swings passed up the supply chain (Lee et al., 1997); no public Walmart figure | Rerun at ±15%, ±40%, and with no cap to show its cost |

## 3. Algorithm Choice and Justification

The plan uses Proximal Policy Optimization (PPO) with one shared policy network across all store-item pairs, and judges it against four classical baselines. RL is justified here because lost sales with lead times has no tractable optimal policy, and published evidence shows deep RL can match strong heuristics on this problem. That evidence does not show that RL always beats them, so deployment depends on beating the best baseline in simulation.

### 3.1 Why RL fits this problem

The classical approach breaks down for this kind of problem. Zipkin (2008) calls the lost-sales model with a lead time notoriously difficult. He finds that several heuristics perform reasonably well, but the standard base-stock policy performs badly, and the optimal cost rises as the lead time grows.

Deep RL has been shown to match the best heuristics. Gijsbrechts et al. (2022) tuned the A3C deep RL algorithm on lost-sales, dual-sourcing, and multi-echelon problems. It matched state-of-the-art heuristics and approximate dynamic programming, although the initial tuning was computationally demanding.

The approach has also worked at retail scale. Amazon researchers built a simulator from historical data for a setting with stochastic vendor lead times, lost sales, and correlated demand (Madeka et al., 2022). Their learned policy beat newsvendor baselines both in simulation and in real deployments.

Lastly, this chain's demand is not stationary. Seasonality, SNAP days, events, and shocks shift demand over time. A learned policy can take those features into account directly, while classical policies need separate parameters for each item and have to be re-tuned periodically.

### 3.2 Algorithm comparison

| Algorithm | Action type | Strengths | Weaknesses for this plan | Verdict |
| --- | --- | --- | --- | --- |
| PPO (Schulman et al., 2017) | Discrete or continuous | Stable clipped updates; few sensitive hyperparameters; runs many simulated stores in parallel | On-policy, so it needs more samples, but the simulator makes samples cheap | **Recommended** |
| DQN (Mnih et al., 2015) | Discrete only | Fits the 22 days-of-cover choices; replay buffer reuses data | Prone to unstable training and overestimated values | Backup if PPO underperforms |
| SAC (Haarnoja et al., 2018) | Continuous | Sample-efficient; built-in exploration | Needs a continuous action, but the plan uses 22 discrete choices; more tuning | Only if the action becomes continuous |
| Direct Backprop (Madeka et al., 2022) | Continuous | Beat model-free RL at Amazon | Requires a differentiable simulator; heavy engineering | Future work |

### 3.3 Recommended setup

A single actor-critic network takes the normalized state from Section 2.2 and outputs a probability over the 22 days-of-cover targets. The same network is used for every store-item pair, so adding a store or item adds training data instead of requiring a new model.

This setup lines up with the company's goals in a few ways. The reward in Section 2.6 is total cost, so the policy optimizes cost directly. The 90% fill-rate floor is enforced by the allocation rule instead of being learned, so the policy cannot trade service or fairness away. One network trains across many simulated store-item pairs at once, which handles scalability. For real-time use, a daily decision is one forward pass for each store-item pair, and retraining happens offline in the simulator instead of on live stores.

### 3.4 Baselines the policy must beat

| Baseline | How it orders | Why it is included |
| --- | --- | --- |
| Base-stock (order-up-to) | Orders up to a fixed target, tuned per store–item | The industry standard, and a known weak point under lost sales (Zipkin, 2008) |
| (s,S) | When stock falls below s, orders up to S | Handles the fixed order cost K |
| Capped base-stock | Base-stock with a maximum order size | A strong lost-sales heuristic (Xin, 2021) |
| Forecast newsvendor | Orders a demand-forecast quantile over the lead time, minus stock on hand and in transit | Close to how a modern retailer orders; Amazon's baseline (Madeka et al., 2022) |

PPO is only recommended for deployment if it lowers total cost at an equal or higher fill rate than the best baseline. The test covers a held-out time period and the stress scenarios listed in Section 2.7. If PPO does not pass, the plan recommends the best baseline instead.

### 3.5 Where the baselines may win

There are a few areas where the baselines may perform better. For fast and steady sellers, order-up-to policies become close to optimal when the lost-sales penalty is large compared to the holding cost (Huh et al., 2009), so RL may add little for these items. Slow, intermittent sellers that only sell a few units a week give the policy very little feedback, so it may not learn them well. Explainability is another concern, since a store manager can check a base-stock target by hand, while a learned policy needs extra tools to explain its choices. Training cost also matters, because deep RL requires heavy tuning (Gijsbrechts et al., 2022).

Because of this, the likely result is a hybrid approach. The chain would deploy PPO for the segments where it wins in simulation and keep the best heuristic for the rest.

## 4. Training and Adaptation

The policy never learns on live stores. It is trained in a simulator built from de-censored M5 history, and it has to beat the baselines on a held-out year before any pilot can start. After that, it adapts through its state features, scheduled retraining, and retraining triggered by drift, with fixed guardrails and planner override in place at every stage.

*Diagram: The policy reaches stores only after beating the baselines (training-to-deployment pipeline · 1 gate, 1 retraining loop)*

Retraining loops back through the simulator, so every updated policy has to pass the same gate before it reaches a store.

### 4.1 Learning from historical data

1. Correct demand for stockouts (de-censoring). Likely stockout days are flagged as runs of zero sales that would be very unlikely given the item's recent sales rate, for example below a 1% chance. Those days are replaced with estimated demand drawn from the same item at comparable stores on the same dates. The 1% threshold is an assumption that will need tuning.
2. Fit a demand model. A probabilistic forecast is fit for each store, item, and day, based on the calendar, events, SNAP days, and price. Tree-based models such as LightGBM performed well in the M5 competition (Makridakis et al., 2022), which makes them a reasonable starting point.
3. Build the simulator. The simulator samples demand from that model, draws lead times and warehouse caps from the settings in Section 2.7, and charges the costs from Section 2.6.
4. Hold out the last year. M5 covers 1,941 days, or about 5.3 years. The simulator is fit on the first four-plus years, and the final 365 days are kept only for validation.

### 4.2 Training the policy

PPO trains across many simulated store-item pairs at the same time, all sharing one network. Each episode runs for 365 simulated days and starts on a random date, so the policy sees every season, holiday, and SNAP cycle. Each episode also redraws the lead-time spread, warehouse cap, demand noise, and cost parameters within the ranges from Section 2.7. Training across varied simulated conditions is a standard way to make a policy hold up when reality is different from the simulator (Tobin et al., 2017).

Some of the episodes inject sudden jumps and drops in demand, so the policy has already seen shocks before it runs into one in a store. Every baseline from Section 3.4 is tuned in the same simulator, so the comparison is fair.

### 4.3 Validation gate

On the held-out year and in every stress scenario, PPO is compared with each baseline on four measures:

- total cost
- fill rate for the worst-served store, not only the chain average, so fairness can be seen
- the number of times the 90% floor was breached
- how often orders are placed

PPO passes only if it lowers total cost at an equal or higher fill rate than the best baseline. The comparison is done for each category and sales-speed segment, which determines the hybrid approach described in Section 3.5.

### 4.4 Adapting to changing conditions

| Change | Example | How the plan adapts |
| --- | --- | --- |
| Seasonality and holidays | Year-end peaks; events in the M5 calendar | Calendar and event features in the state; training episodes cover every season |
| SNAP days | Monthly food-demand spikes, by state | SNAP flag in the state lets the policy stock up ahead of benefit days |
| Gradual drift | New products, shifting tastes, new stores | Monthly retraining on the latest data, plus monitoring of forecast error for drift (Gama et al., 2014) |
| Sudden shocks | A magnitude 7.8 earthquake hit Ecuador on April 16, 2016; relief donations changed Favorita's supermarket sales for several weeks (Cook et al., 2021). In 2020, pandemic hoarding left Walmart shelves empty for months (Talk Business & Politics, 2021). | When demand stays outside the forecast range for several days, affected store–items switch to the fallback policy and planners are alerted. The shock is then added to the simulator for the next retraining. |

The drift and shock triggers, meaning how far outside the forecast range demand has to be and for how many days, are settings to tune during the pilot and are not fixed numbers.

### 4.5 Guardrails and human override

Several guardrails stay in place once the policy is live. The policy can never order more than 21 days of cover, since that is the largest action in Section 2.3. The 90% allocation floor is a rule outside of the policy, so retraining cannot remove it. If input data is missing or stale, or a shock is detected, the store-item pair goes back to the tuned base-stock baseline as a fallback. Planners can change any order, and those overrides are logged and reviewed. They are not automatically fed into training, so one planner's habits cannot reshape the policy without anyone noticing.

The rollout is staged. It starts in shadow mode, where the policy makes recommendations and people still place the orders. A pilot then compares stores run by the policy with matched control stores, which is the same design used in Walmart's RFID study (Hardgrave et al., 2006). The chain only expands the system if the pilot passes the validation gate. A single kill switch can return the whole chain to the baseline policy at any time.

## 5. Challenges

The largest risk is the gap between the simulator and real stores. The other challenges below are reduced through the design of the plan, but this one can only be measured in a live pilot. The table below lists each challenge, a specific mitigation, and the section where it is built into the plan.

| Challenge | Why it is hard here | Mitigation | Where |
| --- | --- | --- | --- |
| Unpredictable demand | Shocks such as disasters or panic buying arrive without warning. Many items sell only a few units a week, which gives the policy sparse feedback. | Train with a probabilistic demand model and injected shock episodes. A detected shock switches the affected store–items to the fallback policy. Slow sellers stay on the best heuristic unless PPO beats it for that segment. | 4.2, 4.4, 3.5 |
| Scaling across stores | M5 covers 10 stores and 30,490 store–item series; a national chain has thousands of stores. Training one model per store–item would not scale. | One shared policy with inputs scaled by each item's own demand level. Each daily decision is a single forward pass. New stores run on the baseline until they have enough sales history, then join the shared policy. | 2.2, 3.3 |
| Data quality and availability | Sales understate demand during stockouts, and M5 has no stockout flags, costs, lead times, or warehouse data. Store inventory records are also unreliable: a study of nearly 370,000 records from 37 stores of one retailer found 65% inaccurate (DeHoratius & Raman, 2008). | De-censor demand before training. State every missing input as an assumption with a sensitivity test. Add record noise to the simulator so the policy does not fully trust on-hand counts. In deployment, missing or stale inputs trigger the fallback, and items with zero sales but positive on-hand records are flagged for a shelf count. | 4.1, 2.7, 4.5 |
| Sim-to-real gap | The simulator rests on assumed costs, lead times, and a de-censoring method. A policy can learn quirks of the simulator that do not exist in stores. | Randomize simulator conditions during training. Run shadow mode, then a pilot against matched control stores. Track the gap between simulated and realized cost, and stop expansion if it grows. | 4.2, 4.5 |
| Explainability and trust | Store managers will not follow orders they cannot check, and a neural network does not explain itself. | Express every action in days of cover. Log the inputs that most influenced each decision using a feature-attribution method such as SHAP (Lundberg & Lee, 2017). Keep planner override and the kill switch. | 2.3, 4.5 |
| Training cost | Deep RL needs heavy tuning (Gijsbrechts et al., 2022). | Tune on a representative sample of store–items and categories first, then scale to the full set. | 3.5, 4.2 |

## 6. Ethical Considerations

The main ethical risk in this plan comes from the policy learning from data that already reflects past under-service and then repeating it. Each risk below has a mitigation built into the design, and each mitigation has a cost that the company should accept knowingly.

### 6.1 Risks, mitigations, and their costs

| Risk | How it arises in this plan | Mitigation | What the mitigation costs |
| --- | --- | --- | --- |
| Censored-demand feedback loop | Stores that stocked out often record low sales. A policy trained on those sales orders less, causing more stockouts. Predictive systems that learn from their own past decisions are known to create runaway loops of this kind (Ensign et al., 2018). The loop is most likely on SNAP days, when food demand spikes. | De-censor demand before training (4.1); include the SNAP flag in the state (2.2); report fill rate separately for SNAP and non-SNAP days at every store. | More stock held ahead of SNAP days, so higher holding cost; de-censoring adds modeling effort and its own error. |
| Unequal service across stores | A cost-minimizing policy serves high-margin, high-volume stores first when stock is short. Stores in low-income areas may be served worst, and shoppers there may have fewer alternatives: by one USDA measure, about 17.4% of the US population lives in low-income, low-access census tracts (U.S. Department of Agriculture, Economic Research Service, n.d.). | The fixed 90% fill-rate floor for every store (2.4); validation judged on the worst-served store, not the average (4.3); store locations matched to USDA food-access data so service in low-access areas is monitored. | Stock sent to meet floors at low-margin stores is stock not sent to higher-margin ones. The plan reports cost at 90%, 92.5%, and 95% floors so management sees the price of each level. |
| Pressure on small suppliers | The policy sets order quantities, not suppliers, so it does not directly drop anyone. But a learned policy can produce volatile orders, and swings amplify up the supply chain (Lee et al., 1997). Small and midsize suppliers already find Walmart's delivery standards harder to meet (FreightWaves, n.d.), and misses are fined 3% of the cost of the non-compliant cases (SupplyPike, 2024). | Cap the change in each supplier's 7-day order total at ±25% (2.4); share the policy's forecasts with suppliers; never use the supplier-reliability feature to rank or delist suppliers. | Smoother orders give the policy less freedom, so some cost savings are lost; forecast sharing needs data agreements. |
| Slow-selling and niche items | Items selling a few units a week give sparse feedback, and the policy may under-stock them. These are often specialty products or small brands. | Keep slow sellers on the best heuristic unless PPO wins for that segment (3.5). | Two policies to maintain instead of one. |
| Accountability | When an automated order is wrong, it is unclear who answers for it. | A named planning owner signs off each retraining; every order, override, and fallback is logged (4.5). | Staff time for review and sign-off. |
| Privacy | The plan uses store-level sales only; customer-level data is not needed. | Keep it that way: no loyalty-card or individual purchase data enters the model. | Gives up any accuracy gain from customer-level signals. |

### 6.2 How the plan meets the two required mitigations

The assignment calls for two specific mitigations, and the plan covers both. The first is fairness constraints in the model. The 90% fill-rate floor for each store is a hard constraint enforced by the allocation rule. Since it sits outside the learned policy, retraining cannot remove it or trade it away.

The second is using diverse data sources to reduce bias. M5 sales are combined with the M5 calendar and SNAP schedules, USDA food access data for store context, and supplier delivery records instead of a single reliability score. Raw sales are de-censored before they are used, so past stockouts do not teach the policy that demand was low.

## 7. Expected Outcomes

The plan does not set a savings percentage in advance, because no model has been trained yet and published results vary from one setting to another. Instead, it states five hypotheses, along with the evidence behind each one and the result that would disprove it. Fill rate is used as the plan's measure of customer satisfaction, since it is the share of customer demand that found the product on the shelf.

| Hypothesis | Basis | Measured by | Disproved if |
| --- | --- | --- | --- |
| H1. PPO matches or lowers total cost against the best baseline at an equal or higher fill rate | Deep RL matched strong heuristics on lost-sales problems (Gijsbrechts et al., 2022); a learned policy beat newsvendor baselines at Amazon (Madeka et al., 2022) | Total cost and fill rate on the held-out year | PPO costs more than the best baseline at the same fill rate |
| H2. Gains concentrate in medium-velocity items with event- or SNAP-driven demand | Base-stock performs badly under lost sales with lead times (Zipkin, 2008) but becomes near-optimal for items with a high lost-sales penalty relative to holding cost (Huh et al., 2009) | Cost difference by sales-speed and category segment | Gains are uniform, or largest for fast, steady sellers |
| H3. Raising the floor from 90% to 95% lifts the worst store's fill rate at a measurable added cost | The floor is a designed trade-off (2.4) | Worst-store fill rate and total cost at 90%, 92.5%, and 95% floors | Higher floors change neither, which would mean the floor never binds |
| H4. Under stress, PPO with its fallback loses no more than the best baseline | Training includes shocks and randomized conditions (4.2); detected shocks trigger the fallback (4.4) | Cost and floor breaches with 85% warehouse supply and injected shocks | PPO's stress losses exceed the baseline's |
| H5. The gap between fill rates on SNAP days and other days narrows | De-censoring and the SNAP flag target the feedback loop in 6.1 | Fill rate on SNAP vs non-SNAP days, by store | The gap stays the same as or wider than the baseline's |

If H1 fails, the project still leaves the company with a de-censored demand history, a simulator that can test any reorder policy before it reaches the stores, and measured costs for each level of service fairness.

## 8. Implementation Roadmap

The system is built in five phases, and three gates decide whether it moves forward. Failing a gate sends the work back to the previous phase, or at Gate B, keeps the best heuristic in place for that segment.

*Diagram: PPO reaches stores only after passing three gates (implementation roadmap · 5 phases, 3 gates)*

Gate A checks that the simulator matches held-out sales. Before any training starts, simulated demand under the chain's historical ordering has to reproduce the sales patterns of the held-out year closely enough to be trusted. If it does not, every result after this point inherits the simulator's errors.

Gate B checks that PPO beats the best baseline. This is the validation gate from Section 4.3, which requires lower total cost at an equal or higher fill rate on the held-out year and in every stress scenario, judged segment by segment.

Gate C checks that the pilot confirms the results in real stores. Pilot stores run by the policy have to show lower cost than matched control stores, with no breaches of the 90% fill-rate floor, before the rollout is widened.

The rollout then expands one segment at a time, starting with the segments where PPO won most clearly. The kill switch and fallback from Section 4.5 stay in place the entire time.

&#32;

## References

Azzi, A., Battini, D., Faccio, M., Persona, A., & Sgarbossa, F. (2014). Inventory holding costs measurement: A multi-case study. *The International Journal of Logistics Management, 25*(1), 109–132. https://doi.org/10.1108/IJLM-01-2012-0004

Conrad, S. A. (1976). Sales data and the estimation of demand. *Operational Research Quarterly, 27*(1), 123–127.

Cook, A., DanB, inversion, & Holbrook, R. (2021). *Store sales – Time series forecasting* \[Data set\]. Kaggle. https://www.kaggle.com/competitions/store-sales-time-series-forecasting

DeHoratius, N., & Raman, A. (2008). Inventory record inaccuracy: An empirical analysis. *Management Science, 54*(4), 627–641. https://doi.org/10.1287/mnsc.1070.0789

Ensign, D., Friedler, S. A., Neville, S., Scheidegger, C., & Venkatasubramanian, S. (2018). Runaway feedback loops in predictive policing. In *Proceedings of the 1st Conference on Fairness, Accountability and Transparency* (Vol. 81, pp. 160–171). PMLR.

FreightWaves. (n.d.). *On time. In full. Right now*. https://freightwaves.com/news/on-time-in-full-right-now

Gama, J., Žliobaitė, I., Bifet, A., Pechenizkiy, M., & Bouchachia, A. (2014). A survey on concept drift adaptation. *ACM Computing Surveys, 46*(4), Article 44. https://doi.org/10.1145/2523813

Gijsbrechts, J., Boute, R. N., Van Mieghem, J. A., & Zhang, D. J. (2022). Can deep reinforcement learning improve inventory management? Performance on lost sales, dual-sourcing, and multi-echelon problems. *Manufacturing & Service Operations Management, 24*(3), 1349–1368. https://doi.org/10.1287/msom.2021.1064

Gruen, T. W., Corsten, D. S., & Bharadwaj, S. (2002). *Retail out-of-stocks: A worldwide examination of extent, causes and consumer responses*. Grocery Manufacturers of America.

Haarnoja, T., Zhou, A., Abbeel, P., & Levine, S. (2018). Soft actor-critic: Off-policy maximum entropy deep reinforcement learning with a stochastic actor. In *Proceedings of the 35th International Conference on Machine Learning* (Vol. 80, pp. 1861–1870). PMLR.

Hardgrave, B. C., Waller, M., & Miller, R. (2006). *RFID's impact on out of stocks: A sales velocity analysis* \[White paper\]. Information Technology Research Institute, Sam M. Walton College of Business, University of Arkansas. https://rfid.auburn.edu/papers/documents/RFIDImpactOutOfStock.pdf

Huh, W. T., Janakiraman, G., Muckstadt, J. A., & Rusmevichientong, P. (2009). Asymptotic optimality of order-up-to policies in lost sales inventory systems. *Management Science, 55*(3), 404–420.

IHL Group. (2026). *The 2026 inventory distortion study*. https://www.ihlservices.com/product/inventory-distortion/

Lee, H. L., Padmanabhan, V., & Whang, S. (1997). Information distortion in a supply chain: The bullwhip effect. *Management Science, 43*(4), 546–558.

Lundberg, S. M., & Lee, S.-I. (2017). A unified approach to interpreting model predictions. In *Advances in Neural Information Processing Systems 30* (pp. 4765–4774). Curran Associates.

Madeka, D., Torkkola, K., Eisenach, C., Luo, A., Foster, D. P., & Kakade, S. M. (2022). *Deep inventory management* \[Preprint\]. arXiv. https://arxiv.org/abs/2210.03137

Makridakis, S., Spiliotis, E., & Assimakopoulos, V. (2022). M5 accuracy competition: Results, findings, and conclusions. *International Journal of Forecasting, 38*(4), 1346–1364. https://doi.org/10.1016/j.ijforecast.2021.11.013

Mnih, V., Kavukcuoglu, K., Silver, D., Rusu, A. A., Veness, J., Bellemare, M. G., Graves, A., Riedmiller, M., Fidjeland, A. K., Ostrovski, G., Petersen, S., Beattie, C., Sadik, A., Antonoglou, I., King, H., Kumaran, D., Wierstra, D., Legg, S., & Hassabis, D. (2015). Human-level control through deep reinforcement learning. *Nature, 518*(7540), 529–533. https://doi.org/10.1038/nature14236

Nahmias, S. (1994). Demand estimation in lost sales inventory systems. *Naval Research Logistics, 41*(6), 739–757.

Schulman, J., Wolski, F., Dhariwal, P., Radford, A., & Klimov, O. (2017). *Proximal policy optimization algorithms* \[Preprint\]. arXiv. https://arxiv.org/abs/1707.06347

SupplyChainBrain. (2024). *Walmart easing delivery requirements for suppliers*. https://www.supplychainbrain.com/articles/39137-walmart-easing-delivery-requirements-for-suppliers

SupplyPike. (2024, May 3). *Holding 3rd parties accountable for OTIF fines*. SPS Commerce. https://www.spscommerce.com/community/articles/holding-3rd-parties-accountable-for-otif-fines

Talk Business & Politics. (2021). *The Supply Side: SupplyPike report details Walmart's 2020 inventory issues*. https://talkbusiness.net/2021/04/the-supply-side-supplypike-report-details-walmarts-2020-inventory-issues/

Tobin, J., Fong, R., Ray, A., Schneider, J., Zaremba, W., & Abbeel, P. (2017). Domain randomization for transferring deep neural networks from simulation to the real world. In *2017 IEEE/RSJ International Conference on Intelligent Robots and Systems* (pp. 23–30). IEEE.

U.S. Department of Agriculture, Economic Research Service. (2019, August). *ERS's SNAP distribution schedule database allows for new research on program impacts*. Amber Waves. https://www.ers.usda.gov/amber-waves/2019/august/ers-s-snap-distribution-schedule-database-allows-for-new-research-on-program-impacts

U.S. Department of Agriculture, Economic Research Service. (n.d.). *Food Access Research Atlas: Large Retailer Access Map reference guide*. https://ers.usda.gov/data-products/food-access-research-atlas/documentation/large-retailer-access-map-reference-guide

Walmart Inc. (2026, February 19). *Walmart reports Q4 results* \[Press release\]. https://stock.walmart.com/sec-filings/all-sec-filings/content/0000104169-26-000032/earningsreleasefy26q4.htm

Wang, Y., et al. (2025). *FreshRetailNet-50K: A stockout-annotated censored demand dataset for latent demand recovery and forecasting in fresh retail* \[Preprint\]. arXiv. https://arxiv.org/abs/2505.16319

Xin, L. (2021). Understanding the performance of capped base-stock policies in lost-sales inventory models. *Operations Research, 69*(1), 61–70.

Zipkin, P. (2008). Old and new methods for lost-sales inventory systems. *Operations Research, 56*(5), 1256–1263. https://doi.org/10.1287/opre.1070.0471
