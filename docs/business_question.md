# California Housing — Business Problem and Project Framing

> **Scenario:** A hypothetical real estate company operating in California in 1990.
>
> **Business question:** Can a data-driven pricing system help the company scale its operations, reduce pricing costs, and improve estimation accuracy without proportionally increasing the number of pricing experts?

## Table of Contents

- [Business Objective](#business-objective)
- [Current Process and Alternatives](#current-process-and-alternatives)
- [Proposed Solution](#proposed-solution)
- [Machine Learning Problem Framing](#machine-learning-problem-framing)
- [Evaluation and Success Criteria](#evaluation-and-success-criteria)
- [Human Expertise and Continuous Improvement](#human-expertise-and-continuous-improvement)
- [Key Assumptions](#key-assumptions)

## Business Objective

The company aims to expand its operations, increase its market share in California, and outperform competitors. Its existing pricing process relies on experts who manually estimate property values. As the business grows, this approach requires more employees, increases workloads and operating costs, and creates a potential bottleneck in pricing. In this scenario, experts are assumed to make an average pricing error of approximately 30%.

The objective is to develop a data-driven pricing system that supports growth by:

- **Improving pricing accuracy** and reducing large estimation errors.
- **Increasing operational efficiency** by shortening the time required to produce estimates.
- **Reducing hiring and training costs** by automating routine estimation tasks.
- **Using expert resources more effectively** by directing manual reviews toward unusual or uncertain cases.
- **Supporting data-driven decisions** through consistent estimates and systematic feedback from the market.

These benefits are expected to support competitive growth, rather than guarantee an increase in market share.

## Current Process and Alternatives

| Approach | Advantages | Trade-offs |
|---|---|---|
| Manual expert pricing | Local knowledge and individual property assessment | Time-consuming; capacity depends on staffing |
| Hire additional experts | Increases pricing capacity | Higher recurring personnel and onboarding costs |
| Train existing experts | May improve estimation quality | Requires time and investment; remains labor-intensive |
| Model-assisted pricing with expert review | Scalable, consistent estimates and targeted human intervention | Requires data, validation, monitoring, and maintenance |

Model-assisted pricing is the proposed approach because it addresses both estimation quality and operational scalability. Its superiority over the alternatives must be established through a pilot measuring accuracy, turnaround time, and total operating costs.

## Proposed Solution

Develop an interactive application powered by a trained machine learning model using the 1990 California census housing dataset. Employees enter block-group characteristics and receive an estimated **median house value in 1990 US dollars**.

The estimate serves as an area-level pricing benchmark, not an appraisal of an individual property. Experts can use this benchmark alongside property-specific information when establishing listing prices.

```mermaid
flowchart TD
    A[Block-group housing data] --> B[Pricing application]
    B --> C[Predicted median house value]
    C --> D{Expert review needed?}
    D -->|No| E[Use as routine pricing benchmark]
    D -->|Yes| F[Expert assessment]
    E --> G[Pricing decision]
    F --> G
    G --> H[Collect verified outcomes]
    H -. Periodic retraining .-> B
```

Expert review should be triggered by unusual inputs, underrepresented locations, high estimated uncertainty, or other cases where model reliability has not been established. Review rules must be validated before relying on them operationally.

## Machine Learning Problem Framing

| Dimension | Definition |
|---|---|
| Learning approach | Supervised learning |
| Task | Regression |
| Target variable | `median_house_value` |
| Observation unit | California census block group |
| Data source | 1990 California census housing dataset |
| Learning strategy | Offline (batch) training with periodic retraining |
| Inference | On-demand predictions through the application |
| Operational role | Decision support with human oversight |

The model learns relationships between historical block-group characteristics and recorded median housing values. The census provides a documented starting point; its completeness, consistency, and suitability for the task must still be checked.

As the company collects new, verified housing data, the model can be periodically retrained to capture additional patterns and adapt to market changes, including inflation and shifts in local housing demand. Retraining should be triggered by new data availability or evidence of deteriorating performance, rather than simply assuming that an update improves accuracy.

## Evaluation and Success Criteria

### Model performance

Root Mean Squared Error (RMSE) is the primary metric because it is expressed in dollars and penalizes large errors more heavily than Mean Absolute Error (MAE). This aligns with the business need to avoid substantial pricing mistakes, especially for valid but unusual housing observations.

$$
\mathrm{RMSE}=\sqrt{\frac{1}{n}\sum_{i=1}^{n}(y_i-\hat{y}_i)^2}
$$

| Metric | Purpose |
|---|---|
| **RMSE (USD)** | Primary model selection metric; emphasizes large errors |
| MAE (USD) | Average absolute estimation error |
| MSE (USD²) | Mean squared error magnitude |
| R² | Performance relative to a constant mean prediction |

RMSE is used during cross-validation and hyperparameter optimization. Final generalization performance is measured on an unseen test set. Errors should also be reviewed across price ranges and geographic segments to identify cases that require expert intervention.

### Minimum acceptable performance

The scenario assumes an average expert pricing error of 30%. Since `median_house_value` is right-skewed, its median is used as a representative value rather than its mean.

| Benchmark | Value |
|---|---:|
| Mean house value (approx.) | $207,000 |
| Median house value | $179,500 |
| Assumed expert pricing error | 30% |
| Provisional RMSE threshold | **$53,850** |

The proposed threshold is calculated as `0.30 × $179,500 = $53,850`.

The model should achieve a test **RMSE below $53,850**. This is a practical initial target, not a mathematically equivalent conversion of the experts' percentage error into RMSE. The expert error assumption must be verified, and expert and model accuracy must be compared on the same observations, target definition, and metrics before claiming superior accuracy.

### Business success criteria

| Dimension | Success criterion |
|---|---|
| Prediction quality | Test RMSE below $53,850 and improved accuracy over a comparable expert baseline |
| Pricing speed | Lower average time to produce a usable estimate |
| Operational cost | Lower total pricing cost per case, including model maintenance and expert review |
| Scalability | Higher pricing throughput without a proportional increase in expert staffing |
| Human oversight | Routine estimates supported by automation while uncertain cases receive appropriate expert review |

Operational targets should be quantified using the company's existing workflow as a baseline. Technical success alone does not establish business success; a pilot must demonstrate the expected operational benefits.

## Human Expertise and Continuous Improvement

The company has experienced pricing experts but no existing comparable automated pricing tool. Their knowledge can be reused to identify important pricing factors, assess unusual observations, and validate the model's estimates.

Without machine learning, a manual approach would compare historical block-group values, identify relationships between housing characteristics and prices, estimate values using those relationships, and refine the estimates based on verified outcomes. RMSE could be used to compare alternative estimation rules.

The proposed application formalizes this process. Expert corrections, verified property transactions, and updated area-level statistics can be collected for future model evaluation and retraining. Expert estimates are useful feedback, but they should not automatically be treated as ground truth. New training labels must match the model's block-group median-value target; individual transaction prices would require appropriate aggregation or a separately framed prediction task.

## Key Assumptions

- Housing characteristics have meaningful, learnable relationships with median house values.
- The target is sufficiently predictable from the available features to support the intended business use.
- Census observations and labels are sufficiently accurate, relevant, and representative of the operating market.
- The assumed 30% expert error is a provisional business benchmark that can be validated.
- Block-group estimates are useful inputs to pricing decisions, even though individual properties require additional information.
- Historical patterns generalize sufficiently to unseen observations, and uncertainty can be assessed before automating decisions. The project does not assume calibrated prediction intervals without validation.
- The company can collect reliable new data and maintain the model as market conditions change.
- The benefits of automation can outweigh its development, deployment, maintenance, and review costs.
