# A Day in the Life of an Agentic Data Scientist --- AuraRetail

An end-to-end customer churn and revenue-at-risk analysis using the
Google Cloud Gemini Data Science Agent ecosystem.

> **Project context:** This repository documents my completed Project 1
> notebook for Code Vipassana Season 17 --- Skill-Ville, themed
> **Agentic Data Science on Google Cloud**. The notebook is the runnable
> companion to Part 1 of the five-part Google Cloud Data & AI series.

## Overview

The notebook follows a simulated workday for an agentic data scientist
working with the AuraRetail retail dataset. It explores customer and
order data, performs exploratory analysis, engineers customer-level
features, trains churn and revenue forecasting models, and examines the
limitations of working without curated business metadata.

The primary business goals are to:

-   Understand customer churn and identify customers at risk.
-   Explain the factors contributing to churn predictions.
-   Forecast daily net revenue across regions.
-   Explore customer segmentation using distributed Apache Spark.
-   Identify how missing business context can lead to incorrect
    interpretations of data.

## Repository contents

``` text
.
├── 01_day_in_the_life_dsa_walkthrough.ipynb
├── screenshots/
│   └── <screenshots of completed lab stages>
└── README.md
```

Add your screenshots to the `screenshots/` directory and update the
filenames above if you choose to list them individually.

## Notebook workflow

The notebook is organised into the following stages:

  -----------------------------------------------------------------------
  Stage                   Focus                   Tools / techniques
  ----------------------- ----------------------- -----------------------
  1\. Data discovery      Connect to BigQuery and BigQuery, SQL
                          inspect AuraRetail      
                          tables                  

  2\. Local EDA and data  Explore missing values, Python, pandas, NumPy,
  hygiene                 order anomalies,        Matplotlib, Seaborn
                          outliers and marketing  
                          campaign data           

  3\. Scalable feature    Create customer-level   BigQuery DataFrames
  engineering and ML      ratio features and      (`bigframes`),
                          train a pipeline        preprocessing,
                          without downloading the `XGBClassifier`
                          full dataset            

  4\. Churn modelling and Train a churn           BigQuery ML, Boosted
  revenue forecasting     classifier, inspect     Tree Classifier,
                          global and local        `ML.GLOBAL_EXPLAIN`,
                          explanations, and       `ML.EXPLAIN_PREDICT`,
                          forecast regional       `ARIMA_PLUS`
                          revenue                 

  5\. Distributed         Attempt feature         PySpark 4, Dataproc
  customer segmentation   assembly, scaling, PCA  Serverless
                          and K-Means             
                          segmentation using a    
                          managed Spark session   

  6\. Semantic gap        Examine how             Data interpretation and
  diagnostic              undocumented codes and  metadata considerations
                          business rules can      
                          mislead analysis        
  -----------------------------------------------------------------------

## Key analysis and findings

### Customer churn

-   A BigQuery ML `BOOSTED_TREE_CLASSIFIER` named
    `churn_boosted_tree_v1` was trained on the customer churn features
    view.
-   Automatic class weighting and global explainability were enabled.
-   `ML.GLOBAL_EXPLAIN` was used to examine the leading overall churn
    drivers.
-   `ML.EXPLAIN_PREDICT` was used to obtain customer-level Shapley
    feature attributions for high-spend customers (lifetime spend of at
    least \$1,000).
-   The notebook's generated retention analysis identified `CUST-002672`
    as a high-risk customer, with a predicted churn probability of
    95.5%. The leading cited driver was `escalated_tickets`.
-   Other high-risk, high-spend examples included `CUST-004454` and
    `CUST-004361`, for whom `recency_days` was a dominant driver.

These are results from the notebook's run and its AuraRetail data; they
should not be interpreted as findings about a real retailer.

### Regional revenue forecasting

-   A multi-series BigQuery ML `ARIMA_PLUS` model named
    `revenue_arima_plus_v1` was trained on the daily regional revenue
    view.
-   The notebook generated a 30-day forecast for each region.
-   Forecast visualisation included 95% confidence intervals.

### Enterprise VIP revenue analysis

The final analysis filtered for Enterprise VIP customers
(`cust_tier_cd = 1`) and excluded orders flagged as adjusted/refunded
(`rev_adj_flg = 'Y'`).

For the last fully completed quarter identified by the notebook (Q3
2026: July 1--September 30, 2026), the notebook reported:

-   Net revenue: **\$455,141.24**
-   Total orders: **1,873**
-   Adjusted/refunded orders excluded: **154**
-   Orders included in the net revenue calculation: **1,719**

### Data interpretation lesson

The notebook highlights an important SQL modelling issue: joining a
customer table to an orders table creates repeated customer rows when a
customer has multiple orders. Calculating `AVG(churned)` directly on
that joined result can weight customers by their number of orders rather
than counting each customer once. Customer-level metrics should be
calculated at the appropriate grain, for example by aggregating order
features per customer before joining.

The notebook also demonstrates why business definitions matter. For
example, the meaning of `cust_tier_cd` and the treatment of
`rev_adj_flg` should be understood before interpreting customer tiers or
revenue.

### Apache Spark execution note

The notebook includes a PySpark customer segmentation workflow intended
to use feature assembly, standardisation, PCA (`k=3`) and K-Means
(`k=4`) through a managed Dataproc Spark session.

**This stage did not complete successfully in the recorded run.** Spark
4.0.4 was present, but Dataproc session initialisation was blocked by an
authentication/authorisation constraint, and a Python version mismatch
was also reported. Consequently, the PCA and K-Means segmentation
outputs were not produced. This limitation is documented rather than
presenting the segmentation as completed.

## Technology stack

-   Google Cloud BigQuery
-   BigQuery Studio / Colab Enterprise
-   Gemini Data Science Agent
-   BigQuery DataFrames (`bigframes`)
-   BigQuery ML
-   Python
-   pandas and NumPy
-   Matplotlib and Seaborn
-   scikit-learn-compatible preprocessing concepts
-   XGBoost classifier through BigQuery DataFrames
-   ARIMA_PLUS time-series forecasting
-   PySpark 4 / Dataproc Serverless (attempted; see execution note
    above)
-   SQL

## Running the notebook

This notebook was designed to run in **BigQuery Studio → Notebooks
(Colab Enterprise)** or **Vertex AI → Colab Enterprise**, with access to
the required Google Cloud project and the AuraRetail BigQuery dataset.

### Prerequisites

1.  A Google Cloud project with the required billing/credits and
    permissions.
2.  Access to the AuraRetail dataset and the BigQuery views/tables used
    by the notebook.
3.  Required Google Cloud APIs and services enabled for the stages you
    intend to run.
4.  An authenticated notebook environment with permission to query
    BigQuery and create BigQuery ML models.
5.  The Python packages required by the notebook.

### Configuration

At the beginning of the notebook, set the project ID to your own Google
Cloud project ID. Do not use the repository's example placeholder.

``` python
import os
from google.cloud import bigquery

PROJECT_ID = "YOUR_GOOGLE_CLOUD_PROJECT_ID"
BQ_DATASET = "auraretail_ds"
BQ_LOCATION = "US"
REGION = "us-central1"

bq_client = bigquery.Client(
    project=PROJECT_ID,
    location=BQ_LOCATION
)
```

The dataset name, BigQuery location and region must match the resources
provisioned for your lab. The notebook's default values are examples;
verify them against your environment and the lab instructions.

### Cost and resource considerations

Some notebook stages create BigQuery ML models, execute BigQuery
queries, or attempt to provision managed cloud resources. These
operations may incur charges or consume Google Cloud credits. Review
query scope, resource configuration and current billing/credit terms
before running. Delete or stop resources that are no longer needed,
following the lab guidance.

## Screenshots

Screenshots from the completed notebook and its visual outputs are
included in the `screenshots/` directory (if present in this
repository). They provide visual evidence of the stages and results
recorded during the lab run.

## Acknowledgements

-   **Code Vipassana Season 17 --- Skill-Ville**, Agentic Data Science
    on Google Cloud.
-   The original Project 1 lab repository:
    [project-01-data-science-agent](https://github.com/AbiramiSukumaran/project-01-data-science-agent).
-   Google Cloud documentation and services used in the notebook.

This repository documents my work based on the guided lab. The original
lab materials and their applicable licence remain attributable to their
respective authors. Any additional work should be clearly identified as
my own.

## Disclaimer

This repository is a learning and portfolio artefact based on a
synthetic retail scenario. Model outputs and customer identifiers are
generated from the lab dataset and are not real customer information.
Results may vary when the notebook is run against a different dataset,
project, region or configuration.
