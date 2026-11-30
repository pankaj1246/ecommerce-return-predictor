# ReturnIQ Demo Dataset

ReturnIQ covers 49,000 orders dated from 1 October 2024 through 30 September 2026. The tables include carts, catalog attributes, returns and reviews for time-based model evaluation and return-reason analysis.

This archive contains the bundled demo cohort for an Indian retail scenario. The separate seller export is the dataset intended for Kaggle. The ReturnIQ project simulated the demo records using seed 42. Reviews use scripted text. Prices, fees and refunds are in Indian rupees (INR). Dates use YYYY-MM-DD.

## Files and joins

| File | Rows | What it contains |
| --- | ---: | --- |
| customers.csv | 9,000 | One row per generated customer with signup date and Indian state or territory code. Key: customer_id. |
| products.csv | 600 | One row per product with category, base price and catalog rating. Key: product_id. |
| orders.csv | 49,000 | One row per order with customer ID, order date, payment type, sales channel, state, shipping fee, realized delivery days and customer tenure at order time. Key: order_id. |
| order_items.csv | 71,868 | Order lines with product ID, category, quantity, unit price, discount percentage, catalog rating and discounted line value. Key: order_id plus product_id. |
| returns.csv | 10,794 | Recorded return events with order ID, return date, reason and refund amount. At most one record per order. |
| reviews.csv | 49,000 | One generated review per order, with review ID, customer ID, review date, star rating and scripted text. |

Join orders to customers on customer_id. Join order_items, returns and reviews to orders on order_id. Join order_items to products on product_id. Aggregate order_items before joining if the target is one prediction per order. COD means cash on delivery.

## Suggested prediction task

Predict whether an order will be returned within 30 calendar days of order placement. To reproduce the project's label policy, use 30 September 2026 as the observation cutoff and require each order's 30-day deadline to be strictly before that cutoff. Leave newer orders pending, even when an early return is visible. Among eligible orders, count a return only if its date falls from the order date through the deadline, inclusive. The raw return file extends beyond the cutoff and includes events outside individual 30-day windows. 10,794 is the raw event count, not the number of positive labels in the 30-day task.

Split by order date. When reproducing the project's temporal evaluation, require the training label deadline to precede the earliest test order. Use only information available at the scoring time. At checkout, exclude realized delivery duration, the current order's review and all current-order return fields. Generate any historical return features from events available before the order being scored. Use refund amount or return reason as separate targets among eligible returns where appropriate.

## What this dataset can show

The simulator deliberately links characteristics such as payment type, basket composition, discount depth, season and delivery timing to return risk. Results show how a method behaves under those assumptions. They cannot establish real retailer return rates or how much an intervention would save. Reviews were generated partly from return outcomes, so they are useful for an analysis of post-purchase feedback and are a strong leakage risk for checkout prediction.

Created for ReturnIQ, C-DAC PGCP-AI Project 18.
