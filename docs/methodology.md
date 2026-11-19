# B2B verification methodology

The original six CSV files are read with `;` as separator and are never modified.
Every source row receives a stable event identifier. Duplicate rows remain in the
normalized event table and their counts are reported.

## Units and formulas

- **Order:** one distinct `ORDER_ID`. Each order must map to exactly one customer
  and one timestamp; otherwise analysis stops.
- **Basket:** the set of distinct items attached to an order. A multi-item order
  is not split into artificial orders.
- **Order-item interaction:** one distinct `(ORDER_ID, ITEM_ID)` pair. Repeated
  raw rows are retained in normalized data but do not multiply this analytical unit.
- **History cohort:** customers with at least one order on or before 2028-12-20.
  Customers first observed later cannot enter this cohort.
- **Return:** a history-cohort customer has at least one distinct order from
  2028-12-21 through 2029-12-20 inclusive. Non-returners remain in denominators.
- **Next-item evaluable:** an eligible history user with at least one observed
  follow-up event that can serve as a target. Eligible non-returners remain valid
  for return-rate analysis but are not silently treated as next-item targets.
- **Recency:** `2028-12-20 - date(last historical order)` in calendar days.
- **Aggregate repeat rate:** number of historical order-item pairs whose customer
  requested the item on a *strictly earlier date*, divided by all distinct
  historical order-item pairs. Same-day requests are not earlier requests.
- **Per-customer repeat rate:** the same fraction within each customer; the reported
  mean gives every history customer equal weight.
- **Repeat interval:** calendar-day difference between consecutive distinct request
  dates for the same `(customer, item)`. Same-day duplicates cannot create zero gaps.

All behavioral features used to describe history are computed only from events at
or before the history cutoff. Follow-up data are used solely to label observed
returns. This prevents leakage into future generators or models.

Prime Pantry rows are reviews, not orders. Rating and timestamp are retained;
same-day reviews are not sequenced artificially. Deduplication and the positive
rating threshold are explicit, optional configuration choices.

For the Prime Pantry sensitivity analysis, an interaction-record duplicate has
the same `(user_id, item_id, rating, timestamp)`. The raw analysis is primary;
deduplication is reported separately and never overwrites the downloaded JSON.
This definition independently reproduces the documented change in the two-review
cohort's observed-return rate from 3.78% to 5.03%.

